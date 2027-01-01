"""Failure-path bounds: the miss path must terminate cheaply.

A passive receiver never ACKs, so a false lock must not run an unbounded
search -- it would starve the receive buffer.  These tests pin the structural
bounds in ``acquire.demodulate``: no decode on silence, at most two decodes
per candidate (predicted ratio, then zero retry), and the preamble-candidate
cap per longest-packet air time.
"""

import numpy as np

import liblora.acquire as acq
from liblora.acquire import demodulate, detect
from liblora.common import upchirp
from liblora.mod import encode

SF, BW_KHZ, CR, FS = 7, 125, 1, 2_500_000.0
BW = BW_KHZ * 1000.0


def _packet() -> np.ndarray:
    return encode(bytes(range(32)), SF, BW, cr=CR)


def _decimated_sps() -> int:
    decim = acq._decimation_factor(FS, BW)
    return (1 << SF) * int((FS / decim) / BW)


def test_detect_true_on_packet_false_on_silence():
    assert detect(_packet(), SF, BW, fs=FS)
    silence = np.zeros(20 * ((1 << SF) * int(FS / BW)), dtype=np.complex64)
    assert detect(silence, SF, BW, fs=FS) == []


def _decode_counter(monkeypatch) -> dict:
    calls = {"n": 0}
    real = acq._decode_candidate

    def _count(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(acq, "_decode_candidate", _count)
    return calls


def test_demodulate_silence_does_not_decode(monkeypatch):
    calls = _decode_counter(monkeypatch)
    silence = np.zeros(20 * ((1 << SF) * int(FS / BW)), dtype=np.complex64)
    assert demodulate(silence, SF, BW, fs=FS, rf_hz=915e6) == []
    assert calls["n"] == 0


def test_headerless_lock_costs_at_most_two_decodes(monkeypatch):
    """A preamble that never yields a header costs the prior plus the retry."""
    sps = _decimated_sps()
    N = 1 << SF
    cfo = -25e-6 * N * 915e6 / BW  # predicts eps = +25 ppm
    monkeypatch.setattr(
        acq, "_frame_timing",
        lambda iq, coarse, N_, os_, *a, **k: acq.FrameTiming(0, 8, 12.0 * sps, cfo),
    )
    monkeypatch.setattr(acq, "_decode_header", lambda bins, sf: None)
    calls = _decode_counter(monkeypatch)

    assert demodulate(_packet(), SF, BW, fs=FS, rf_hz=915e6) == []
    assert calls["n"] == acq.MAX_DECODES


def test_payloadless_header_costs_at_most_two_decodes(monkeypatch):
    """A valid header that never yields a payload stops after the retry."""
    sps = _decimated_sps()
    N = 1 << SF
    cfo = -25e-6 * N * 915e6 / BW
    monkeypatch.setattr(
        acq, "_frame_timing",
        lambda iq, coarse, N_, os_, *a, **k: acq.FrameTiming(0, 8, 12.0 * sps, cfo),
    )
    monkeypatch.setattr(
        acq, "_decode_header",
        lambda bins, sf: {"payload_len": 32, "cr": CR, "has_crc": True},
    )
    monkeypatch.setattr(acq, "decode_symbol_bins", lambda *a, **k: None)
    calls = _decode_counter(monkeypatch)

    assert demodulate(_packet(), SF, BW, fs=FS, rf_hz=915e6) == []
    assert calls["n"] == acq.MAX_DECODES


def test_demodulate_caps_preamble_candidates(monkeypatch):
    """The detector cap bounds how many candidates a false lock can cost."""
    sps = _decimated_sps()
    many = [(i, 0, i + 1) for i in range(acq.MAX_PREAMBLE_CANDIDATES + 5)]
    monkeypatch.setattr(acq, "_preamble_runs",
                        lambda iq, N, os_: (list(many), np.zeros(0, int)))
    monkeypatch.setattr(
        acq, "_frame_timing",
        lambda iq, coarse, N, os_, *a, **k: acq.FrameTiming(0, 8, 12.0 * sps, 0.0),
    )
    monkeypatch.setattr(acq, "_decode_header", lambda bins, sf: None)
    calls = _decode_counter(monkeypatch)

    assert demodulate(_packet(), SF, BW, fs=FS, rf_hz=915e6) == []
    assert calls["n"] == acq.MAX_PREAMBLE_CANDIDATES


def test_candidate_cap_is_per_longest_packet_air_time(monkeypatch):
    """Each longest-packet span gets its own candidate budget."""
    sf, bw, fs = 5, 500_000.0, 2_500_000.0
    decim = acq._decimation_factor(fs, bw)
    sps_d = (1 << sf) * int((fs / decim) / bw)
    span = acq._max_frame_symbols(sf) * sps_d
    many = (
        [(i, 0, i + 1) for i in range(acq.MAX_PREAMBLE_CANDIDATES + 5)]
        + [(span + i, 0, span + i + 1)
           for i in range(acq.MAX_PREAMBLE_CANDIDATES + 5)]
    )
    monkeypatch.setattr(acq, "_preamble_runs",
                        lambda iq, N, os_: (list(many), np.zeros(0, int)))
    monkeypatch.setattr(
        acq, "_frame_timing",
        lambda iq, coarse, N, os_, *a, **k: acq.FrameTiming(0, 8, 12.0 * sps_d, 0.0),
    )
    monkeypatch.setattr(acq, "_decode_header", lambda bins, sf: None)
    calls = _decode_counter(monkeypatch)
    iq = np.zeros(2 * span + 10 * sps_d, dtype=np.complex64)

    assert demodulate(iq, sf, bw, fs=fs, rf_hz=915e6) == []
    assert calls["n"] == 2 * acq.MAX_PREAMBLE_CANDIDATES


def test_noise_locks_before_packet_do_not_starve_it():
    """False preamble locks early in the capture use only their own span."""
    sf, bw, cr, fs = 5, 500_000.0, 1, 2_500_000.0
    N = 1 << sf
    os_ = int(fs / bw)
    sps = N * os_
    span = acq._max_frame_symbols(sf) * sps
    payload = bytes(range(16))
    packet = encode(payload, sf, bw, cr=cr, fs=fs)
    base = span + 20 * sps
    iq = np.zeros(base + len(packet) + 8 * sps, dtype=np.complex64)
    for k in range(acq.MAX_PREAMBLE_CANDIDATES + 1):
        start = k * 18 * sps
        symbol = (3 * k + 1) % N
        for j in range(8):
            iq[start + j * sps:start + (j + 1) * sps] = upchirp(N, symbol, os_)
    iq[base:base + len(packet)] = packet

    detections = detect(iq, sf, bw, fs=fs)
    assert len(detections) == acq.MAX_PREAMBLE_CANDIDATES + 1
    assert base in [d.coarse for d in detections]
    results = demodulate(iq, sf, bw, fs=fs, rf_hz=915e6)
    assert [bytes(r.payload) for r in results if r.crc_ok] == [payload]
