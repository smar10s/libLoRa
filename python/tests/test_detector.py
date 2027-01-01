"""Detector-only sensitivity gate: find the preamble, not decode the payload.

The detector once required six consecutive symbol slots whose dechirped bins
agreed, so one flipped preamble symbol broke an eight-symbol preamble. These
cases are drawn from the acquisition review: a coherent crystal offset at low
in-band SNR, where the old rule missed the packet.
"""

import numpy as np
import pytest

import liblora.acquire as acq
from liblora.impair import crystal_offset
from liblora.mod import encode

FS = 2_500_000.0
RF_HZ = 915e6


def _padded_packet(
    sf: int,
    bw_khz: float,
    plen: int,
    ppm: float,
    snr_db: float,
    seed: int,
) -> tuple[np.ndarray, int, int]:
    """A noisy, crystal-shifted packet with silence padding.

    Returns ``(iq, packet_start, packet_len)`` in the output sample domain.
    """
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, size=plen, dtype=np.uint8))
    packet = encode(payload, sf, bw_khz * 1000.0, cr=1, fs=FS)

    os_ = int(FS / (bw_khz * 1e3))
    pad = 4 * (1 << sf) * os_
    buf = np.zeros(pad + len(packet) + pad, dtype=np.complex64)
    buf[pad:pad + len(packet)] = packet

    p_sig = float(np.mean(np.abs(packet) ** 2))
    sigma = np.sqrt(p_sig * os_ / 10 ** (snr_db / 10) / 2)
    noise = sigma * (
        rng.standard_normal(len(buf)) + 1j * rng.standard_normal(len(buf))
    )
    iq = crystal_offset(buf, ppm, RF_HZ, FS) + noise.astype(np.complex64)

    frac = ppm * 1e-6
    return iq, int(round(pad / (1.0 + frac))), int(round(len(packet) / (1.0 + frac)))


@pytest.mark.parametrize("seed", [5, 6])
def test_detects_packet_under_crystal_offset_at_low_snr(seed: int) -> None:
    """A coherent +25 ppm offset at −20.5 dB in-band must still be detected."""
    iq, start, length = _padded_packet(12, 500.0, 255, 25.0, -20.5, seed)

    detections = acq.detect(iq, 12, 500e3, fs=FS)

    assert detections, f"seed {seed}: no preamble detected"
    assert any(
        d.window_start <= start and d.window_end >= start + length
        for d in detections
    ), f"seed {seed}: detection window does not cover the packet"


@pytest.mark.parametrize("seed", [0, 1])
def test_noise_only_has_no_detections(seed: int) -> None:
    """Bin agreement over eight noise slots must not cross the detector quorum."""
    rng = np.random.default_rng(seed)
    n = 300 * (1 << 12) * 5
    iq = (
        rng.standard_normal(n) + 1j * rng.standard_normal(n)
    ).astype(np.complex64)

    assert acq.detect(iq, 12, 500e3, fs=FS) == []


@pytest.mark.parametrize("pre", [8, 12, 16, 64])
@pytest.mark.parametrize("sf", [5, 7, 12])
def test_one_detection_and_decode_at_any_preamble_length(sf: int, pre: int):
    """One preamble, one detection, at any length (D11).

    The decoder measures the length too: the first detection decodes, and
    the result reports the preamble the transmitter sent.  At SF5/6 a request
    below twelve is sent as twelve.
    """
    from liblora.mod import encode_symbols, modulate

    payload = bytes(range(32))
    fs, bw = 500e3, 125e3
    syms = encode_symbols(payload, sf, bw, cr=1)
    x = modulate(syms, sf, bw, fs=fs, preamble_len=pre)
    iq = np.concatenate([np.zeros(777, np.complex64), x,
                         np.zeros(5000, np.complex64)])
    detections = acq.detect(iq, sf, bw, fs=fs)
    assert len(detections) == 1
    pkt = acq.decode_window(iq, detections[0], sf, bw, rf_hz=RF_HZ, fs=fs)
    assert pkt is not None
    assert pkt.payload == payload
    assert pkt.preamble_len == pre
    assert abs(pkt.end - (777 + len(x))) <= 1


def test_detects_packet_27_db_below_the_loudest_slot() -> None:
    """A clean weak packet gets a candidate below a loud packet's 5% floor.

    A wide accepted sync set keeps the frame-head path off, so this checks
    the preamble detector's energy floor alone.
    """
    sf, bw_khz, cr = 7, 125, 1
    os_ = int(FS / (bw_khz * 1e3))
    sps = (1 << sf) * os_
    strong = bytes((i + 1) % 256 for i in range(255))
    weak = bytes.fromhex("3ea1b0b1b2b3b4b5")
    s = encode(strong, sf, bw_khz * 1000.0, cr=cr, fs=FS)
    w = encode(weak, sf, bw_khz * 1000.0, cr=cr, fs=FS)
    lead = 4 * sps
    w0 = lead + len(s) + 10 * sps
    iq = np.zeros(w0 + len(w) + 4 * sps, np.complex64)
    iq[lead:lead + len(s)] += s
    iq[w0:w0 + len(w)] += 10 ** (-27 / 20) * w

    wide = (0x12, 0x34, 0x2B, 0x56, 0x78)
    got = []
    for det in acq.detect(iq, sf, bw_khz * 1e3, sync_words=wide, fs=FS):
        pkt = acq.decode_window(iq, det, sf, bw_khz * 1e3, rf_hz=RF_HZ,
                                sync_words=wide, fs=FS)
        if pkt is not None:
            got.append(bytes(pkt.payload))
    assert weak in got
    assert strong in got


def test_weak_leading_chirps_do_not_move_the_coarse_start() -> None:
    """A weak preamble-like prefix shares the bin but is not the packet."""
    sf, bw_khz, cr, fs = 5, 125, 4, 500e3
    payload = bytes(range(32))
    x = encode(payload, sf, bw_khz * 1000.0, cr=cr, fs=fs)
    sps = (1 << sf) * int(fs / (bw_khz * 1e3))
    silence = 100 * sps
    n_low = 5
    pkt = silence + n_low * sps
    iq = np.zeros(pkt + len(x) + 200 * sps, np.complex64)
    for k in range(n_low):
        iq[silence + k * sps:silence + (k + 1) * sps] = (
            0.01 * x[k * sps:(k + 1) * sps])
    iq[pkt:pkt + len(x)] = x

    dets = acq.detect(iq, sf, bw_khz * 1e3, fs=fs)
    assert any(abs(d.coarse - pkt) <= sps for d in dets)
