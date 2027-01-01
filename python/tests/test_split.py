"""D6 detector/decoder split: ``detect`` emits windows, ``decode_window`` decodes one.

Behavior preservation of the split is covered by the golden-vector gates; these
tests pin the public contract and the payload-independence of the detector.
"""

import numpy as np
import pytest

import liblora.acquire as acq
from liblora.acquire import Detection, decode_window, demodulate, detect
from liblora.impair import crystal_offset
from liblora.mod import encode

FS = 2_500_000.0
SF, BW, CR = 7, 125, 1
BW_HZ = BW * 1000.0


def _packet(payload: bytes) -> np.ndarray:
    return encode(payload, SF, BW_HZ, cr=CR, fs=FS)


def test_detect_silence_returns_empty():
    silence = np.zeros(20 * ((1 << SF) * int(FS / BW_HZ)), dtype=np.complex64)
    assert detect(silence, SF, BW_HZ, fs=FS) == []


def test_detect_does_no_fec(monkeypatch):
    """The detector must not touch the header/FEC path (D6)."""

    def _boom(*_a, **_k):
        raise AssertionError("detect() ran FEC")

    monkeypatch.setattr(acq, "_decode_header", _boom)
    monkeypatch.setattr(acq, "decode_symbol_bins", _boom)
    detections = detect(_packet(bytes(range(32))), SF, BW_HZ, fs=FS)
    assert detections


def test_detect_window_covers_the_lock():
    iq = _packet(bytes(range(32)))
    detections = detect(iq, SF, BW_HZ, fs=FS)
    assert detections
    for d in detections:
        assert isinstance(d, Detection)
        assert 0 <= d.window_start < d.window_end <= len(iq)
        assert d.window_start <= d.coarse < d.window_end


def test_decode_window_roundtrip():
    payload = bytes(range(32))
    iq = _packet(payload)
    d = detect(iq, SF, BW_HZ, fs=FS)[0]
    pkt = decode_window(iq, d, SF, BW_HZ, fs=FS, rf_hz=915e6)
    assert pkt is not None
    assert pkt.payload == payload and pkt.crc_ok


def test_detect_is_payload_independent():
    """Window geometry is an SF bound, not a function of payload length."""
    short = _packet(bytes([0x5A]))
    long = _packet(bytes(range(256))[:255])
    # Pad both to a common length so the SF window bound, not the signal
    # length, sets the geometry.
    common = max(len(short), len(long))
    short = np.concatenate([short, np.zeros(common - len(short), np.complex64)])
    long = np.concatenate([long, np.zeros(common - len(long), np.complex64)])

    d_short = detect(short, SF, BW_HZ, fs=FS)
    d_long = detect(long, SF, BW_HZ, fs=FS)
    assert len(d_short) == len(d_long) == 1
    # Both windows decode: the detector never needed the payload length.
    assert decode_window(short, d_short[0], SF, BW_HZ, fs=FS, rf_hz=915e6)
    assert decode_window(long, d_long[0], SF, BW_HZ, fs=FS, rf_hz=915e6)
    # The window geometry is fixed by the longest packet the SF can carry.
    assert d_short[0].window_start == d_long[0].window_start
    assert d_short[0].window_end == d_long[0].window_end


def test_decode_window_uses_the_shared_payload_decoder(monkeypatch):
    """Production decode routes symbol bins through the public symbol decoder."""
    calls: list[bool] = []
    real = acq.decode_symbol_bins

    def spy(bins, sf, *, ldro=False):
        calls.append(bool(ldro))
        return real(bins, sf, ldro=ldro)

    monkeypatch.setattr(acq, "decode_symbol_bins", spy)
    payload = bytes(range(8))
    iq = _packet(payload)
    d = detect(iq, SF, BW_HZ, fs=FS)[0]
    pkt = decode_window(iq, d, SF, BW_HZ, fs=FS, rf_hz=915e6)
    assert pkt is not None
    assert bytes(pkt.payload) == payload
    assert calls == [False]


def test_demodulate_returns_both_packets():
    """A capture holding two packets decodes both, in time order."""
    first = bytes(range(32))
    second = bytes(range(0xA0, 0xC0))
    sps = (1 << SF) * int(FS / BW_HZ)
    gap = np.zeros(12 * sps, dtype=np.complex64)
    iq = np.concatenate([_packet(first), gap, _packet(second)])
    results = demodulate(iq, SF, BW_HZ, fs=FS, rf_hz=915e6)
    assert [bytes(r.payload) for r in results if r.crc_ok] == [
        first, second
    ]


def test_demodulate_drops_duplicate_packet(monkeypatch):
    """Two detections of one packet decode once, first kept."""
    payload = bytes(range(32))
    iq = _packet(payload)
    d = detect(iq, SF, BW_HZ, fs=FS)[0]
    monkeypatch.setattr(acq, "detect", lambda *a, **k: [d, d])
    results = demodulate(iq, SF, BW_HZ, fs=FS, rf_hz=915e6)
    assert len(results) == 1
    assert bytes(results[0].payload) == payload


@pytest.mark.parametrize("extra,kept", [
    (0.0, [b"first"]),
    (1.0, [b"first", b"second"]),
])
def test_demodulate_dedup_boundary_is_one_symbol(monkeypatch, extra, kept):
    sps = (1 << SF) * (FS / BW_HZ)
    dets = [Detection(0, 1, 0, 0), Detection(0, 1, 0, 1)]
    monkeypatch.setattr(acq, "detect", lambda *a, **k: dets)
    ends = iter([10_000.0, 10_000.0 + sps + extra])
    payloads = iter([b"first", b"second"])

    def fake_decode(*_a, **_k):
        return acq.Packet(
            payload=next(payloads), sf=SF, bw=BW_HZ, cr=CR, has_crc=True,
            crc_ok=True, ldro=False, sync_word=acq.SYNC_WORD, preamble_len=8,
            data_start=0, end=next(ends), freq_offset_hz=0.0, snr_db=0.0,
            rssi_db=0.0, sfo_eps=0.0, tracked=False, drift_bins=None,
        )

    monkeypatch.setattr(acq, "decode_window", fake_decode)
    results = demodulate(np.zeros(1, np.complex64), SF, BW_HZ, fs=FS, rf_hz=915e6)
    assert [r.payload for r in results] == kept


@pytest.mark.parametrize("ppm", [0.0, 17.5, -25.0])
def test_packet_fields_are_final_on_both_decode_paths(ppm):
    """A packet carries whole-sample positions and its true clock ratio.

    A transmitter crystal offset sends the decode down the predicted-clock
    path; without one it takes the zero-offset path.  Both must hand back a
    complete packet in input-sample coordinates.
    """
    payload = bytes(range(32))
    iq = crystal_offset(_packet(payload), ppm, 915e6, FS)
    pkt = demodulate(iq, SF, BW_HZ, fs=FS, rf_hz=915e6)[0]
    assert pkt.payload == payload and pkt.crc_ok
    assert type(pkt.data_start) is int and type(pkt.end) is int
    # The end is mapped from the resampled window and may sit a few samples
    # past a capture that ends with the packet.
    assert 0 < pkt.data_start < pkt.end <= len(iq) + 8
    assert pkt.rssi_db > -300.0
    if ppm == 0.0:
        assert pkt.sfo_eps == 0.0
    else:
        assert pkt.sfo_eps == pytest.approx(-ppm * 1e-6, rel=0.2)
