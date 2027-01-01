"""Decode metadata: SNR, RSSI, and carrier frequency offset."""

from __future__ import annotations

import numpy as np
import pytest

from liblora.acquire import demodulate
from liblora.impair import tone_offset
from liblora.mod import encode

RF_HZ = 915e6


def _noisy_frame(sf: int, bw_khz: int, snr_db: float, seed: int = 1):
    fs = bw_khz * 1000.0 * 8.0
    payload = bytes(range(32))
    pkt = encode(payload, sf, bw_khz * 1000.0, cr=1, fs=fs)
    os_ = int(fs / (bw_khz * 1000.0))
    sps = (1 << sf) * os_
    pad = 4 * sps
    buf = np.zeros(pad + len(pkt) + pad, dtype=np.complex64)
    buf[pad:pad + len(pkt)] = pkt
    rng = np.random.default_rng(seed)
    p_sig = float(np.mean(np.abs(pkt) ** 2))
    sigma = np.sqrt(p_sig * os_ / 10 ** (snr_db / 10.0) / 2.0)
    noise = sigma * (rng.standard_normal(len(buf))
                     + 1j * rng.standard_normal(len(buf)))
    return (buf + noise).astype(np.complex64), payload, fs


@pytest.mark.parametrize("sf,bw_khz,snr_db", [
    (7, 125, 10.0),
    (7, 125, 0.0),
    (9, 250, 0.0),
    (12, 500, -15.0),
])
def test_snr_estimate_tracks_awgn(sf: int, bw_khz: int, snr_db: float):
    """The estimated in-band SNR tracks the injected signal-to-noise ratio."""
    iq, payload, fs = _noisy_frame(sf, bw_khz, snr_db)
    results = demodulate(iq, sf, bw_khz * 1000.0, rf_hz=RF_HZ, fs=fs)
    hit = next((r for r in results if r.payload == payload), None)
    assert hit is not None
    assert abs(hit.snr_db - snr_db) <= 1.0


def test_snr_estimate_saturates_on_clean_frames():
    """A noise-free frame reads high but finite, not unbounded."""
    sf, bw_khz = 7, 125
    fs = bw_khz * 1000.0 * 8.0
    payload = bytes(range(32))
    iq = encode(payload, sf, bw_khz * 1000.0, cr=1, fs=fs)
    r = demodulate(iq, sf, bw_khz * 1000.0, rf_hz=RF_HZ, fs=fs)[0]
    assert 15.0 < r.snr_db < 40.0


def test_rssi_is_mean_frame_power_and_scales():
    """RSSI is the mean input sample power over the frame, in dB."""
    sf, bw_khz = 7, 125
    fs = bw_khz * 1000.0 * 8.0
    payload = bytes(range(32))
    iq = np.concatenate([
        np.zeros(4 * (1 << sf) * 8, dtype=np.complex64),
        encode(payload, sf, bw_khz * 1000.0, cr=1, fs=fs),
        np.zeros(4 * (1 << sf) * 8, dtype=np.complex64),
    ])
    r = demodulate(iq, sf, bw_khz * 1000.0, rf_hz=RF_HZ, fs=fs)[0]
    lo = max(0, int(round(r.data_start)))
    hi = min(len(iq), int(round(r.end)))
    seg = iq[lo:hi]
    want = 10.0 * np.log10(float(np.mean(np.abs(seg) ** 2)))
    assert r.rssi_db == pytest.approx(want, abs=0.01)

    r2 = demodulate(iq * 2.0, sf, bw_khz * 1000.0, rf_hz=RF_HZ, fs=fs)[0]
    assert r2.rssi_db - r.rssi_db == pytest.approx(
        20.0 * np.log10(2.0), abs=0.01)


def test_frequency_offset_reports_hz():
    """A carrier offset of N bins is reported in Hz with the same sign."""
    sf, bw_hz, fs = 7, 125_000.0, 1_000_000.0
    payload = bytes(range(32))
    pkt = encode(payload, sf, bw_hz, cr=1, fs=fs)
    pad = np.zeros(len(pkt) // 4, dtype=np.complex64)
    iq = np.concatenate([pad, pkt, pad])
    N = 1 << sf
    bins = 12.25
    want_hz = bins * bw_hz / N
    shifted = tone_offset(iq, bins, N, bw_hz, fs)
    r = demodulate(shifted, sf, bw_hz, rf_hz=RF_HZ, fs=fs)[0]
    assert r.freq_offset_hz == pytest.approx(want_hz, abs=20.0)
    assert r.freq_offset_hz * N / bw_hz == pytest.approx(bins, abs=0.02)
