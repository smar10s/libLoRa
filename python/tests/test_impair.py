"""Tier-4 software impairment injector.

Applies controlled impairments (AWGN, fractional CFO, timing offset, sample
clock offset) to golden vectors whose payload is already known and SX1262
validated, then decodes them.  This gives a ground-truth operating envelope
without the hardware loop, and is the harness needed to make the preamble
thresholds (the preamble detector) actionable instead of magic constants.
"""

import numpy as np
import pytest

from liblora.acquire import (
    _decimation_factor,
    _preamble_runs,
    demodulate,
)
from liblora.io import load_vector
from liblora.impair import (
    awgn, crystal_offset, linear_frequency_drift, sample_clock_offset,
    time_shift, tone_offset,
)
from tests.vector_util import vector_path


def _meta(name):
    return load_vector(vector_path(name))[1]


def _params(name):
    meta = _meta(name)
    return (
        meta,
        float(meta["bw_khz"]) * 1000.0,
        float(meta["sample_rate_hz"]),
        1 << int(meta["sf"]),
    )


def test_awgn_sets_requested_snr():
    rng = np.random.default_rng(0)
    sig = (
        rng.standard_normal(20000) + 1j * rng.standard_normal(20000)
    ).astype(np.complex64)
    for target_db in (0.0, 10.0, 20.0):
        out = awgn(sig, target_db, rng)
        noise = (out - sig).astype(np.complex128)
        snr = 10 * np.log10(
            np.mean(np.abs(sig.astype(np.complex128)) ** 2)
            / np.mean(np.abs(noise) ** 2)
        )
        assert abs(snr - target_db) < 1.0, f"requested {target_db} dB, got {snr:.2f}"


def test_tone_offset_is_phase_ramp():
    iq = np.ones(1000, dtype=np.complex64)
    N, bw, fs = 128, 125e3, 2.5e6
    out = tone_offset(iq, 0.5, N, bw, fs)
    t = np.arange(1000) / fs
    expected = np.exp(2j * np.pi * 0.5 * bw / N * t).astype(np.complex64)
    assert np.allclose(out, expected, atol=1e-5)


def test_tone_offset_zero_is_identity():
    iq = (np.arange(64) + 1j * np.arange(64)).astype(np.complex64)
    assert np.array_equal(tone_offset(iq, 0.0, 128, 125e3, 2.5e6), iq)


def test_time_shift_integer_and_fractional():
    iq = np.zeros(200, dtype=np.complex64)
    iq[100] = 1.0
    shifted = time_shift(iq, 5)
    assert int(np.argmax(np.abs(shifted))) == 105
    frac = time_shift(iq, 0.5)
    assert abs(frac[100]) < 1.0
    assert abs(frac[100]) + abs(frac[101]) > 0.9
    assert np.array_equal(time_shift(iq, 0), iq)


def test_sample_clock_offset_preserves_length():
    iq = np.ones(1000, dtype=np.complex64)
    out = sample_clock_offset(iq, -2e-5)
    assert out.shape == iq.shape
    assert out.dtype == iq.dtype


@pytest.mark.parametrize("name", ["sf7_bw125_cr1", "sf10_bw500_cr2"])
def test_vector_decodes_under_mild_impairments(name):
    """A clean golden vector must survive a mild composite impairment.

    The thresholds are deliberately conservative: the point is to prove the
    injector composes and the decoder tolerates small perturbations, not to
    characterize the breakpoint (that is done interactively).
    """
    meta, bw, fs, N = _params(name)
    iq, _ = load_vector(vector_path(name))
    x = tone_offset(iq, 0.3, N, bw, fs)
    x = time_shift(x, 3)
    x = sample_clock_offset(x, -1e-5)
    x = awgn(x, 25.0, np.random.default_rng(1))
    results = demodulate(x, meta["sf"], bw, rf_hz=meta["freq_hz"], fs=fs)
    assert results, f"{name}: no decode under mild impairment"
    assert results[0].crc_ok, f"{name}: CRC failed under mild impairment"
    assert results[0].payload.hex().upper() == meta["payload_hex"].upper()


def test_preamble_survives_low_snr():
    """Deterministic low-SNR capture still decodes (preamble thresholds fine).

    Whole-capture SNR is out-of-band inclusive; at SF7/BW125 the signal is a
    ~5% duty cycle, so -20 dB whole-capture is a strong in-band margin.  This
    locks the preamble detector thresholds against silent regression.
    """
    name = "sf7_bw125_cr1"
    meta, bw, fs, _N = _params(name)
    iq, _ = load_vector(vector_path(name))
    x = awgn(iq, -20.0, np.random.default_rng(0))
    results = demodulate(x, meta["sf"], bw, rf_hz=meta["freq_hz"], fs=fs)
    assert results and results[0].crc_ok, "no decode at -20 dB"
    assert results[0].payload.hex().upper() == meta["payload_hex"].upper()


@pytest.mark.parametrize(
    "name",
    ["sf7_bw125_cr1", "sf9_bw250_cr2", "sf12_bw500_cr4"],
    ids=["os20", "os10", "os5"],
)
@pytest.mark.parametrize("seed", range(8))
def test_low_snr_regression_lock(name, seed):
    """Decoder survives whole-capture AWGN across all oversampling ratios.

    The joint frame-timing estimator's read pin has a non-monotonic low-SNR
    response: nearby pin values fail 7/8 seeds while the correct value holds
    8/8.  This locks one config per oversampling ratio
    (os = 5/10/20) at the level where that sensitivity was characterised.

    The os=20 config (BW125 at 2.5 MSPS) uses -25 dB because the anti-alias
    filter before decimation introduces a ~1 dB whole-capture regression at the
    capture edges; the in-band sensitivity improves by ~4 dB.

    Eight seeds per config catch the non-contiguous failure pattern.  The test
    uses 32 B vectors only — 255 B captures have lower per-symbol in-band SNR
    at the same whole-capture level, so their floor is higher.
    """
    snr = -25.0 if name == "sf7_bw125_cr1" else -26.0
    meta, bw, fs, _N = _params(name)
    iq, _ = load_vector(vector_path(name))
    x = awgn(iq, snr, np.random.default_rng(seed))
    results = demodulate(x, meta["sf"], bw, rf_hz=meta["freq_hz"], fs=fs)
    assert results and results[0].crc_ok, (
        f"{name} seed {seed}: no decode at {snr} dB"
    )
    assert results[0].payload.hex().upper() == meta["payload_hex"].upper(), (
        f"{name} seed {seed}: payload mismatch at {snr} dB"
    )


@pytest.mark.parametrize("name", ["sf7_bw125_cr1", "sf12_bw500_cr1"])
def test_pure_noise_yields_no_preamble(name):
    """Noise must never forge a preamble (no false lock)."""
    meta, bw, fs, N = _params(name)
    rng = np.random.default_rng(7)
    noisy = (
        rng.standard_normal(2_000_000) + 1j * rng.standard_normal(2_000_000)
    ).astype(np.complex64)
    decim = _decimation_factor(fs, bw)
    noisy = noisy[::decim].copy() if decim > 1 else noisy
    os_ = int((fs / decim) / bw)
    assert _preamble_runs(noisy, N, os_)[0] == []


def test_crystal_offset_moves_carrier_and_clock_together():
    """One crystal sets both offsets, by the same fraction and in one sign."""
    from liblora.impair import crystal_offset

    fs, fc, ppm = 2.5e6, 915e6, 20.0
    n = 1 << 18
    tone = np.exp(2j * np.pi * 1e4 * np.arange(n) / fs).astype(np.complex64)
    out = crystal_offset(tone, ppm, fc, fs)
    seg = out[: n // 2]
    spec = np.abs(np.fft.fft(seg * np.hanning(len(seg))))
    f = np.argmax(spec) * fs / len(seg)
    # Carrier moves by ppm * fc; the 10 kHz tone itself scales by (1 + ppm).
    expected = 1e4 * (1 + ppm * 1e-6) + ppm * 1e-6 * fc
    assert abs(f - expected) < fs / len(seg)
    assert np.array_equal(crystal_offset(tone, 0.0, fc, fs), tone)


def test_antialias_cuts_at_the_signal_band_edge():
    """The decimating filter rejects just outside BW/2, not at Nyquist.

    A LoRa chirp fills its bandwidth.  A cutoff at the decimated Nyquist lets
    noise between BW/2 and that Nyquist reach the chip fold, where the boxcar's
    sinc droop already costs sensitivity.  The design intent is a passband
    through BW/4 and deep rejection by 3*BW/2.
    """
    from liblora.acquire import _get_antialias

    os_in = 20  # BW125 at 2.5 MSPS
    fc = 1.0 / (2 * os_in)  # BW/2 in cycles/input-sample
    h = _get_antialias(fc)
    n = np.arange(len(h))

    def response(f: float) -> float:
        return abs(np.sum(h * np.exp(-2j * np.pi * f * n)))

    assert response(0.0) > 0.99
    assert response(fc / 4) > 0.97  # BW/4: pass
    assert response(3 * fc) < 0.02  # 3*BW/2: reject


@pytest.mark.parametrize("fn,args", [
    (tone_offset, (0.0, 128, 125e3, 2.5e6)),
    (time_shift, (0.0,)),
    (linear_frequency_drift, (0.0, 2.5e6)),
    (sample_clock_offset, (0.0,)),
    (crystal_offset, (0.0, 915e6, 2.5e6)),
])
def test_identity_paths_return_complex64(fn, args):
    iq = np.ones(64, dtype=np.complex128)
    out = fn(iq, *args)
    assert out.dtype == np.complex64
    assert np.array_equal(out, iq.astype(np.complex64))
