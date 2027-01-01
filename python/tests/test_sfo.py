"""SFO (sample-clock offset) correction.

The RAK TX and Pluto RX run on independent clocks, so long high-SF packets
accumulate a linear sample-timing drift (~2-3e-5 fractional, ~25 ppm).  A
single fixed timing/CFO estimate cannot track it; the decoder must resample
by ``(1 + eps)``.  These tests pin the fallback that recovers the affected
golden vectors (non-LDRO SF11/BW250-500 and SF12/BW500).
"""

import os

import numpy as np
import pytest

from liblora.acquire import demodulate, _resample
from liblora.io import load_vector
from tests.vector_util import vector_path

# One representative from each failing family.
SFO_VECTORS = [
    "sf11_bw250_cr1",
    "sf11_bw500_cr1",
    "sf12_bw500_cr1",
]


def test_resample_preserves_length_and_dc():
    """Resampling: length-preserving fractional delay, identity at eps=0."""
    rng = np.random.default_rng(0)
    iq = (
        rng.standard_normal(1000) + 1j * rng.standard_normal(1000)
    ).astype(np.complex64)
    assert np.array_equal(_resample(iq, 0.0), iq)
    out = _resample(iq, -2e-5)
    assert out.shape == iq.shape
    assert out.dtype == iq.dtype
    dc = np.full(200, 0.5 - 0.25j, dtype=np.complex64)
    moved = _resample(dc, -2e-5)
    assert np.allclose(moved[:190], dc[:190], atol=1e-5)


def test_resample_does_not_clamp_tail():
    """Out-of-range tail is zeroed, not clamped to a constant (a clamped tail
    can forge a long run of identical symbols that looks like a preamble)."""
    iq = np.ones(100, dtype=np.complex64)
    out = _resample(iq, 0.1)
    assert out.shape == iq.shape
    assert abs(out[85] - 1.0) < 1e-3   # interior preserved
    assert abs(out[99]) < 1e-6         # tail beyond valid range is zero


def test_sfo_short_circuits_nominal_grid(monkeypatch):
    """A failed nominal pass must not exhaust the full CFO grid before the SFO
    fallback: the wasted ``eps=0`` sweep is the dominant gate cost.  The
    decoder may only probe a narrow, measured CFO envelope at each sample-clock
    hypothesis, widening to the full grid solely as a last resort.
    """
    name = "sf12_bw500_cr1"
    iq_path = vector_path(name)
    if not os.path.exists(iq_path):
        pytest.skip(f"missing vector {iq_path}")

    from liblora import demod

    calls = {"n": 0}
    orig = demod._decode_data

    def counting(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(demod, "_decode_data", counting)

    iq, meta = load_vector(iq_path)
    results = demodulate(iq, sf=meta["sf"], bw=meta["bw_khz"] * 1000, fs=meta["sample_rate_hz"], rf_hz=meta["freq_hz"])
    assert results, f"{name}: no decode"
    assert results[0].payload.hex().upper() == meta["payload_hex"].upper()
    assert results[0].crc_ok
    # Baseline (full 19-bin grid at every eps) is ~21.8k calls; a narrowed
    # nominal pass must stay well under it.
    assert calls["n"] < 12000, f"{name}: {calls['n']} data decodes (grid not pruned)"


@pytest.mark.parametrize("name", SFO_VECTORS)
def test_sfo_fallback_recovers_vector(name: str):
    """The decoder recovers SFO-affected vectors without an eps argument."""
    iq_path = vector_path(name)
    if not os.path.exists(iq_path):
        pytest.skip(f"missing vector {iq_path}")
    iq, meta = load_vector(iq_path)
    results = demodulate(iq, sf=meta["sf"], bw=meta["bw_khz"] * 1000, fs=meta["sample_rate_hz"], rf_hz=meta["freq_hz"])
    assert results, f"{name}: no decode"
    assert results[0].payload.hex().upper() == meta["payload_hex"].upper()
    assert results[0].crc_ok


# A corrected radio clock reports a rate a hair below nominal (2,499,999 Hz
# after a -17 ppm reference correction).  That is still an integer multiple
# of BW to within the sample-clock tolerance, so it must decode.
@pytest.mark.parametrize("name", ["sf7_bw125_cr1", "sf7_bw500_cr1", "sf9_bw250_cr1"])
@pytest.mark.parametrize("fs", [2_499_999, 2_500_001])
def test_reported_rate_near_nominal_decodes(name: str, fs: int):
    iq, meta = load_vector(vector_path(name))
    results = demodulate(iq, sf=meta["sf"], bw=meta["bw_khz"] * 1000, fs=fs, rf_hz=meta["freq_hz"])
    assert results, f"{name} @ {fs} Hz: no decode"
    assert results[0].crc_ok
    assert results[0].payload.hex().upper() == meta["payload_hex"].upper()


def test_non_integer_oversampling_is_rejected():
    """A rate that is not near a whole multiple of BW is a caller error."""
    iq = np.zeros(4096, dtype=np.complex64)
    with pytest.raises(ValueError):
        demodulate(iq, sf=7, bw=125_000, fs=2_437_500, rf_hz=915e6)  # os = 19.5


def test_carrier_frequency_is_required():
    """The tuned carrier is a required input; there is no "unknown" value."""
    iq = np.zeros(4096, dtype=np.complex64)
    with pytest.raises(TypeError):
        demodulate(iq, sf=7, bw=125_000, fs=2_500_000)
    for bad in (0.0, -915e6, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            demodulate(iq, sf=7, bw=125_000, fs=2_500_000, rf_hz=bad)
