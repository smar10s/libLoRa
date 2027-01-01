"""Clock-offset gate: decoding must not depend on one transmitter's crystal.

A real crystal shifts the carrier and the sample clock by the same fraction.
The receiver predicts the clock offset from the carrier it measures.  Every
golden vector came from one clock pair (about +17.5 ppm on this scale), so
these synthetic cases are the only coverage of other offsets.

Two properties are gated at each offset:
  * the exact payload decodes, and
  * decoding costs at most two attempts per candidate: the predicted ratio,
    then the zero retry.

A detuned generator moves only the carrier.  That case must also decode.
"""

import numpy as np
import pytest

import liblora.acquire as acq
from liblora.io import load_vector
from liblora.impair import crystal_offset, linear_frequency_drift
from liblora.common import has_ldro
from liblora.mod import encode
from tests.vector_util import vector_path
from tools.stream_frontend import decimate, streaming_decimation

FS = 2_500_000.0
RF_HZ = 915e6
SNR_DB = 20.0  # in-band; far above sensitivity, so a miss is acquisition
MAX_DECODES = acq.MAX_DECODES

CONFIGS = [(5, 125), (6, 500), (7, 125), (9, 250), (11, 500), (12, 125),
           (12, 500)]
LENGTHS = [32, 255]
PPMS = [-30.0, -17.5, -10.0, 0.0, 10.0, 17.5, 30.0]

# D9 bound: total drift over a packet is BW/(3*2^SF), 16x that with LDRO.
# The per-symbol tracker removes the residual ramp, so every config gates at
# the full datasheet bound, 32 B and 255 B.
DRIFT_CASES = [
    (5, 125, 32, 1.0), (6, 500, 32, 1.0), (7, 125, 32, 1.0),
    (7, 125, 255, 1.0), (9, 250, 32, 1.0), (11, 500, 32, 1.0),
    (12, 500, 32, 1.0), (12, 500, 255, 1.0),
    (11, 125, 32, 1.0), (12, 125, 32, 1.0), (12, 250, 32, 1.0),
    (11, 125, 255, 1.0), (12, 125, 255, 1.0), (12, 250, 255, 1.0),
]


def _drift_bound_hz(sf: int, bw_khz: int) -> float:
    bound = bw_khz * 1e3 / (3 * (1 << sf))
    return bound * 16 if has_ldro(sf, bw_khz * 1000.0) else bound


def _packet(
    sf: int, bw_khz: int, plen: int, seed: int
) -> tuple[np.ndarray, bytes, np.ndarray, int]:
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, size=plen, dtype=np.uint8))
    x = encode(payload, sf, bw_khz * 1000.0, cr=1, fs=FS)
    os_ = int(FS / (bw_khz * 1e3))
    p_sig = float(np.mean(np.abs(x) ** 2))
    pad_len = 4 * (1 << sf) * os_
    pad = np.zeros(pad_len, dtype=np.complex64)
    x = np.concatenate([pad, x, pad])
    sigma = np.sqrt(p_sig * os_ / 10 ** (SNR_DB / 10) / 2)
    noise = sigma * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    return x, payload, noise.astype(np.complex64), pad_len


def _decode_counting(monkeypatch, x: np.ndarray, sf: int, bw_khz: int,
                     fs: float = FS, rf_hz: float = RF_HZ):
    calls = {"n": 0}
    real = acq._decode_candidate

    def counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(acq, "_decode_candidate", counted)
    at_success: list[int | None] = [None]
    real_window = acq.decode_window

    def windowed(*a, **k):
        out = real_window(*a, **k)
        if out and at_success[0] is None:
            at_success[0] = calls["n"]
        return out

    monkeypatch.setattr(acq, "decode_window", windowed)
    res = acq.demodulate(x, sf, bw_khz * 1e3, fs=fs, rf_hz=rf_hz)
    # demodulate now decodes every detection; count the attempts up to the
    # first packet it returns, as the per-packet bound did before.
    return res, at_success[0] if at_success[0] is not None else calls["n"]


@pytest.mark.parametrize("ppm", PPMS)
@pytest.mark.parametrize("plen", LENGTHS)
@pytest.mark.parametrize("sf,bw_khz", CONFIGS)
def test_crystal_offset_decodes(monkeypatch, sf, bw_khz, plen, ppm):
    x, payload, noise, _ = _packet(sf, bw_khz, plen, seed=1000 * sf + bw_khz)
    x = crystal_offset(x, ppm, RF_HZ, FS) + noise
    res, decodes = _decode_counting(monkeypatch, x, sf, bw_khz)
    assert res, f"sf{sf}/bw{bw_khz}/{plen}B at {ppm:+} ppm: no decode"
    assert bytes(res[0].payload) == payload
    assert decodes <= MAX_DECODES, f"{decodes} decodes (max {MAX_DECODES})"


GOLDEN_CLOCK_PPM = 17.5
STREAMING_CASES = [
    ("sf5_bw125_cr1", 4),
    ("sf6_bw500_cr4", 5),
    ("sf7_bw125_cr1", 4),
    ("sf7_bw250_cr1", 2),
    ("sf7_bw500_cr1", 5),
    ("sf12_bw125_cr1", 4),
    ("sf12_bw250_cr1", 2),
    ("sf12_bw500_cr1", 5),
    ("sf12_bw500_cr1_len255", 5),
]
STREAMING_PPMS = [-30.0, -17.5, 0.0, 17.5, 30.0]


@pytest.mark.parametrize("ppm", STREAMING_PPMS)
@pytest.mark.parametrize("name,os_expected", STREAMING_CASES)
def test_golden_clock_sweep_at_streaming_os(monkeypatch, name, os_expected, ppm):
    """Shift real hardware captures to the crystal range ends, then decimate
    as the streaming receiver does.

    The goldens share one TX/RX crystal pair near +17.5 ppm.  Shifting by
    ``ppm - GOLDEN_CLOCK_PPM`` puts the absolute offset at ``ppm``.  The
    receiver must predict the clock from the carrier and succeed in at most
    two decode attempts at every product streaming os (2, 4, 5).
    """
    iq, meta = load_vector(vector_path(name))
    sf = int(meta["sf"])
    bw_khz = int(meta["bw_khz"])
    bw = float(bw_khz) * 1e3
    fs = float(meta["sample_rate_hz"])
    shifted = crystal_offset(iq, ppm - GOLDEN_CLOCK_PPM,
                             float(meta["freq_hz"]), fs)
    decim = streaming_decimation(fs, bw)
    os_ = int(round((fs / decim) / bw))
    assert os_ == os_expected
    streamed = decimate(shifted, decim, int(round(fs / bw)))
    res, decodes = _decode_counting(
        monkeypatch, streamed, sf, bw_khz, fs=fs / decim,
        rf_hz=float(meta["freq_hz"]),
    )
    assert res, f"{name} at {ppm:+.1f} ppm (os={os_}): no decode"
    assert bytes(res[0].payload) == bytes.fromhex(meta["payload_hex"])
    assert res[0].crc_ok
    assert decodes <= MAX_DECODES, f"{name} at {ppm:+.1f} ppm: {decodes} decodes"


@pytest.mark.parametrize("ppm", [-30.0, 30.0])
@pytest.mark.parametrize("sf,bw_khz", [(7, 125), (12, 125), (12, 250)])
def test_collision_payload_8b_streaming_at_crystal_range_ends(
    monkeypatch, sf, bw_khz, ppm
):
    """The collision baseline's 8 B payload must hold at the streaming os
    lattice and both crystal range ends.  A shorter packet accumulates less
    read-margin drift than the 255 B case the cliff was measured on."""
    x, payload, noise, _ = _packet(sf, bw_khz, 8, seed=1000 * sf + bw_khz)
    x = crystal_offset(x, ppm, RF_HZ, FS) + noise
    bw = float(bw_khz) * 1e3
    decim = streaming_decimation(FS, bw)
    streamed = decimate(x, decim, int(round(FS / bw)))
    res, decodes = _decode_counting(
        monkeypatch, streamed, sf, bw_khz, fs=FS / decim
    )
    assert res, f"sf{sf}/bw{bw_khz}/8B at {ppm:+.1f} ppm: no decode"
    assert bytes(res[0].payload) == payload
    assert res[0].crc_ok
    assert decodes <= MAX_DECODES


@pytest.mark.parametrize(
    "sf,bw_khz,plen",
    [(5, 125, 255), (6, 500, 32), (7, 125, 255), (12, 500, 32), (12, 500, 255)],
)
def test_carrier_only_offset_decodes(monkeypatch, sf, bw_khz, plen):
    """A detuned generator: carrier 20 kHz off, sample clock exact."""
    x, payload, noise, _ = _packet(sf, bw_khz, plen, seed=7)
    t = np.arange(len(x)) / FS
    x = (x * np.exp(2j * np.pi * -20e3 * t)).astype(np.complex64) + noise
    res, decodes = _decode_counting(monkeypatch, x, sf, bw_khz)
    assert res and bytes(res[0].payload) == payload
    assert decodes <= MAX_DECODES, f"{decodes} decodes (max {MAX_DECODES})"


def test_linear_drift_reports_tracker(monkeypatch):
    """A full-bound LDRO ramp is recovered by the tracker, not by luck.

    The untracked decoder stops near 0.75x the LDRO bound.  At the bound the
    tracked result must be the one that carries the payload, and a clean frame
    must not report tracking.
    """
    sf, bw_khz, plen = 12, 125, 255
    x, payload, noise, pad = _packet(sf, bw_khz, plen, seed=4242)
    clean, _ = _decode_counting(monkeypatch, x + noise, sf, bw_khz)
    assert clean and bytes(clean[0].payload) == payload
    assert not clean[0].tracked

    drifted = linear_frequency_drift(
        x, _drift_bound_hz(sf, bw_khz), FS, start=pad, stop=len(x) - pad
    ) + noise
    res, decodes = _decode_counting(monkeypatch, drifted, sf, bw_khz)
    assert res and bytes(res[0].payload) == payload
    assert res[0].tracked is True
    assert res[0].drift_bins
    assert decodes <= MAX_DECODES


def test_slow_drift_through_bin_edge_uses_tracker(monkeypatch):
    """A slow ramp that crosses a bin edge late decodes via the tracker.

    The drift starts near zero and stays under one bin.  The late crossing
    lands near the LDRO symbol count, so the correction must be applied in
    the longer LDRO model's payload range.
    """
    sf, bw_khz, plen = 12, 125, 255
    x, payload, noise, pad = _packet(sf, bw_khz, plen, seed=4242)
    bin_hz = bw_khz * 1e3 / (1 << sf)
    drifted = linear_frequency_drift(
        x, -0.6 * bin_hz, FS, start=pad, stop=len(x) - pad
    ) + noise
    res, decodes = _decode_counting(monkeypatch, drifted, sf, bw_khz)
    assert res and bytes(res[0].payload) == payload
    assert res[0].tracked is True
    assert res[0].drift_bins
    assert decodes <= MAX_DECODES


def test_tracker_uses_fractional_residual_per_symbol():
    """Bins that flip early still get the correction the ramp predicts.

    A chirp-wrap leak can move an argmax before the residual reaches half a
    bin.  The correction uses each symbol's measured fraction, not only the
    integer bins the fitted ramp has crossed.
    """
    n = 314
    t = np.arange(n, dtype=float)
    residual = -0.30 - 0.0014 * t
    bins = np.where(t >= 100, -1, 0)
    frac = residual - bins
    corr, ok = acq._track_corrections(frac, acq._TRACKER_MAX_BINS)
    assert ok
    assert np.array_equal(corr, bins)


@pytest.mark.parametrize("sf,bw_khz,plen,factor", DRIFT_CASES)
def test_linear_drift_within_envelope(monkeypatch, sf, bw_khz, plen, factor):
    """A drifting carrier within the gated envelope decodes in two attempts.

    The ramp spans the packet only.  The bound is the total change over the
    packet, so a longer packet sees the same bin shift, not more.  All cases
    gate at the datasheet bound: the per-symbol tracker removes the ramp that
    the preamble-only estimate leaves behind.
    """
    x, payload, noise, pad = _packet(sf, bw_khz, plen, seed=31 * sf + bw_khz)
    datasheet_hz = _drift_bound_hz(sf, bw_khz)
    total_hz = datasheet_hz * factor
    x = linear_frequency_drift(
        x, total_hz, FS, start=pad, stop=len(x) - pad
    ) + noise
    res, decodes = _decode_counting(monkeypatch, x, sf, bw_khz)
    assert res, (
        f"sf{sf}/bw{bw_khz}/{plen}B at {total_hz:.1f} Hz drift "
        f"({factor:.1f}x the {datasheet_hz:.1f} Hz bound): no decode"
    )
    assert bytes(res[0].payload) == payload
    assert decodes <= MAX_DECODES, f"{decodes} decodes (max {MAX_DECODES})"
