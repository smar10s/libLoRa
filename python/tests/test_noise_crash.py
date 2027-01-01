"""Regression: demodulate must not crash on pure noise.

At extreme low SNR the preamble detector can lock on noise near the buffer
tail, producing degenerate frame geometry (negative preamble_start, or
data_start beyond the buffer).  Before the guard was added, this caused a
shape mismatch in the downstream np.arange / slice multiply.  This test
verifies graceful degradation: an empty result list, not an exception.
"""

import numpy as np
import pytest

import liblora.acquire as acq
from liblora.acquire import demodulate


@pytest.mark.parametrize("sf", [7, 12])
def test_pure_noise_no_crash(sf: int) -> None:
    """Pure Gaussian noise must return an empty list, not raise."""
    bw = 125_000.0
    fs = 2_500_000.0
    N = 1 << sf
    os = int(fs / bw)
    sps = N * os
    # Buffer long enough for the detector to lock but short enough to be fast.
    n_samples = 20 * sps
    rng = np.random.default_rng(0xDEAD_BEEF + sf)
    noise = (
        rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)
    ).astype(np.complex64)

    results = demodulate(noise, sf, bw, fs=fs, rf_hz=915e6)
    assert results == []


def test_degenerate_geometry_guard() -> None:
    """Directly trigger the negative-preamble crash path.

    With seed 99 and a 12*sps buffer, a coarse lock at 3*sps from the start
    gives a negative preamble_start.  Without the guard this crashes with a
    broadcast shape mismatch.
    """
    sf = 7
    bw = 125_000.0
    fs = 2_500_000.0
    N = 1 << sf
    os = int(fs / bw)
    sps = N * os

    rng = np.random.default_rng(99)
    iq = (
        rng.standard_normal(12 * sps) + 1j * rng.standard_normal(12 * sps)
    ).astype(np.complex64)

    coarse = len(iq) - 9 * sps
    # Confirm this coarse position produces degenerate geometry.
    ft = acq._frame_timing(iq, coarse, N, os)
    assert ft.preamble_len == 0 or ft.preamble_start < 0

    # _decode_candidate must return gracefully, not crash.
    assert acq._decode_candidate(iq, coarse, N, os, sf, bw, fs) is None
