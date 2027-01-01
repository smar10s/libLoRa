"""The Python mirror of the streaming front end must filter like the receiver."""

import numpy as np

from liblora import acquire
from tools import stream_frontend


def test_mirror_filters_even_without_decimation():
    n = np.arange(256)
    x = np.exp(1j * np.pi * n / 2).astype(np.complex64)
    h = acquire._get_antialias(1.0 / (2 * 5))
    want = np.convolve(x, h, mode="same")
    got = stream_frontend.decimate(x, 1, 5)
    np.testing.assert_allclose(got, want)
