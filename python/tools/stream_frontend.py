"""Python mirror of the C streaming receiver's front end.

The streaming receiver decimates before its detector. Tools and tests that
reason about what that detector sees must apply the same decimation and the
same anti-alias filter. This module holds the one copy of both.
"""

from __future__ import annotations

import numpy as np

from liblora import acquire


def streaming_decimation(fs: float, bw: int) -> int:
    """The streaming decimation factor: at most four samples per chip.

    The factor must divide the input ratio exactly. When none fits, the
    stream stays at the input rate.
    """
    ratio = int(round(fs / bw))
    if ratio <= 4:
        return 1
    max_decim = ratio // 2
    decim = -(-ratio // 4)
    if decim > max_decim:
        decim = max_decim
    while decim > 1 and decim <= max_decim and ratio % decim:
        decim += 1
    if decim > max_decim or ratio % decim:
        return 1
    return decim


def decimate(x: np.ndarray, decim: int, os_in: int) -> np.ndarray:
    """Filter to the LoRa band, then keep every ``decim``-th sample.

    The filter runs even when nothing is dropped, as the receiver's does.
    """
    if len(x) == 0 or os_in <= 1:
        return x[::decim].copy() if decim > 1 else x
    h = acquire._get_antialias(1.0 / (2 * os_in))
    return np.convolve(x, h, mode="same")[::decim].copy()
