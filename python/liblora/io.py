"""Golden-vector and capture file loading."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

__all__ = ["load_vector"]


def load_vector(iq_path: str | os.PathLike) -> tuple[np.ndarray, dict]:
    """Load a golden vector ``.iq`` + ``.json`` pair.

    ``iq_path`` names the ``.iq`` file; the sidecar is the same path with a
    ``.json`` suffix.  Returns ``(iq, metadata)`` where ``iq`` is complex64
    and ``metadata`` is the JSON dict.
    """
    path = Path(iq_path)
    raw = np.fromfile(path, dtype=np.int16)
    iq = (raw[::2] + 1j * raw[1::2]).astype(np.complex64)
    with path.with_suffix(".json").open() as f:
        meta = json.load(f)
    return iq, meta
