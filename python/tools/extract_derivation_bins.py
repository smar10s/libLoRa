"""Extract raw dechirped symbol bins from the derivation corpus.

This is the measurement record for the coding-layer solvers.  It does not call
the coding layer: the dechirp, fold, and FFT live here.  Acquisition geometry
(preamble lock, fractional CFO, data start) comes from ``liblora.acquire``,
which the solvers do not cover and which is gated separately (D3, D7).
No ``mod``/``common``/``demod`` function is called.

The symbol count uses the datasheet time-on-air formula (SX1261/2 Rev 1.2,
section 6.1.4), not the library's model.

Usage:
    PYTHONPATH=python python python/tools/extract_derivation_bins.py \
        --out docs/data/derivation/bins.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))

from liblora.acquire import (  # noqa: E402
    decimate,
    frame_timing,
    _map_coarse,
    _oversampling,
    _preamble_runs,
    _resample,
    clock_prior,
)
from liblora.io import load_vector  # noqa: E402


def upchirp(N: int, symbol: int = 0) -> np.ndarray:
    """Chip-rate upchirp, the dechirp reference."""
    n = np.arange(N, dtype=np.float64)
    fold = N - symbol
    phase = np.where(
        n < fold,
        2 * np.pi * (n * n / (2 * N) + (symbol / N - 0.5) * n),
        2 * np.pi * (n * n / (2 * N) + (symbol / N - 1.5) * n),
    )
    return np.exp(1j * phase)


def total_symbols(sf: int, cr: int, plen: int, has_crc: bool,
                  ldro: bool = False) -> int:
    """Explicit-header symbol count from the datasheet ToA formula."""
    if sf <= 6:
        num = 8 * plen - 4 * sf + 20 + 16 * int(has_crc)
        den = 4 * sf
    else:
        num = 8 * plen - 4 * sf + 28 + 16 * int(has_crc)
        den = 4 * (sf - 2 if ldro else sf)
    return 8 + max(math.ceil(num / den) * (cr + 4), 0)


def extract(path: str) -> dict:
    iq, meta = load_vector(path)
    sf = int(meta["sf"])
    bw = float(meta["bw_khz"]) * 1000.0
    fs = float(meta["sample_rate_hz"])
    cr = int(meta["cr"])
    plen = int(meta["payload_len"])
    has_crc = bool(meta.get("crc", True))
    ldro = bool(meta.get("ldro", False))

    iq, fs_dec, decim = decimate(iq, fs, bw)
    os_ = _oversampling(fs_dec, bw)
    N = 1 << sf
    sps = N * os_

    runs, _ = _preamble_runs(iq, N, os_)
    if not runs:
        raise RuntimeError(f"{path}: no preamble lock")

    coarse = runs[0][0]
    rf_hz = float(meta["freq_hz"])
    eps = clock_prior(frame_timing(iq, coarse, sf, bw, fs_dec), sf, bw, rf_hz)
    if eps != 0.0:
        coarse = _map_coarse(coarse, eps)
        iq = _resample(iq, eps)

    ft = frame_timing(iq, coarse, sf, bw, fs_dec)
    if ft.preamble_len == 0:
        raise RuntimeError(f"{path}: degenerate frame geometry")
    ps = ft.preamble_start
    ds = int(round(ft.data_start))
    cfo = ft.cfo
    if ps < 0 or ds <= ps or ds >= len(iq):
        raise RuntimeError(f"{path}: degenerate geometry ps={ps} ds={ds}")

    seg = iq[ps:].copy()
    t = np.arange(len(seg)) / fs_dec
    seg *= np.exp(-2j * np.pi * (cfo * bw / N) * t).astype(np.complex64)

    n_total = total_symbols(sf, cr, plen, has_crc, ldro=ldro)
    start = ds - ps
    dc = np.conj(upchirp(N, 0))
    bins: list[int] = []
    for i in range(n_total):
        s = start + i * sps
        if s + sps > len(seg):
            break
        folded = seg[s:s + sps].reshape(N, os_).mean(axis=1)
        bins.append(int(np.abs(np.fft.fft(folded * dc)).argmax()))

    if len(bins) < n_total:
        raise RuntimeError(f"{path}: short packet, {len(bins)}/{n_total} symbols")

    return {
        "path": os.path.basename(path),
        "corpus": meta.get("corpus"),
        "sf": sf,
        "bw_khz": meta["bw_khz"],
        "cr": cr,
        "crc": has_crc,
        "payload_hex": meta["payload_hex"],
        "payload_len": plen,
        "ldro": ldro,
        "n_total": n_total,
        "decim": decim,
        "fs_dec": fs_dec,
        "os": os_,
        "preamble_start": int(ps),
        "data_start": int(ds),
        "cfo_frac": round(float(cfo), 6),
        "clock_eps": round(float(eps), 10),
        "bins": bins,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*",
                    help="IQ files; default: captures/derivation/*.iq")
    ap.add_argument("--out", default=None,
                    help="JSONL output; default: stdout")
    args = ap.parse_args(argv)

    paths = args.paths or sorted(
        glob.glob(os.path.join(_REPO, "captures", "derivation", "*.iq")))
    if not paths:
        sys.exit("no derivation captures found")

    rows = [extract(p) for p in sorted(paths)]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
        print(f"wrote {len(rows)} rows to {args.out}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
