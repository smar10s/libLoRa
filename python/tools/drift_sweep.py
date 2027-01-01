"""Find the linear carrier-drift edge for the Python decoder.

The clock gate covers a constant clock offset (D8).  This instrument ramps
the carrier across one packet.  It bisects the largest total drift that still
decodes, as a multiple of the SX1261/2 datasheet bound (BW/(3*2^SF), 16x with
LDRO).  The preamble estimate is fixed for the whole packet, so the edge
without the carrier tracker (D9) is a decoder property, not the datasheet's.

Usage:
    PYTHONPATH=python python python/tools/drift_sweep.py \
        [--sf N --bw KHZ --plen N] [--seeds N] [--steps N] [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))

from liblora.acquire import demodulate  # noqa: E402
from liblora.impair import linear_frequency_drift  # noqa: E402
from liblora.common import has_ldro  # noqa: E402
from liblora.mod import encode  # noqa: E402

FS = 2_500_000.0
RF_HZ = 915e6
SNR_DB = 20.0


def drift_bound_hz(sf: int, bw_khz: int) -> float:
    bound = bw_khz * 1e3 / (3 * (1 << sf))
    return bound * 16 if has_ldro(sf, bw_khz * 1000.0) else bound


def _packet(sf: int, bw_khz: int, plen: int, seed: int):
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


def decodes(sf: int, bw_khz: int, plen: int, seed: int, factor: float) -> bool:
    x, payload, noise, pad = _packet(sf, bw_khz, plen, seed)
    total_hz = drift_bound_hz(sf, bw_khz) * factor
    x = linear_frequency_drift(x, total_hz, FS, start=pad, stop=len(x) - pad)
    res = demodulate(x + noise, sf, bw_khz * 1e3, fs=FS, rf_hz=RF_HZ)
    return bool(res and bytes(res[0].payload) == payload)


def edge(sf: int, bw_khz: int, plen: int, seeds: int, steps: int) -> tuple[float, float]:
    def ok(factor: float) -> bool:
        return all(decodes(sf, bw_khz, plen, seed, factor) for seed in range(1, seeds + 1))

    lo, hi = 0.0, 2.0
    if ok(hi):
        return hi, hi
    for _ in range(steps):
        mid = (lo + hi) / 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo, hi


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--sf", type=int, default=12)
    ap.add_argument("--bw", type=int, default=250, help="kHz")
    ap.add_argument("--plen", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    lo, hi = edge(args.sf, args.bw, args.plen, args.seeds, args.steps)
    bound = drift_bound_hz(args.sf, args.bw)
    ldro = has_ldro(args.sf, args.bw * 1000.0)
    out = {
        "sf": args.sf,
        "bw_khz": args.bw,
        "plen": args.plen,
        "ldro": ldro,
        "datasheet_bound_hz": bound,
        "edge_low_factor": lo,
        "edge_high_factor": hi,
        "edge_low_hz": bound * lo,
        "edge_high_hz": bound * hi,
        "seeds": args.seeds,
        "steps": args.steps,
    }
    print(
        f"sf{args.sf}/bw{args.bw} {'LDRO' if ldro else 'no-LDRO'} "
        f"bound={bound:.1f} Hz  edge={lo:.3f}-{hi:.3f}x "
        f"({bound * lo:.1f}-{bound * hi:.1f} Hz)"
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
