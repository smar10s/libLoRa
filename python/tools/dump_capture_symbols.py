"""Dump capture-derived symbol streams as golden ``.sym`` files.

The C encoder gate compares ``lora_encode_symbols`` against the symbols a real
SX1262 put on the air, with the FEC chain out of the assertion path (the same
idea as the Python ``test_encode_symbols_match_capture``).  Extracting those
symbols needs the oracle's preamble/CFO/SFO alignment, so this tool runs the
Python decoder once per capture and writes the raw dechirped stream.

The stream carries a global integer residual-CFO shift; the C gate estimates
and removes it exactly as the Python symbol gate does (decisions.md D3/D5).

Usage (from the repo root):
    PYTHONPATH=python python python/tools/dump_capture_symbols.py --short
    PYTHONPATH=python python python/tools/dump_capture_symbols.py --long
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

from liblora.acquire import demodulate
from liblora.io import load_vector
from tests.vector_util import CAPTURES, capture_symbols

DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "..", "..", "test", "vectors", "symbols")


def dump_one(iq_path: str, outdir: str) -> str | None:
    iq, meta = load_vector(iq_path)
    results = demodulate(iq, meta["sf"], meta["bw_khz"] * 1000, rf_hz=meta["freq_hz"], fs=meta["sample_rate_hz"])
    if not results or not results[0].crc_ok:
        return None
    eps = results[0].sfo_eps
    bins, meta = capture_symbols(iq_path, eps=eps)
    if len(bins) == 0:
        return None

    name = os.path.basename(iq_path)[:-3]
    out = os.path.join(outdir, name + ".sym")
    with open(out, "w") as f:
        f.write("# liblora capture symbols v1\n")
        f.write(f"name {name}\n")
        f.write(f"sf {meta['sf']}\n")
        f.write(f"bw_hz {int(meta['bw_khz'] * 1000)}\n")
        f.write(f"cr {meta['cr']}\n")
        f.write(f"payload_hex {meta['payload_hex']}\n")
        f.write(f"sfo_eps {eps}\n")
        f.write(f"n_symbols {len(bins)}\n")
        f.write("symbols\n")
        f.write(" ".join(str(int(x)) for x in bins) + "\n")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--short", action="store_true", help="32 B + len 1/2 (default)")
    ap.add_argument("--long", action="store_true", help="255 B")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output directory")
    ap.add_argument("--captures", default=CAPTURES,
                    help="capture directory (default: captures/passing)")
    ap.add_argument("names", nargs="*", help="bare vector names (default: all)")
    args = ap.parse_args(argv)

    n_ok = n_fail = 0

    if args.names:
        paths = []
        for n in args.names:
            p = os.path.join(args.captures, n + ".iq")
            if not os.path.exists(p):
                print(f"FAIL {n}: missing capture", file=sys.stderr)
                n_fail += 1
            else:
                paths.append(p)
    else:
        if not os.path.isdir(args.captures):
            print(f"missing capture directory: {args.captures}",
                  file=sys.stderr)
            return 2
        paths = sorted(glob.glob(os.path.join(args.captures, "*.iq")))
        if args.long and not args.short:
            paths = [p for p in paths if "len255" in p]
        elif not (args.long and args.short):
            paths = [p for p in paths if "len255" not in p]
        if not paths:
            print(f"no captures found in {args.captures}", file=sys.stderr)
            return 2

    if not paths:
        print(f"\n{n_ok} written, {n_fail} failed", file=sys.stderr)
        return 1 if n_fail else 2
    os.makedirs(args.out, exist_ok=True)

    for p in paths:
        out = dump_one(p, args.out)
        if out is None:
            print(f"FAIL {os.path.basename(p)}", file=sys.stderr)
            n_fail += 1
        else:
            n_ok += 1
            print(f"ok   {os.path.relpath(out)}")
    print(f"\n{n_ok} written, {n_fail} failed", file=sys.stderr)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
