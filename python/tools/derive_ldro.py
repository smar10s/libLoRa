"""Solve the low-data-rate payload layout from raw symbol bins.

The LDRO corpus has the three configs where the SX1262 enables the mode, and
two same-SF configs where it does not.  Each config has a zero baseline and
one-nibble deltas, as in the payload corpus.

For each config the solver measures:

1. How many payload nibbles ride in the header block.  These are the nibbles
   whose delta changes only the first eight symbols.
2. The symbol layout.  It checks whether bit 0 is always zero and bit 1 is
   the parity of the bits above it.  If so, the data field is two bits
   narrower than the SF.
3. The interleaver.  It searches every affine rule at that data width.  It
   keeps the unique one that reproduces every data-block delta and the
   sequential payload's difference from the baseline.

Uses the bin-to-value map and the CR1 code from ``derive_block_code.py``.
Nothing from the library's coding layer is imported.

Usage:
    PYTHONPATH=python python python/tools/derive_ldro.py [bins.jsonl] [block_code.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import derive_block_code  # noqa: E402
from derivation import (  # noqa: E402
    VALUE_MAPS,
    changed_bits,
    encode_nibble,
    interleave_bit,
    load_bins,
)

CONFIGS = ((11, 125), (12, 125), (12, 250), (11, 250), (12, 500))
HEADER_SYMBOLS = 8
CODEWORD_BITS = 5  # CR1


def _cases(pos: int) -> list[tuple[str, int]]:
    if pos in (0, 1):
        return [(f"bit{pos}_{b}", b) for b in range(4)]
    return [(f"nib{pos}", 0)]


def layout_holds(values: list[int], sf: int) -> bool:
    """Bit 0 is zero and bit 1 is the parity of the bits above it."""
    mask = (1 << (sf - 2)) - 1
    return all((v & 1) == 0 and ((v >> 1) & 1) == (((v >> 2) & mask)
                                                    .bit_count() & 1)
               for v in values)


def solve_config(rows: dict[str, dict], sf: int, bw: int, code: dict) -> dict:
    fn = VALUE_MAPS[code["value_map"]["chosen"]]
    generator = code["cr1"]["generator"]
    p = f"sf{sf}_bw{bw}_cr1_len8_crc0_"
    base = [fn(b) for b in rows[p + "base.iq"]["bins"]]

    deltas = {}
    for pos in range(16):
        for tag, bit in _cases(pos):
            other = [fn(b) for b in rows[p + tag + ".iq"]["bins"]]
            deltas[(pos, bit)] = changed_bits(base, other)

    in_header = [pos for pos in range(16)
                 if all(s < HEADER_SYMBOLS for s, _ in deltas[(pos, 0)])]
    k = len(in_header)
    if in_header != list(range(k)):
        raise AssertionError(f"sf{sf}/bw{bw}: header nibbles {in_header}")

    reduced = layout_holds(base[HEADER_SYMBOLS:], sf)
    n = sf - 2 if reduced else sf
    shift = sf - n

    # The sequential payload against the zero baseline.  The code is linear
    # and whitening is an XOR, so the difference is the code image of the
    # payload itself.  It exercises every codeword bit, not just bits 0 and 4.
    seq = bytes.fromhex(rows[p + "seq.iq"]["payload_hex"])
    seq_nibbles = [v for byte in seq for v in (byte & 0xF, byte >> 4)]
    seq_delta = changed_bits(base, [fn(b) for b in rows[p + "seq.iq"]["bins"]])

    def predict(rule, nibbles: dict[int, int]) -> list[tuple[int, int]]:
        cells: set[tuple[int, int]] = set()
        for pos, value in nibbles.items():
            if pos < k:
                continue
            block, q = divmod(pos - k, n)
            cw = encode_nibble(value, generator)
            for r in range(CODEWORD_BITS):
                if (cw >> r) & 1:
                    cells ^= {(HEADER_SYMBOLS + block * CODEWORD_BITS + r,
                               interleave_bit(rule, q, r, n) + shift)}
        return sorted(cells)

    def data_cells(pts):
        return sorted((s, b) for s, b in pts if s >= HEADER_SYMBOLS and b >= shift)

    def fits(rule):
        for (pos, bit), pts in deltas.items():
            if pos >= k and data_cells(pts) != predict(rule, {pos: 1 << bit}):
                return False
        return data_cells(seq_delta) == predict(rule, dict(enumerate(seq_nibbles)))

    rules = [{"a": a, "b": b, "c": c}
             for a in range(n) for b in range(n) for c in range(n)
             if fits({"a": a, "b": b, "c": c})]
    if len(rules) != 1:
        raise AssertionError(f"sf{sf}/bw{bw}: {len(rules)} interleaver rules fit")
    blocks = 1 + (15 - k) // n
    return {"sf": sf, "bw_khz": bw, "header_payload_nibbles": k,
            "reduced_layout": reduced, "data_bits": n,
            "interleaver": rules[0], "verified_deltas": 16 - k,
            "data_blocks_spanned": blocks}


def solve(rows: dict[str, dict], code: dict) -> dict:
    return {"configs": [solve_config(rows, sf, bw, code) for sf, bw in CONFIGS]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bins", nargs="?", default=None)
    ap.add_argument("block_code", nargs="?", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = load_bins(args.bins)
    code = (json.load(open(args.block_code)) if args.block_code
            else derive_block_code.solve(rows))
    spec = solve(rows, code)
    for c in spec["configs"]:
        r = c["interleaver"]
        print(f"sf{c['sf']}/bw{c['bw_khz']}: {c['header_payload_nibbles']} payload "
              f"nibbles in the header; reduced layout {c['reduced_layout']}; "
              f"{c['data_bits']} data bits; symbol bit = ({r['a']}q + {r['b']}r + "
              f"{r['c']}) mod {c['data_bits']}; {c['verified_deltas']} deltas over "
              f"{c['data_blocks_spanned']} block(s)")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(spec, fh, indent=2)
            fh.write("\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
