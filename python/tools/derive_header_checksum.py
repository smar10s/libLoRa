"""Solve the explicit-header block and its checksum from raw symbol bins.

Uses the bin-to-value map and the CR4 code from ``derive_block_code.py``.
The header corpus varies the payload length, CR, and CRC flag.  Those are
known from each capture's sidecar.

The solver measures, in order:

1. The symbol layout.  It checks which low bits are constant or parity, and
   how many data bits remain above them.
2. The interleaver.  It searches every affine rule and keeps the unique one
   under which every header decodes to valid CR4 codewords.  The first three
   nibbles must also match the sidecar.
3. The checksum.  It solves the affine GF(2) map from the twelve header bits
   to the checksum bits, including any constant term.

Nothing from the library's coding layer is imported.

Usage:
    PYTHONPATH=python python python/tools/derive_header_checksum.py \
        [bins.jsonl] [block_code.json]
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
    decode_block,
    load_bins,
    solve_gf2,
)

SF = 7
HEADER_SYMBOLS = 8


def _header_rows(rows: dict[str, dict]) -> list[dict]:
    out = [r for r in rows.values() if r.get("corpus") == "header"]
    if not out:
        raise SystemExit("no header rows in the bins file")
    return sorted(out, key=lambda r: r["path"])


def measure_layout(values: list[list[int]]) -> dict:
    """Which low bits are fixed or parity, and the data width above them."""
    flat = [v for vs in values for v in vs]
    bit0_zero = all(v & 1 == 0 for v in flat)
    n = SF - 2
    bit1_parity = all(((v >> 1) & 1) == (((v >> 2) & ((1 << n) - 1))
                                         .bit_count() & 1) for v in flat)
    return {"bit0_zero": bit0_zero, "bit1_parity_of_data": bit1_parity,
            "data_bits": n if bit0_zero and bit1_parity else SF}


def expected_nibbles(row: dict) -> list[int]:
    plen, cr, crc = row["payload_len"], row["cr"], int(row["crc"])
    return [plen >> 4, plen & 0xF, (cr << 1) | crc]


def solve(rows: dict[str, dict], code: dict) -> dict:
    fn = VALUE_MAPS[code["value_map"]["chosen"]]
    generator = code["cr4"]["generator"]
    headers = _header_rows(rows)
    values = [[fn(b) for b in r["bins"][:HEADER_SYMBOLS]] for r in headers]

    layout = measure_layout(values)
    n = layout["data_bits"]
    shift = SF - n
    fields = [[v >> shift for v in vs] for vs in values]

    fits = []
    for a in range(n):
        for b in range(n):
            for c in range(n):
                rule = {"a": a, "b": b, "c": c}
                try:
                    decoded = [decode_block(f, n, generator, rule) for f in fields]
                except ValueError:
                    continue
                if all(d[:3] == expected_nibbles(r)
                       for d, r in zip(decoded, headers)):
                    fits.append((rule, decoded))
    if len(fits) != 1:
        raise AssertionError(f"{len(fits)} header interleaver rules fit")
    rule, decoded = fits[0]

    # Checksum bits: nibble 4 holds bits 0-3; nibble 3 holds bit 4 and zeros.
    spare = [d[3] >> 1 for d in decoded]
    if any(spare):
        raise AssertionError(f"nibble 3 carries more than one bit: {spare}")
    checks = [((d[3] & 1) << 4) | d[4] for d in decoded]

    # Twelve header bits plus a constant term in bit 12.
    inputs = [(r["payload_len"] << 4) | expected_nibbles(r)[2] | (1 << 12)
              for r in headers]
    masks = []
    for bit in range(5):
        m = solve_gf2(inputs, [(c >> bit) & 1 for c in checks])
        if m is None:
            raise AssertionError(f"checksum bit {bit} is not affine in the header")
        masks.append(m)
    constant = [(m >> 12) & 1 for m in masks]
    masks = [m & 0xFFF for m in masks]

    return {
        "layout": layout,
        "interleaver": rule,
        "checksum_constant": constant,
        "checksum_masks": [f"{m:012b}" for m in masks],
        "verified": len(headers),
        "total": len(headers),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bins", nargs="?", default=None)
    ap.add_argument("block_code", nargs="?", default=None,
                    help="JSON from derive_block_code.py; default: solve it now")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = load_bins(args.bins)
    code = (json.load(open(args.block_code)) if args.block_code
            else derive_block_code.solve(rows))
    spec = solve(rows, code)
    lay, r = spec["layout"], spec["interleaver"]
    print(f"header symbols: bit 0 zero {lay['bit0_zero']}, bit 1 parity "
          f"{lay['bit1_parity_of_data']}, {lay['data_bits']} data bits")
    print(f"header interleaver: symbol bit = ({r['a']}q + {r['b']}r + {r['c']}) "
          f"mod {lay['data_bits']}")
    print(f"checksum constant term: {spec['checksum_constant']}")
    print("checksum masks (bit 11 = payload length MSB, bit 0 = CRC flag):")
    for bit, m in enumerate(spec["checksum_masks"]):
        print(f"  chk[{bit}] = {m}")
    print(f"reproduces: {spec['verified']}/{spec['total']}")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(spec, fh, indent=2)
            fh.write("\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
