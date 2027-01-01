"""Solve the payload block code and interleaver from raw symbol bins.

The payload corpus has an all-zero baseline and payloads that differ from it
in one bit or one nibble.  Whitening and any fixed offset are the same in both
captures, so they cancel in the difference.  What is left is the image of one
codeword in the symbol stream.

The solver measures, in order:

1. The bin-to-value map.  It keeps the candidate under which a one-bit
   payload change moves exactly one bit in each changed symbol.
2. The block shape.  The first symbol each nibble touches gives the symbols
   per block and the codewords per block.
3. The generator.  The symbols a single data bit changes are its codeword.
4. The interleaver.  Every (codeword, codeword bit, symbol bit) triple must
   fit one affine rule.  The solver searches every rule and keeps the unique
   fit.

Nothing from the library's coding layer is imported.

Usage:
    PYTHONPATH=python python python/tools/derive_block_code.py [bins.jsonl]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from derivation import VALUE_MAPS, changed_bits, interleave_bit, load_bins  # noqa: E402

SF = 7
HEADER_SYMBOLS = 8
POSITIONS = range(16)


def _cases(pos: int) -> list[tuple[str, int]]:
    """(capture tag, data bit) pairs for one nibble position."""
    if pos in (0, 1):
        return [(f"bit{pos}_{b}", b) for b in range(4)]
    return [(f"nib{pos}", 0)]


def _prefix(cr: int) -> str:
    return f"sf{SF}_bw125_cr{cr}_len32_crc0_"


def choose_value_map(rows: dict[str, dict]) -> dict:
    """The bin-to-value map under which every delta is one bit per symbol."""
    scores = {}
    for name, fn in VALUE_MAPS.items():
        multi = 0
        for cr in (1, 2, 3, 4):
            p = _prefix(cr)
            base = [fn(b) for b in rows[p + "base.iq"]["bins"]]
            for pos in POSITIONS:
                for tag, _ in _cases(pos):
                    other = [fn(b) for b in rows[p + tag + ".iq"]["bins"]]
                    multi += sum(1 for a, b in zip(base, other)
                                 if (a ^ b).bit_count() > 1)
        scores[name] = multi
    clean = [n for n, m in scores.items() if m == 0]
    if len(clean) != 1:
        raise AssertionError(f"no unique bin-to-value map: {scores}")
    return {"chosen": clean[0], "multi_bit_symbols": scores}


def solve_cr(rows: dict[str, dict], cr: int, value_map: str) -> dict:
    fn = VALUE_MAPS[value_map]
    p = _prefix(cr)
    base = [fn(b) for b in rows[p + "base.iq"]["bins"][HEADER_SYMBOLS:]]

    deltas = {}
    for pos in POSITIONS:
        for tag, bit in _cases(pos):
            other = [fn(b) for b in rows[p + tag + ".iq"]["bins"][HEADER_SYMBOLS:]]
            deltas[(pos, bit)] = changed_bits(base, other)

    # Block shape: nibbles that start in the same symbol share a block.
    first = {pos: min(s for s, _ in deltas[(pos, 0)]) for pos in POSITIONS}
    starts = sorted(set(first.values()))
    symbols_per_block = starts[1] - starts[0]
    codewords_per_block = sum(1 for v in first.values() if v == starts[0])
    for pos, s in first.items():
        if s != (pos // codewords_per_block) * symbols_per_block:
            raise AssertionError(f"CR{cr}: nibble {pos} starts at symbol {s}")

    # Generator: data bit b of nibble 0 changes codeword 0 at these bits.
    generator = [sorted(s for s, _ in deltas[(0, b)]) for b in range(4)]

    # Interleaver: one (codeword, codeword bit, symbol bit) triple per change.
    n = codewords_per_block
    triples = set()
    for (pos, bit), pts in deltas.items():
        block, q = divmod(pos, n)
        for s, k in pts:
            triples.add((q, s - block * symbols_per_block, k))
    fits = [{"a": a, "b": b, "c": c}
            for a in range(n) for b in range(n) for c in range(n)
            if all(interleave_bit({"a": a, "b": b, "c": c}, q, r, n) == k
                   for q, r, k in triples)]
    if len(fits) != 1:
        raise AssertionError(f"CR{cr}: {len(fits)} interleaver rules fit")
    rule = fits[0]

    # Every delta must be reproduced exactly, no more and no less.
    for (pos, bit), pts in deltas.items():
        block, q = divmod(pos, n)
        want = sorted((block * symbols_per_block + r,
                       interleave_bit(rule, q, r, n))
                      for r in generator[bit])
        if sorted(pts) != want:
            raise AssertionError(f"CR{cr} nibble {pos} bit {bit}: "
                                 f"{sorted(pts)} != {want}")

    return {
        "codeword_bits": symbols_per_block,
        "data_bits": n,
        "generator": generator,
        "interleaver": rule,
        "observed_cells": len(triples),
        "verified_deltas": len(deltas),
    }


def solve(rows: dict[str, dict]) -> dict:
    vm = choose_value_map(rows)
    spec = {"sf": SF, "value_map": vm}
    for cr in (1, 2, 3, 4):
        spec[f"cr{cr}"] = solve_cr(rows, cr, vm["chosen"])
    # Observation, not an input: the shorter codes are the CR4 rows truncated.
    cr4 = spec["cr4"]["generator"]
    spec["cr2_cr3_truncate_cr4"] = all(
        spec[f"cr{cr}"]["generator"] == [[r for r in row if r < cr + 4]
                                         for row in cr4]
        for cr in (2, 3))
    return spec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bins", nargs="?", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    spec = solve(load_bins(args.bins))
    vm = spec["value_map"]
    print(f"bin-to-value map: {vm['chosen']}  (multi-bit symbols per candidate: "
          f"{vm['multi_bit_symbols']})")
    for cr in (1, 2, 3, 4):
        s = spec[f"cr{cr}"]
        r = s["interleaver"]
        print(f"CR{cr}: {s['data_bits']} codewords x {s['codeword_bits']} bits; "
              f"generator {s['generator']}; symbol bit = "
              f"({r['a']}q + {r['b']}r + {r['c']}) mod {s['data_bits']}; "
              f"{s['observed_cells']} cells, {s['verified_deltas']} deltas")
    print(f"CR2/CR3 are CR4 truncated: {spec['cr2_cr3_truncate_cr4']}")
    text = json.dumps(spec, indent=2) + "\n"
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
