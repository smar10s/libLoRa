"""Shared helpers for the coding-layer solvers.

The solvers recover the coding maps from raw symbol bins.  This module holds
the parts they share: loading the bins, applying a solved map, and decoding a
block with a solved code.  It imports nothing from the library's coding layer.
Each solver passes in what it has already solved; nothing here is a constant.
"""

from __future__ import annotations

import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))

# The extracted bins ship with the repository, so every solver runs without
# the raw captures.  The extractor rebuilds this file from the captures.
DEFAULT_BINS = os.path.join(_REPO, "docs", "data", "derivation", "bins.jsonl")


def load_bins(path: str | None = None) -> dict[str, dict]:
    """All extracted rows, keyed by capture file name."""
    rows: dict[str, dict] = {}
    with open(path or DEFAULT_BINS) as fh:
        for line in fh:
            row = json.loads(line)
            rows[row["path"]] = row
    if not rows:
        raise SystemExit(f"no rows in {path or DEFAULT_BINS}")
    return rows


# Candidate maps from a dechirped bin to the coded value.  The block-code
# solver keeps the one under which a one-bit payload change stays one bit.
VALUE_MAPS = {
    "identity": lambda x: x,
    "x ^ (x >> 1)": lambda x: x ^ (x >> 1),
    "prefix xor": lambda x: _prefix_xor(x),
}


def _prefix_xor(x: int) -> int:
    out, m = x, x >> 1
    while m:
        out ^= m
        m >>= 1
    return out


def changed_bits(base: list[int], other: list[int]) -> list[tuple[int, int]]:
    """Every (symbol, integer bit) that differs between two value streams."""
    out = []
    for s, (a, b) in enumerate(zip(base, other)):
        d = a ^ b
        k = 0
        while d:
            if d & 1:
                out.append((s, k))
            d >>= 1
            k += 1
    return out


def encode_nibble(nibble: int, generator: list[list[int]]) -> int:
    """Codeword bitmask (bit r = transmitted bit r) from solved generator rows."""
    out = 0
    for bit in range(4):
        if (nibble >> bit) & 1:
            for r in generator[bit]:
                out ^= 1 << r
    return out


def interleave_bit(spec: dict, q: int, r: int, n: int) -> int:
    """Symbol bit that carries codeword ``q`` bit ``r`` in an ``n``-bit field."""
    a, b, c = spec["a"], spec["b"], spec["c"]
    return (a * q + b * r + c) % n


def decode_block(values: list[int], n: int, generator: list[list[int]],
                 interleaver: dict) -> list[int]:
    """Nibbles carried by one block of symbol values.

    ``n`` is the number of data bits per symbol.  A codeword outside the
    solved code is an error: the solvers never correct.
    """
    table = {encode_nibble(v, generator): v for v in range(16)}
    out = []
    for q in range(n):
        cw = 0
        for r, value in enumerate(values):
            cw |= ((value >> interleave_bit(interleaver, q, r, n)) & 1) << r
        if cw not in table:
            raise ValueError(f"codeword {cw:#x} is not in the solved code")
        out.append(table[cw])
    return out


def solve_gf2(rows: list[int], rhs: list[int]) -> int | None:
    """A mask ``x`` with ``parity(row & x) == rhs`` for every row, or None.

    Raises if the system leaves a free variable, so a returned mask is the
    only one the data allows.
    """
    pivots: dict[int, tuple[int, int]] = {}
    for e, r in zip(rows, rhs):
        while e:
            p = e.bit_length() - 1
            if p in pivots:
                pe, pr = pivots[p]
                e ^= pe
                r ^= pr
            else:
                pivots[p] = (e, r)
                break
        else:
            if r:
                return None
    width = max((e.bit_length() for e in rows), default=0)
    if len(pivots) < width:
        raise ValueError(f"underdetermined: rank {len(pivots)} of {width}")
    sol = 0
    for p in sorted(pivots):
        e, r = pivots[p]
        lower = e & ((1 << p) - 1)
        if r ^ ((lower & sol).bit_count() & 1):
            sol |= 1 << p
    return sol
