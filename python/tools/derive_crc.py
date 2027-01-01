"""Solve the payload CRC from raw symbol bins.

Uses the bin-to-value map, code, and interleaver from ``derive_block_code.py``.
The CRC nibbles are not whitened, so the solved code reads them directly.

The solver measures, in order:

1. The probe columns.  Each three-byte probe sets one message bit.  Its CRC
   minus the all-zero message's CRC is that bit's column.  No CRC model is
   assumed.
2. The convention.  The zero message fixes the initial value.  The first
   byte's columns are the polynomial and its shifts.  The last two bytes'
   columns are a plain XOR mask.
3. The general rule.  It checks the measured convention against every CRC-on
   capture, of every length.

Nothing from the library's coding layer is imported.

Usage:
    PYTHONPATH=python python python/tools/derive_crc.py [bins.jsonl] [block_code.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import derive_block_code  # noqa: E402
from derivation import VALUE_MAPS, decode_block, load_bins  # noqa: E402

SF = 7
HEADER_SYMBOLS = 8


def payload_nibbles(row: dict, code: dict) -> list[int]:
    """Every nibble in the data blocks, in transmitted order."""
    fn = VALUE_MAPS[code["value_map"]["chosen"]]
    spec = code[f"cr{row['cr']}"]
    width = spec["codeword_bits"]
    values = [fn(b) for b in row["bins"][HEADER_SYMBOLS:]]
    out: list[int] = []
    for start in range(0, len(values) - width + 1, width):
        out += decode_block(values[start:start + width], spec["data_bits"],
                            spec["generator"], spec["interleaver"])
    return out


def observed_crc(row: dict, code: dict) -> int:
    """The four CRC nibbles after the payload, low nibble first."""
    nibbles = payload_nibbles(row, code)
    n = 2 * row["payload_len"]
    if len(nibbles) < n + 4:
        raise RuntimeError(f"{row['path']}: {len(nibbles)} nibbles, need {n + 4}")
    c = nibbles[n:n + 4]
    return c[0] | (c[1] << 4) | (c[2] << 8) | (c[3] << 12)


def crc_model(data: bytes, poly: int, init: int) -> int:
    """The measured convention: a CRC over all but the last two bytes, then
    those two XORed in, the final byte in the low half."""
    crc = init
    for byte in data[:-2]:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ poly) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    for byte, shift in zip(data[-2:][::-1], (0, 8)):
        crc ^= byte << shift
    return crc


def solve(rows: dict[str, dict], code: dict) -> dict:
    probes = {r["path"].rsplit("_", 1)[-1][:-3]: r
              for r in rows.values() if r.get("corpus") == "crcpoly"}
    if "zero" not in probes:
        raise SystemExit("no CRC probe rows in the bins file")

    # The register is linear and invertible, so a zero CRC for the zero
    # message means a zero initial value.  Each one-bit probe minus the zero
    # message is that bit's column.
    zero = observed_crc(probes["zero"], code)

    def column(tag: str) -> int:
        return observed_crc(probes[tag], code) ^ zero

    byte0 = [column(f"m{k}") for k in range(8)]   # first byte, bit 0 first
    byte1 = [column(f"x{k}") for k in range(8)]   # second byte
    byte2_bit0 = column("xhi")                    # third byte, bit 0

    # A lone first byte passes through the register, so bit k of it must
    # come out as the polynomial times x^k.
    poly = byte0[0]
    shifts_ok = all(byte0[k] == _times_x(poly, k) for k in range(8))
    xor_high = all(byte1[k] == 1 << (8 + k) for k in range(8))
    xor_low = byte2_bit0 == 1
    if zero != 0:
        raise AssertionError(f"zero message gives {zero:#06x}, not 0")
    init = 0

    # The general check covers every length and every byte position.
    others = [r for r in rows.values() if r.get("crc")]
    bad = [r["path"] for r in others
           if observed_crc(r, code) != crc_model(bytes.fromhex(r["payload_hex"]),
                                                  poly, init)]
    return {
        "polynomial": f"{poly:#06x}",
        "init": f"{init:#06x}",
        "first_byte_columns": [f"{c:04x}" for c in byte0],
        "columns_are_shifts": shifts_ok,
        "second_byte_is_high_mask": xor_high,
        "third_byte_is_low_mask": xor_low,
        "verified": len(others) - len(bad),
        "total": len(others),
        "mismatches": bad,
    }


def _times_x(poly: int, k: int) -> int:
    """The register image of message bit ``k`` of a lone first byte."""
    crc = (1 << k) << 8
    for _ in range(8):
        crc = ((crc << 1) ^ poly) if crc & 0x8000 else (crc << 1)
        crc &= 0xFFFF
    return crc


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
    print(f"first-byte columns (bit 0 first): {spec['first_byte_columns']}")
    print(f"polynomial {spec['polynomial']}, initial value {spec['init']}; "
          f"columns are its shifts: {spec['columns_are_shifts']}")
    print(f"second byte XORs into the high half: {spec['second_byte_is_high_mask']}; "
          f"third byte into the low half: {spec['third_byte_is_low_mask']}")
    print(f"convention reproduces: {spec['verified']}/{spec['total']}")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(spec, fh, indent=2)
            fh.write("\n")
        print(f"wrote {args.out}")
    ok = (spec["columns_are_shifts"] and spec["second_byte_is_high_mask"]
          and spec["third_byte_is_low_mask"] and not spec["mismatches"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
