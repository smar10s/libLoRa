"""Solve the whitening sequence and its register from raw symbol bins.

Uses the bin-to-value map, code, and interleaver from ``derive_block_code.py``.
Each capture's payload is known from its sidecar.  The raw payload nibbles
are the payload XOR the whitening sequence, so their XOR with the payload is
the sequence itself.

The solver measures, in order:

1. The sequence.  Every CRC-on capture at SF7 gives a prefix of it, one byte
   per payload byte.  All prefixes must agree.  The 255-byte captures cover
   every byte position.
2. That the CRC is not whitened.  The raw CRC nibbles must equal the payload
   CRC computed with the convention from ``derive_crc.py``.
3. The register.  It solves the 8x8 GF(2) map from one sequence byte to the
   next and checks that it regenerates the whole sequence from the first
   byte.

No library decoder, table, or check is used.

Usage:
    PYTHONPATH=python python python/tools/derive_whitening.py [bins.jsonl]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import derive_block_code  # noqa: E402
import derive_crc  # noqa: E402
from derivation import load_bins, solve_gf2  # noqa: E402

SF = 7


def sequence_prefixes(rows: dict[str, dict], code: dict) -> dict[str, bytes]:
    """One whitening prefix per capture, from its raw payload nibbles."""
    out = {}
    for name, r in sorted(rows.items()):
        if r["sf"] != SF or not r["crc"]:
            continue
        payload = bytes.fromhex(r["payload_hex"])
        nibbles = derive_crc.payload_nibbles(r, code)
        raw = bytes(nibbles[2 * i] | (nibbles[2 * i + 1] << 4)
                    for i in range(len(payload)))
        out[name] = bytes(a ^ b for a, b in zip(raw, payload))
    return out


def solve(rows: dict[str, dict], code: dict, crc: dict) -> dict:
    prefixes = sequence_prefixes(rows, code)
    longest = max(prefixes.values(), key=len)
    disagree = [n for n, p in prefixes.items() if longest[:len(p)] != p]
    full = sum(1 for p in prefixes.values() if len(p) == 255)

    poly, init = int(crc["polynomial"], 16), int(crc["init"], 16)
    crc_bad = [n for n, r in rows.items()
               if r["sf"] == SF and r["crc"]
               and derive_crc.observed_crc(r, code)
               != derive_crc.crc_model(bytes.fromhex(r["payload_hex"]), poly, init)]

    # Next-byte map: output bit j of byte i+1 is parity(byte i & mask_j).
    seq = longest
    masks = [solve_gf2(list(seq[:-1]), [(b >> j) & 1 for b in seq[1:]])
             for j in range(8)]
    if any(m is None for m in masks):
        raise AssertionError("the sequence is not an 8-bit linear recurrence")

    def step(s: int) -> int:
        return sum((((s & m).bit_count()) & 1) << j for j, m in enumerate(masks))

    regen = [seq[0]]
    for _ in range(len(seq) - 1):
        regen.append(step(regen[-1]))
    shift_left = all(masks[j] == 1 << (j - 1) for j in range(1, 8))

    return {
        "length": len(seq),
        "captures": len(prefixes),
        "full_length_captures": full,
        "prefixes_disagree": disagree,
        "crc_unwhitened_mismatches": crc_bad,
        "seed": f"{seq[0]:#04x}",
        "next_byte_masks": [f"{m:08b}" for m in masks],
        "shift_left_with_feedback": shift_left,
        "taps": f"{masks[0]:#04x}",
        "regenerates": bytes(regen) == seq,
        "sequence_hex": seq.hex(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bins", nargs="?", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = load_bins(args.bins)
    code = derive_block_code.solve(rows)
    crc = derive_crc.solve(rows, code)
    spec = solve(rows, code, crc)
    print(f"sequence: {spec['length']} bytes from {spec['captures']} captures "
          f"({spec['full_length_captures']} at 255 B); disagreeing: "
          f"{len(spec['prefixes_disagree'])}")
    print(f"CRC nibbles unwhitened: "
          f"{not spec['crc_unwhitened_mismatches']}")
    print(f"next-byte map rows (bit 0 first): {spec['next_byte_masks']}")
    print(f"register: seed {spec['seed']}, shift left, feedback = parity of "
          f"bits {spec['taps']} -> bit 0: {spec['shift_left_with_feedback']}; "
          f"regenerates all {spec['length']} bytes: {spec['regenerates']}")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(spec, fh, indent=2)
            fh.write("\n")
        print(f"wrote {args.out}")
    ok = (spec["length"] == 255 and not spec["prefixes_disagree"]
          and not spec["crc_unwhitened_mismatches"] and spec["regenerates"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
