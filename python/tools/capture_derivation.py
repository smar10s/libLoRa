"""Capture the coding-layer derivation corpus.

The corpus is chosen to isolate coding-layer maps, not to be a general golden
set.  This pass covers the header checksum: SF7/BW125 carries five header
nibbles and no payload nibbles in the header block, so the block is exactly
the five explicit-header nibbles.

Usage:
    PYTHONPATH=python python python/tools/capture_derivation.py \\
        --clock-ppm 18.994 --set header
    PYTHONPATH=python python python/tools/capture_derivation.py \\
        --clock-ppm 18.994 --set payload
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))
sys.path.insert(0, os.path.join(_REPO, "..", "shesha", "client"))

from liblora.io import load_vector  # noqa: E402
from liblora.common import has_ldro  # noqa: E402
from liblora.hw.pluto import capture  # noqa: E402
from liblora.hw.rak import (  # noqa: E402
    FS,
    GAIN_DB,
    Rak,
    lo_offset,
    packet_seconds,
    trim_to_packet,
)

DEFAULT_OUT = os.path.join("captures", "derivation")
FREQ_HZ = 915_000_000


def _seq_payload(n: int) -> str:
    return bytes(i & 0xFF for i in range(n)).hex()


def _nibble_payload(nbytes: int, pos: int, value: int) -> str:
    """One nibble set, all others zero.  Low nibble of a byte comes first."""
    data = bytearray(nbytes)
    if pos % 2 == 0:
        data[pos // 2] |= value & 0xF
    else:
        data[pos // 2] |= (value & 0xF) << 4
    return bytes(data).hex()


def header_set(sf: int = 7, bw: int = 125_000) -> list[dict]:
    """Header-checksum corpus: length basis, CR, and the CRC flag.

    The eight length values span the 8-bit length field; the composites test
    linearity.  CR2-4 and the CRC-off case isolate the remaining four input
    bits at one length.
    """
    cases = [dict(sf=sf, bw=bw, cr=1, plen=n, crc=1)
             for n in (1, 2, 4, 8, 16, 32, 64, 128, 3, 5, 7, 255)]
    cases += [dict(sf=sf, bw=bw, cr=cr, plen=4, crc=1) for cr in (2, 3, 4)]
    cases += [dict(sf=sf, bw=bw, cr=1, plen=4, crc=0)]
    return cases


def payload_set(sf: int = 7, bw: int = 125_000, crc: int = 0) -> list[dict]:
    """Payload-chain corpus: single-nibble and single-bit basis, CRC off.

    A zero baseline plus one-nibble delta isolates the linear block code and
    interleaver: whitening and any fixed offset cancel in the difference.
    """
    cases: list[dict] = []
    nbytes = 32
    for cr in (1, 2, 3, 4):
        common = dict(sf=sf, bw=bw, cr=cr, crc=crc)
        cases.append({**common, "plen": nbytes, "tag": "base",
                      "payload": "00" * nbytes})
        for pos in (0, 1):
            for bit in range(4):
                cases.append({**common, "plen": nbytes,
                              "tag": f"bit{pos}_{bit}",
                              "payload": _nibble_payload(nbytes, pos, 1 << bit)})
        for pos in range(2, 16):
            cases.append({**common, "plen": nbytes, "tag": f"nib{pos}",
                          "payload": _nibble_payload(nbytes, pos, 1)})
        pattern = bytes((i * 0x11) & 0xFF for i in range(nbytes))
        ramp = bytes((i * 0x0F + 0x0F) & 0xFF for i in range(nbytes))
        cases += [
            {**common, "plen": nbytes, "tag": "pattern", "payload": pattern.hex()},
            {**common, "plen": nbytes, "tag": "ff", "payload": "ff" * nbytes},
            {**common, "plen": nbytes, "tag": "ramp", "payload": ramp.hex()},
        ]
        for n in (1, 2, 3, 4, 5, 8, 16, 32):
            cases.append({**common, "plen": n, "tag": "seq",
                          "payload": _seq_payload(n)})
    return cases


def crcpoly_set(sf: int = 7, bw: int = 125_000) -> list[dict]:
    """Three-byte messages that expose the CRC polynomial and XOR convention.

    The SX126x CRC covers all but the last two bytes, then XORs those two in.
    With a three-byte payload the first byte is the whole message and the last
    two are a direct XOR mask, so single-bit messages read the polynomial taps.
    """
    def case(payload, tag):
        return dict(sf=sf, bw=bw, cr=1, plen=3, crc=1,
                    payload=payload.hex(), tag=tag)

    cases = [case(bytes(3), "zero")]
    cases += [case(bytes([1 << b, 0, 0]), f"m{b}") for b in range(8)]
    cases += [case(bytes([0, 1 << b, 0]), f"x{b}") for b in range(8)]
    cases += [case(bytes([0, 0, 1]), "xhi")]
    return cases


def ldro_set() -> list[dict]:
    """LDRO layout: native configs against a same-SF non-LDRO control."""
    cases: list[dict] = []
    nbytes = 8
    for sf, bw in ((11, 125_000), (11, 250_000), (12, 125_000),
                   (12, 250_000), (12, 500_000)):
        common = dict(sf=sf, bw=bw, cr=1, crc=0)
        cases.append({**common, "plen": nbytes, "tag": "base",
                      "payload": "00" * nbytes})
        for pos in (0, 1):
            for bit in range(4):
                cases.append({**common, "plen": nbytes,
                              "tag": f"bit{pos}_{bit}",
                              "payload": _nibble_payload(nbytes, pos, 1 << bit)})
        for pos in range(2, 16):
            cases.append({**common, "plen": nbytes, "tag": f"nib{pos}",
                          "payload": _nibble_payload(nbytes, pos, 1)})
        cases.append({**common, "plen": nbytes, "tag": "seq",
                      "payload": _seq_payload(nbytes)})
    return cases


def name_of(c: dict) -> str:
    base = (f"sf{c['sf']}_bw{int(round(c['bw'] / 1000))}_cr{c['cr']}_"
            f"len{c['plen']}_crc{c['crc']}")
    tag = c.get("tag")
    return f"{base}_{tag}" if tag else base


def capture_one(client, rak: Rak, out: str, c: dict, clock_ppm: float,
                corpus: str) -> dict:
    payload = c.get("payload") or _seq_payload(c["plen"])
    path = os.path.join(out, name_of(c))
    rak.configure(c["sf"], c["bw"], c["cr"], payload, crc=bool(c["crc"]))
    side = capture(
        path, sf=c["sf"], bw=c["bw"], cr=c["cr"],
        lo_offset_hz=lo_offset(c["bw"]), freq_hz=FREQ_HZ, gain_db=GAIN_DB,
        duration=packet_seconds(c["sf"], c["bw"], c["cr"], c["plen"]) + 1.0,
        fs=FS, bw_hz=max(2 * c["bw"], 200_000), payload_hex=payload,
        client=client, on_ready=lambda: rak.tx_async(),
        source=f"derivation corpus: {corpus}",
    )
    side.update(corpus=corpus, crc=bool(c["crc"]), clock_ppm=clock_ppm,
                ldro=bool(has_ldro(c["sf"], c["bw"])),
                firmware=rak.firmware)
    with open(path + ".json", "w") as fh:
        json.dump(side, fh, indent=2)
        fh.write("\n")
    return side


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--set",
                    choices=("header", "payload", "crc", "crcpoly", "ldro"),
                    default="header")
    ap.add_argument("--clock-ppm", type=float, required=True,
                    help="measured RAK-vs-Pluto offset from clock_survey")
    ap.add_argument("--force", action="store_true",
                    help="recapture cases whose sidecar already exists")
    args = ap.parse_args(argv)

    if args.set == "header":
        cases = header_set()
    elif args.set == "crcpoly":
        cases = crcpoly_set()
    elif args.set == "ldro":
        cases = ldro_set()
    else:
        cases = payload_set(crc=1 if args.set == "crc" else 0)
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, f"{args.set}.jsonl")

    from shesha.client import DaemonClient
    from shesha.protocol import DaemonMode

    client = DaemonClient("192.168.2.1", 5555, timeout=10.0)
    client.connect()
    rak = None
    try:
        rak = Rak()
        if rak.firmware != "INTEROP2":
            raise RuntimeError(f"RAK runs {rak.firmware!r}, not INTEROP2")
        print(f"RAK {rak.port} firmware={rak.firmware} clock_ppm={args.clock_ppm}")
        with open(log_path, "a") as log:
            for c in cases:
                name = name_of(c)
                path = os.path.join(args.out, name)
                if os.path.exists(path + ".json") and not args.force:
                    print(f"  skip {name}")
                    continue
                t0 = time.time()
                side = capture_one(client, rak, args.out, c, args.clock_ppm,
                                   args.set)
                iq, meta = load_vector(path + ".iq")
                frac = len(trim_to_packet(iq)) / len(iq) if len(iq) else 0.0
                row = {"name": name, "crc": c["crc"], "plen": c["plen"],
                       "n_samples": side["n_samples"], "packet_frac": round(frac, 3),
                       "seconds": round(time.time() - t0, 1)}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(f"  {name} n={side['n_samples']} packet={frac:.2f} "
                      f"({row['seconds']}s)", flush=True)
    finally:
        try:
            client.set_mode(DaemonMode(0))
        finally:
            client.disconnect()
            if rak is not None:
                rak.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
