"""Encoder interop gate: Pluto TX (liblora.mod) -> RAK RX.

Validates the Python encoder against a real SX1262 receiver.  Generates the
waveform from ``liblora.mod.encode`` (not from a capture), transmits it through
the Pluto DAC, and requires the RAK to decode the exact payload.  A
discriminative random payload is used so the reduced-rate header block's
carried nibbles are actually exercised (the golden vectors' sequential
``00 01 ...`` payloads carry no information there).

The trial logic lives in :mod:`liblora.hw.interop` so the pytest hardware gate and
this script drive the identical path.  One ``DaemonClient`` per process.

Usage:
    PYTHONPATH=python python python/tools/interop_encoder.py [sf/bw/cr ...]
    PYTHONPATH=python python python/tools/interop_encoder.py all
    PLEN=255 PYTHONPATH=python python python/tools/interop_encoder.py all
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))
sys.path.insert(0, os.path.join(_REPO, "..", "shesha", "client"))

from liblora.hw.interop import interop_payload, pluto_to_rak  # noqa: E402
from liblora.hw.rak import Rak  # noqa: E402

DEFAULT_SPECS = ["5/125000/1", "6/500000/4", "7/125000/1", "10/125000/3",
                 "11/125000/1", "11/250000/2", "12/125000/2", "12/250000/3",
                 "12/500000/4"]


def make_payload(plen: int) -> bytes:
    return interop_payload(plen)


def trial(client, rak: Rak, sf: int, bw: int, cr: int, payload: bytes,
          retries: int = 4):
    return pluto_to_rak(client, rak, sf, bw, cr, payload, retries=retries)


def main(argv: list[str]) -> int:
    plen = int(os.environ.get("PLEN", "32"))
    payload = make_payload(plen)
    specs = argv[1:] or DEFAULT_SPECS
    if specs == ["all"]:
        specs = [f"{sf}/{bw}/{cr}" for sf in range(5, 13)
                 for bw in (125_000, 250_000, 500_000)
                 for cr in range(1, 5)]
    todo = [tuple(int(x) for x in s.split("/")) for s in specs]
    print(f"payload len={plen} {payload.hex().upper()}", flush=True)

    from shesha.client import DaemonClient
    from shesha.protocol import DaemonMode

    client = DaemonClient("192.168.2.1", 5555, timeout=10.0)
    client.connect()
    rak = None
    passed = 0
    try:
        rak = Rak()
        for sf, bw, cr in todo:
            # A miss returns None; report it rather than crash the sweep.
            att, rssi, snr = trial(client, rak, sf, bw, cr, payload) or (None,) * 3
            passed += att is not None
            print(f"{'PASS' if att else 'FAIL'} sf{sf}/bw{bw}/cr{cr} "
                  f"att={att} rssi={rssi} snr={snr}", flush=True)
    finally:
        try:
            client.set_mode(DaemonMode(0))
        finally:
            client.disconnect()
            if rak is not None:
                rak.close()
    print(f"\n{passed}/{len(todo)} passed")
    return 0 if passed == len(todo) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
