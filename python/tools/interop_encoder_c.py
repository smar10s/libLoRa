"""C encoder interop gate: C-encoded waveform -> RAK RX.

Validates the C encoder (``libLoRa``) against a real SX1262 receiver, mirroring
``interop_encoder.py`` for the Python encoder.  The C tool
(``build/tools/lora_tx``) encodes the payload, scales to 12-bit and streams it
through the shesha C client; this script only drives the RAK and checks the
decode, so the PHY under test is entirely the C library.

Usage:
    PYTHONPATH=python python python/tools/interop_encoder_c.py
    PYTHONPATH=python python python/tools/interop_encoder_c.py all
    PLEN=255 PYTHONPATH=python python python/tools/interop_encoder_c.py all
    LORA_TX_BIN=/path/to/lora_tx ...            # override the binary
    SYNC=0x2B ...                               # another sync byte
    PREAMBLE=16 ...                             # another preamble length
"""

from __future__ import annotations

import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))

from liblora.hw.interop import interop_payload  # noqa: E402
from liblora.hw.rak import Rak, packet_seconds, parse_rx  # noqa: E402

# The sync byte both sides use.  The RAK sends or expects it; the C tool
# expects or sends it.  Default is the private 0x12.
SYNC = int(os.environ.get("SYNC", "0x12"), 0)
PREAMBLE = os.environ.get("PREAMBLE")
PREAMBLE = int(PREAMBLE) if PREAMBLE else None
BIN = os.environ.get("LORA_TX_BIN", os.path.join(_REPO, "build", "tools", "lora_tx"))
COPIES = int(os.environ.get("COPIES", "3"))

DEFAULT_SPECS = ["5/125000/1", "6/500000/4", "7/125000/1", "7/250000/2",
                 "7/500000/4", "9/250000/1", "10/125000/3", "11/125000/1",
                 "11/250000/2", "12/125000/2", "12/250000/3", "12/500000/4"]


def trial(rak: Rak, sf: int, bw: int, cr: int, payload: bytes, retries: int = 4):
    cfg_kw = {"sync_word": SYNC}
    if PREAMBLE is not None:
        cfg_kw["preamble"] = PREAMBLE
    args = [BIN, "--sf", str(sf), "--bw", str(bw // 1000), "--cr", str(cr),
            "--payload", payload.hex(), "--repeat", str(COPIES),
            "--sync", f"0x{SYNC:02X}"]
    if PREAMBLE is not None:
        args += ["--preamble", str(PREAMBLE)]
    for attempt in range(1, retries + 1):
        rak.configure(sf, bw, cr, payload.hex(), **cfg_kw)
        proc = subprocess.run(args, capture_output=True, text=True)
        if proc.returncode != 0:
            continue
        read_t = max(6.0, 3.2 * packet_seconds(sf, bw, cr, len(payload), PREAMBLE)
                     + 5.0)
        got = parse_rx(rak.rx(timeout=read_t))
        if got and got[4] == payload.hex().upper():
            return attempt, got[1], got[2]
    return None


def main(argv: list[str]) -> int:
    plen = int(os.environ.get("PLEN", "32"))
    payload = interop_payload(plen)
    specs = argv[1:] or DEFAULT_SPECS
    if specs == ["all"]:
        specs = [f"{sf}/{bw}/{cr}" for sf in range(5, 13)
                 for bw in (125_000, 250_000, 500_000)
                 for cr in range(1, 5)]
    todo = [tuple(int(x) for x in s.split("/")) for s in specs]
    print(f"payload len={plen} {payload.hex().upper()} bin={BIN}", flush=True)

    rak = Rak()
    passed = 0
    try:
        for sf, bw, cr in todo:
            res = trial(rak, sf, bw, cr, payload)
            passed += res is not None
            att, rssi, snr = res if res else (None, None, None)
            print(f"{'PASS' if res else 'FAIL'} sf{sf}/bw{bw}/cr{cr} "
                  f"att={att} rssi={rssi} snr={snr}", flush=True)
    finally:
        rak.close()
    print(f"\n{passed}/{len(todo)} passed")
    return 0 if passed == len(todo) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
