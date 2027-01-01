"""C decoder interop gate: RAK TX -> Pluto RX -> C decoder.

Validates the C decoder (``libLoRa``) against a real SX1262 transmitter,
mirroring ``interop.rak_to_pluto`` for the Python decoder.  The C tool
(``build/tools/lora_rx``) captures IQ through the shesha C client, removes the
RX LO offset, and decodes with ``lora_decode_iq``; this script only drives the
RAK and checks the decode, so the PHY under test is entirely the C library.

The tool prints ``READY`` on stdout once the capture stream is live; this
script then triggers the RAK transmit (the same handshake Python's
``capture(on_ready=...)`` uses).

Usage:
    PYTHONPATH=python python python/tools/interop_decoder_c.py
    PYTHONPATH=python python python/tools/interop_decoder_c.py all
    PLEN=255 PYTHONPATH=python python python/tools/interop_decoder_c.py all
    LORA_RX_BIN=/path/to/lora_rx ...            # override the binary
    SYNC=0x2B ...                               # another sync byte
    PREAMBLE=16 ...                             # another preamble length
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))

from liblora.hw.interop import interop_payload  # noqa: E402
from liblora.hw.rak import Rak, lo_offset, packet_seconds  # noqa: E402

# The sync byte both sides use.  The RAK sends or expects it; the C tool
# expects or sends it.  Default is the private 0x12.
SYNC = int(os.environ.get("SYNC", "0x12"), 0)
PREAMBLE = os.environ.get("PREAMBLE")
PREAMBLE = int(PREAMBLE) if PREAMBLE else None
BIN = os.environ.get("LORA_RX_BIN", os.path.join(_REPO, "build", "tools", "lora_rx"))

DEFAULT_SPECS = ["5/125000/1", "6/500000/4", "7/125000/1", "7/250000/2",
                 "7/500000/4", "9/250000/1", "10/125000/3", "11/125000/1",
                 "11/250000/2", "12/125000/2", "12/250000/3", "12/500000/4"]


def _consume_process(proc, timeout: float, on_ready) -> str | None:
    """Read decoder output with a watchdog and concurrent stderr drain."""
    decoded = None
    timed_out = threading.Event()

    def drain_stderr() -> None:
        try:
            for _ in proc.stderr:
                pass
        except Exception:
            pass

    def kill() -> None:
        timed_out.set()
        try:
            proc.kill()
        except Exception:
            pass

    reader = threading.Thread(target=drain_stderr, daemon=True)
    reader.start()
    watchdog = threading.Timer(timeout, kill)
    watchdog.start()
    try:
        for line in proc.stdout:
            line = line.strip()
            if line == "READY":
                on_ready()
            elif line.startswith("DECODED"):
                parts = line.split()
                decoded = parts[1] if len(parts) > 1 else None
            elif line.startswith("NODECODE"):
                decoded = None
        proc.wait()
    except (OSError, ValueError, subprocess.SubprocessError):
        decoded = None
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        reader.join(timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            try:
                stream.close()
            except Exception:
                pass
    return None if timed_out.is_set() else decoded


def _run_capture(sf: int, bw: int, cr: int, payload_len: int, rak: Rak,
                 timeout: float):
    """Launch lora_rx, trigger the RAK on READY, return the decoded hex or None."""
    dur = packet_seconds(sf, bw, cr, payload_len, PREAMBLE) + 1.0
    args = [
        BIN, "--sf", str(sf), "--bw", str(bw // 1000), "--cr", str(cr),
        "--fs", "2500000", "--freq", "915000000",
        "--lo-offset", str(lo_offset(bw)),
        "--capture-bw", str(max(2 * bw, 200_000)),
        "--duration", f"{dur:.3f}", "--sync", f"0x{SYNC:02X}",
    ]
    proc = subprocess.Popen(args, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    return _consume_process(proc, timeout, rak.tx_async)


def trial(rak: Rak, sf: int, bw: int, cr: int, payload: bytes, retries: int = 3):
    cfg_kw = {"sync_word": SYNC}
    if PREAMBLE is not None:
        cfg_kw["preamble"] = PREAMBLE
    for attempt in range(1, retries + 1):
        rak.configure(sf, bw, cr, payload.hex(), **cfg_kw)
        timeout = max(20.0, 4.0 * packet_seconds(sf, bw, cr, len(payload), PREAMBLE)
                      + 10.0)
        decoded = _run_capture(sf, bw, cr, len(payload), rak, timeout)
        if decoded == payload.hex().upper():
            return attempt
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
            att = trial(rak, sf, bw, cr, payload)
            passed += att is not None
            print(f"{'PASS' if att else 'FAIL'} sf{sf}/bw{bw}/cr{cr} att={att}",
                  flush=True)
    finally:
        rak.close()
    print(f"\n{passed}/{len(todo)} passed")
    return 0 if passed == len(todo) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
