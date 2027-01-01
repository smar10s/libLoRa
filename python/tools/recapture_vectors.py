"""Recapture the 96 golden vectors at 2.5 MSPS via shesha and revalidate on the RAK.

Two passes (one RAK does both roles sequentially):
  Phase 1 - capture: for each config, configure the RAK as a TX beacon and
            capture via liblora.hw.pluto.capture().  The RAK TX is fired from a
            thread (on_ready) so the capture drain is not stalled; a blocking
            wait drops ~200 frames per capture.
  Phase 2 - revalidate: for each config, reconfigure the RAK as RX and replay
            the captured packet through the Pluto DAC; require the RAK to
            decode the known payload.  Writes a `validation` block.

Two passes avoid the ~2 s window after the RAK's own TX during which it cannot
receive.

Usage:
    PYTHONPATH=python python python/tools/recapture_vectors.py [--out DIR]
        [--only sf7_bw125_cr1,...] [--retries 3] [--phase capture|validate|both]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))
sys.path.insert(0, os.path.join(_REPO, "..", "shesha", "client"))

from liblora.io import load_vector  # noqa: E402
from liblora.hw.pluto import capture  # noqa: E402
from liblora.hw.rak import (  # noqa: E402
    DEFAULT_PLEN,
    FS,
    GAIN_DB,
    TX_ATTEN_DB,
    Rak,
    configs,
    default_payload,
    lo_offset,
    name_of,
    packet_seconds,
    parse_rx,
    parse_sf_list,
    trim_to_packet,
)
from liblora.hw.tx import transmit  # noqa: E402

DEFAULT_OUT = os.path.join("captures", "shesha-2.5msps")


def capture_one(client, rak: Rak, out_dir: str, sf: int, bw: int, cr: int,
                plen: int, payload: str):
    rak.configure(sf, bw, cr, payload)
    dur = packet_seconds(sf, bw, cr, plen) + 1.0
    return capture(os.path.join(out_dir, name_of(sf, bw, cr, plen)),
                   sf=sf, bw=bw, cr=cr,
                   lo_offset_hz=lo_offset(bw), freq_hz=915_000_000,
                   gain_db=GAIN_DB, duration=dur, fs=FS,
                   bw_hz=max(2 * bw, 200_000),
                   payload_hex=payload, client=client,
                   on_ready=lambda: rak.tx_async())


def validate_one(client, rak: Rak, out_dir: str, sf: int, bw: int, cr: int,
                 plen: int, payload: str):
    path = os.path.join(out_dir, name_of(sf, bw, cr, plen))
    iq, meta = load_vector(path + ".iq")
    seg = trim_to_packet(iq)
    rak.configure(sf, bw, cr, payload)
    # Replay a few copies: the daemon's first TX copy is often shredded by a
    # startup gap, so a later copy is what the RAK syncs on.
    transmit(client, np.tile(seg, 3), fs=meta["sample_rate_hz"],
             freq_hz=915_000_000,
             bw_hz=max(3 * bw, 1_000_000), atten_db=TX_ATTEN_DB)
    client.tx_stop()
    time.sleep(0.2)
    timeout = packet_seconds(sf, bw, cr, plen) + 5.0
    got = parse_rx(rak.rx(timeout=timeout))
    if got is None:
        return None
    rx_plen, rssi, snr, _t_us, hexstr = got
    if rx_plen != plen or hexstr != payload.upper():
        return None
    return {"rx_rssi": rssi, "rx_snr": snr, "payload_len": rx_plen}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--only", default=None)
    ap.add_argument("--sf", default=None,
                    help="comma-separated SFs; default: codec SF5-12")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--plen", type=int, default=DEFAULT_PLEN,
                    help="payload length in bytes (1-255); default 32")
    ap.add_argument("--payload", default=None,
                    help="explicit payload hex; must match --plen if given")
    ap.add_argument("--phase", choices=("capture", "validate", "both"),
                    default="both")
    args = ap.parse_args(argv)

    plen = args.plen
    payload = args.payload.upper() if args.payload else default_payload(plen)
    if len(bytes.fromhex(payload)) != plen:
        ap.error("--payload hex length does not match --plen")

    todo = configs(sfs=parse_sf_list(args.sf)) if args.sf else configs()
    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        todo = [c for c in todo if name_of(*c, plen) in wanted]
    if not todo:
        ap.error("no configs selected")
    os.makedirs(args.out, exist_ok=True)

    from shesha.client import DaemonClient
    from shesha.protocol import DaemonMode

    client = DaemonClient("192.168.2.1", 5555, timeout=10.0)
    client.connect()
    rak = None
    try:
        rak = Rak()
        if args.phase in ("capture", "both"):
            print("== phase 1: capture ==", flush=True)
            for sf, bw, cr in todo:
                name = name_of(sf, bw, cr, plen)
                t0 = time.time()
                side = capture_one(client, rak, args.out, sf, bw, cr,
                                   plen, payload)
                print(f"  captured {name} n={side['n_samples']} "
                      f"({time.time()-t0:.1f}s)", flush=True)

        if args.phase in ("validate", "both"):
            print("== phase 2: revalidate ==", flush=True)
            failed = []
            for sf, bw, cr in todo:
                name = name_of(sf, bw, cr, plen)
                path = os.path.join(args.out, name)
                if not os.path.exists(path + ".iq"):
                    failed.append(name)
                    print(f"  MISSING {name}", flush=True)
                    continue
                val = None
                for attempt in range(1, args.retries + 1):
                    val = validate_one(client, rak, args.out, sf, bw, cr,
                                       plen, payload)
                    if val is not None:
                        break
                if val is None:
                    failed.append(name)
                    print(f"  FAIL {name}", flush=True)
                    continue
                with open(path + ".json") as f:
                    side = json.load(f)
                side["validation"] = {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "method": "pluto_styx_replay_to_rak",
                    "tx_atten_db": TX_ATTEN_DB,
                    "attempt": attempt,
                    **val,
                }
                with open(path + ".json", "w") as f:
                    json.dump(side, f, indent=2)
                print(f"  ok   {name} rssi={val['rx_rssi']} snr={val['rx_snr']} "
                      f"att={attempt}", flush=True)
            print(f"\n{len(todo)-len(failed)}/{len(todo)} validated")
            if failed:
                print("failed:", " ".join(failed))
                return 1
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
