#!/usr/bin/env python3
"""All-config over-the-air soak on the shipped radio path.

Both directions run through the on-device radio probe, which uses only the
public radio API on the Pluto. RAK-to-Pluto cases exercise the streaming
receiver and its decode worker. Pluto-to-RAK cases exercise the encoder and
the transmit path. Each cycle visits every SF/BW/CR at each payload length,
in shuffled order. Direction alternates by block, and the block order
flips each cycle.

Each case writes one JSONL line: config, payload, pass/fail and failure
kind. A receive case also records the measured preamble, the detection
count, and the carrier offset, SNR and RSSI. Transport failures are kept
apart from radio misses, so the pass rate is a radio number. The log's
``.meta.json`` records the probe binary hash and the git HEAD.

One cycle is also the all-config on-device interop gate. ``--preamble``
sets the preamble the RAK sends; the receiver is not told, it measures it.

Usage:
    PYTHONPATH=python python python/tools/soak.py --hours 4
    PYTHONPATH=python python python/tools/soak.py --cycles 1 --plens 32,255
    PYTHONPATH=python python python/tools/soak.py --cycles 1 --preamble 16
    PYTHONPATH=python python python/tools/soak.py --direction rak2pluto --cycles 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))

from liblora.hw import probe as pl  # noqa: E402
from liblora.hw.interop import interop_payload  # noqa: E402
from liblora.hw.rak import (  # noqa: E402
    Rak,
    effective_preamble,
    lo_offset,
    packet_seconds,
    parse_rx,
)

FS = 2_500_000
FREQ_HZ = 915_000_000


def _sha256(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def run_provenance(probe: str, args: argparse.Namespace) -> dict:
    st = os.stat(probe)
    return {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "fs": FS,
        "stream_rate_hz": args.stream_rate,
        "freq_hz": FREQ_HZ,
        "preamble": args.preamble,
        "probe": {
            "size": st.st_size,
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S",
                                   time.localtime(st.st_mtime)),
            "sha256": _sha256(probe),
        },
    }


def _probe_cmd(mode: str, sf: int, bw: int, cr: int, payload: bytes,
               stream_rate: int, duration: float,
               preamble: int | None = None) -> str:
    # The receiver is never told the preamble; it measures it.
    cmd = (f"{pl.PROBE_REMOTE} {mode} --sf {sf} --bw {bw / 1000:g} --cr {cr}"
           f" --fs {FS} --freq {FREQ_HZ} --lo-offset {lo_offset(bw)}"
           f" --stream-rate {stream_rate} --duration {duration:.2f}"
           f" --payload {payload.hex()}")
    if preamble is not None:
        cmd += f" --preamble {preamble}"
    return cmd


def run_rak2pluto(rak: Rak, sf: int, bw: int, cr: int, plen: int,
                  payload: bytes, stream_rate: int, preamble: int) -> dict:
    """One RAK TX -> Pluto streaming RX attempt."""
    toa = packet_seconds(sf, bw, cr, plen, preamble)
    duration = pl.rx_duration_s(sf, bw, cr, plen, preamble)
    watchdog_s = duration + 30.0
    want_pre = effective_preamble(sf, preamble)
    rak.configure(sf, bw, cr, payload.hex(), preamble=preamble)
    cmd = _probe_cmd("rx", sf, bw, cr, payload, stream_rate, duration)
    proc = subprocess.Popen(pl.ssh_args(cmd), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    err: list[str] = []

    def drain() -> None:
        try:
            for line in proc.stderr:
                err.append(line)
        except Exception:
            pass

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    timed_out = threading.Event()

    def on_timeout() -> None:
        timed_out.set()
        proc.kill()

    watchdog = threading.Timer(watchdog_s, on_timeout)
    watchdog.start()
    ready = False
    event: dict | None = None
    summary: dict = {}
    try:
        for line in proc.stdout:
            line = line.strip()
            if line == "READY" and not ready:
                ready = True
                rak.tx_async()
            elif line.startswith("DECODED "):
                parts = line.split()
                event = {"decoded": parts[1], **pl.parse_fields(line)}
            elif line.startswith("SUMMARY "):
                summary = pl.parse_fields(line)
        proc.wait(timeout=10)
    except Exception as exc:  # noqa: BLE001
        err.append(f"harness: {exc}\n")
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        reader.join(timeout=2)
        for stream in (proc.stdout, proc.stderr):
            try:
                stream.close()
            except Exception:
                pass
    stderr_text = "".join(err)
    decoded = event["decoded"] if event else None
    detections = summary.get("detections")
    if decoded is not None:
        failure = None
    elif timed_out.is_set():
        failure = "timeout"
    elif pl.is_transport_error(stderr_text):
        failure = "transport"
    elif not ready:
        failure = "no_ready"
    elif detections == 0:
        failure = "detector_miss"
    else:
        failure = "decode_miss"
    got_pre = event.get("pre") if event else None
    payload_ok = decoded is not None and decoded.upper() == payload.hex().upper()
    if decoded is not None and not payload_ok:
        failure = "wrong_payload"
    elif payload_ok and got_pre != want_pre:
        failure = "wrong_preamble"
    return {
        "ok": failure is None,
        "failure": failure,
        "decoded": decoded,
        "preamble_sent": want_pre,
        "preamble_measured": got_pre,
        "detections": detections,
        "cfo_hz": event.get("cfo") if event else None,
        "snr_db": event.get("snr") if event else None,
        "rssi_db": event.get("rssi") if event else None,
        "expected_s": round(toa, 3),
        "transport_error": failure in ("transport", "timeout"),
        "rx_stderr": "".join(err[-8:]),
    }


def run_pluto2rak(rak: Rak, sf: int, bw: int, cr: int, plen: int,
                  payload: bytes, preamble: int) -> dict:
    """One Pluto TX -> RAK RX attempt."""
    want_pre = effective_preamble(sf, preamble)
    rak.configure(sf, bw, cr, payload.hex(), preamble=preamble)
    toa = packet_seconds(sf, bw, cr, plen, preamble)
    cmd = _probe_cmd("tx", sf, bw, cr, payload, FS, 0.0, want_pre)
    proc = pl.ssh(cmd, timeout=120)
    if "TXDONE status=0" not in proc.stdout:
        text = proc.stderr + proc.stdout
        transport = pl.is_transport_error(text)
        return {"ok": False, "failure": "transport" if transport else "tx_error",
                "decoded": None, "transport_error": transport,
                "error": text.strip()[-200:]}
    got = parse_rx(rak.rx(timeout=max(6.0, toa + 4.0)))
    ok = bool(got) and got[4] == payload.hex().upper()
    return {
        "ok": ok,
        "failure": None if ok else ("wrong_payload" if got else "rak_miss"),
        "decoded": got[4] if got else None,
        "rak_rssi": got[1] if got else None,
        "rak_snr": got[2] if got else None,
        "transport_error": False,
    }


def configs_from_arg(value: str) -> list[tuple[int, int, int]]:
    if value == "all":
        return [(sf, bw, cr) for sf in range(5, 13)
                for bw in (125_000, 250_000, 500_000)
                for cr in range(1, 5)]
    out = []
    for spec in value.split(","):
        sf, bw, cr = (int(x) for x in spec.split("/"))
        out.append((sf, bw, cr))
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=0.0,
                    help="stop after this many hours (0 = use --cycles)")
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--plens", default="32,255")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--preamble", type=int, default=8,
                    help="preamble symbols the sender is asked for")
    ap.add_argument("--stream-rate", type=int, default=FS,
                    help="receive stream rate in Hz (a multiple of every BW)")
    ap.add_argument("--direction", choices=("both", "rak2pluto", "pluto2rak"),
                    default="both")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--log", default="soak.jsonl")
    args = ap.parse_args(argv)

    probe = pl.probe_path()
    if probe is None:
        print("missing ARM lora_radio_probe (run scripts/build_arm.sh)",
              file=sys.stderr)
        return 2
    blocks_all = [b for b in ("rak2pluto", "pluto2rak")
                  if args.direction in ("both", b)]
    plens = [int(x) for x in args.plens.split(",") if x]
    configs = configs_from_arg(args.configs)
    for _sf, bw, _cr in configs:
        if args.stream_rate % bw or FS % args.stream_rate:
            print(f"stream rate {args.stream_rate} does not suit BW {bw}",
                  file=sys.stderr)
            return 2
    deadline = time.monotonic() + args.hours * 3600.0 if args.hours > 0 else None

    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    log = open(args.log, "a", buffering=1)
    with open(args.log + ".meta.json", "w") as f:
        json.dump(run_provenance(str(probe), args), f, indent=1)

    def emit(rec: dict) -> None:
        rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        log.write(json.dumps(rec, sort_keys=True) + "\n")

    def done() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    rak = None
    was_daemon = False
    deployed = False
    summary: dict[str, dict] = {}
    cycle = 0
    try:
        rak = Rak()
        print(f"rak {rak.port} firmware={rak.firmware}", flush=True)
        was_daemon = pl.deploy(probe)
        deployed = True
        while ((args.hours > 0 and not done())
               or (args.hours == 0 and cycle < args.cycles)):
            cycle += 1
            order = [(sf, bw, cr, plen) for (sf, bw, cr) in configs
                     for plen in plens]
            random.Random(args.seed + cycle).shuffle(order)
            print(f"== cycle {cycle}: {len(order)} cases/block ==", flush=True)
            temps = pl.pluto_temps()
            blocks = list(blocks_all)
            if cycle % 2 == 0:
                blocks.reverse()
            for block in blocks:
                for (sf, bw, cr, plen) in order:
                    if done():
                        break
                    payload = interop_payload(plen)
                    cname = f"sf{sf}/bw{bw}/cr{cr}/{plen}B"
                    for rep in range(args.reps):
                        t0 = time.monotonic()
                        try:
                            if block == "rak2pluto":
                                res = run_rak2pluto(rak, sf, bw, cr, plen,
                                                    payload, args.stream_rate,
                                                    args.preamble)
                            else:
                                res = run_pluto2rak(rak, sf, bw, cr, plen,
                                                    payload, args.preamble)
                            err = None
                        except Exception as exc:  # noqa: BLE001
                            err = f"{type(exc).__name__}: {exc}"
                            transport = pl.is_transport_error(err)
                            res = {"ok": False, "decoded": None,
                                   "failure": "transport" if transport
                                   else "harness",
                                   "transport_error": transport}
                        rec = {
                            "cycle": cycle, "block": block, "rep": rep,
                            "sf": sf, "bw": bw, "cr": cr, "plen": plen,
                            "payload": payload.hex().upper(),
                            "elapsed_s": round(time.monotonic() - t0, 3),
                            "temps": temps, "error": err, **res,
                        }
                        emit(rec)
                        agg = summary.setdefault(block, {}).setdefault(
                            cname, {"n": 0, "ok": 0, "transport": 0})
                        if rec.get("transport_error"):
                            agg["transport"] += 1
                        else:
                            agg["n"] += 1
                            agg["ok"] += bool(rec["ok"])
                        status = ("TRANSPORT" if rec.get("transport_error")
                                  else "PASS" if rec["ok"]
                                  else f"FAIL({rec.get('failure')})")
                        print(f"{status} {block} {cname} rep={rep}",
                              flush=True)
            totals = {b: (sum(c["ok"] for c in cases.values()),
                          sum(c["n"] for c in cases.values()),
                          sum(c["transport"] for c in cases.values()))
                      for b, cases in summary.items()}
            print(f"cycle {cycle} done: "
                  + ", ".join(f"{b} {ok}/{n}"
                              + (f" transport={tr}" if tr else "")
                              for b, (ok, n, tr) in totals.items()),
                  flush=True)
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    finally:
        try:
            if deployed:
                pl.restore_daemon(was_daemon)
        finally:
            if rak is not None:
                rak.close()
            log.close()

    print("\n== summary ==")
    all_ok = True
    for block, cases in summary.items():
        ok = sum(c["ok"] for c in cases.values())
        n = sum(c["n"] for c in cases.values())
        tr = sum(c["transport"] for c in cases.values())
        all_ok = all_ok and ok == n and n > 0
        suffix = f" transport={tr}" if tr else ""
        print(f"{block}: {ok}/{n} ({100.0 * ok / max(n, 1):.1f}%){suffix}")
        for cname, c in sorted(cases.items()):
            if c["ok"] != c["n"] or c["transport"]:
                line = f"  {cname:26} {c['ok']}/{c['n']}"
                if c["transport"]:
                    line += f" transport={c['transport']}"
                print(line)
    with open(args.log + ".summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
