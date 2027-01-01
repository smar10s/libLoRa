"""Capture same-cell collisions between two RAKs, with a third RAK listening.

Two RAKs send one packet each on one SF, bandwidth and frequency. The
second is keyed a chosen delay after the first. A third RAK receives on
the same config, and the Pluto records the air. The listener's lines are
the SX1262's own result; the capture is scored later, offline, by
``collision_score.py``.

The delay is what the host asks for, not where the packets land. Serial
jitter moves each start by about a millisecond. The scorer measures the
real placement and level gap from the capture.

Each block of trials starts with one solo packet from each sender. Those
measure each sender's level at the listener and at the Pluto, close in
time to the collisions they calibrate.

A sender that reboots mid-run prints a fresh ``READY`` banner. The run
counts every banner and stops on the first, since a brownout on the
shared hub would void the collision it lands in.

The config flags cover a preamble other than 8 (``--preamble``), a sync byte
other than 0x12 (``--sync``), and BW500.  ``--os N`` records the Pluto capture
and then decimates the saved IQ to N samples per chip (``--os 1`` is one
sample per chip), updating each trial's sidecar.

Usage:
    PYTHONPATH=python python python/tools/collision_capture.py \\
        --strong 8653 --weak 8A4B --listener 0B53 \\
        --pwr-strong 0 --pwr-weak -6 --trials 20 --out captures/collisions/run1
    PYTHONPATH=python python python/tools/collision_capture.py \\
        --strong 8653 --weak 8A4B --listener 0B53 \\
        --pwr-strong 0 --pwr-weak -6 --sf 12 --bw 125000 --preamble 16 \\
        --sync 0x2B --os 1 --trials 20 --out captures/collisions/run2
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import random
import re
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from collision_score import decimate_to_os, load_iq, save_iq
from liblora.hw.interop import interop_payload
from liblora.hw.rak import (BW_IDX, effective_preamble, lo_offset,
                         packet_seconds, rak_ports)

FREQ_HZ = 915_000_000
FS = 2_500_000
# Key the senders after the radio's retune transient has settled.
SETTLE_S = 0.15
# Payload seeds: one per sender role, so the scorer can tell them apart.
SEED = {"strong": 0x5157, "weak": 0x3EA1}


def _byte(text: str) -> int:
    try:
        value = int(text, 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a byte: {text!r}") from exc
    if not 0 <= value <= 0xFF:
        raise argparse.ArgumentTypeError(f"byte out of range: {text!r}")
    return value


def config_commands(sf: int, bw: int, cr: int, pwr: int, payload: bytes,
                    freq_hz: int, *, preamble: int = 8,
                    sync_word: int = 0x12) -> list[str]:
    """Serial commands that set one board to a collision config."""
    return [f"SF={sf}", f"BW={BW_IDX[bw]}", f"CR={cr}", "CRC=1",
            f"PRE={preamble}", f"SYNC=0x{sync_word:02X}", f"FREQ={freq_hz}",
            f"PWR={pwr}", f"PAYLOAD={payload.hex().upper()}"]


def build_meta(*, sf: int, bw_khz: int, cr: int, plen: int, freq_hz: int,
               fs: int, gain_db: float, packet_s: float, preamble: int,
               sync_word: int, senders: dict, listener: str,
               argv: list[str]) -> dict:
    """The run sidecar consumed by the synthesis and scoring tools."""
    return {
        "sf": sf, "bw_khz": bw_khz, "cr": cr, "payload_len": plen,
        "preamble": preamble, "sync_word": sync_word, "freq_hz": freq_hz,
        "fs": fs, "gain_db": gain_db, "packet_s": packet_s,
        "senders": senders, "listener": listener, "argv": list(argv),
    }


def decimate_capture_file(path: str, fs: float, bw: float,
                          target_os: int) -> dict:
    """Rewrite a saved capture at ``target_os`` and update its sidecar."""
    iq = load_iq(path)
    out, fs_new = decimate_to_os(iq, fs, bw, target_os)
    save_iq(path, out)
    side_path = os.path.splitext(path)[0] + ".json"
    if os.path.exists(side_path):
        with open(side_path) as f:
            side = json.load(f)
        side["decimated_from_sample_rate_hz"] = int(round(fs))
        side["sample_rate_hz"] = int(round(fs_new))
        side["n_samples"] = len(out)
        side["duration_ms"] = (round(len(out) / fs_new * 1000)
                               if fs_new else 0)
        with open(side_path, "w") as f:
            json.dump(side, f, indent=2)
            f.write("\n")
    return {"sample_rate_hz": int(round(fs_new)), "n_samples": len(out)}


class Board:
    """One RAK on serial, with a reader thread that keeps every line."""

    def __init__(self, port: str, serial_number: str, role: str):
        import serial

        self.port = port
        self.serial = serial_number
        self.role = role
        self.s = serial.Serial(port, 115200, timeout=0.1)
        time.sleep(0.3)
        self.s.reset_input_buffer()
        self.lines: queue.Queue[tuple[float, str]] = queue.Queue()
        self.banners = 0
        self._stop = False
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        buf = b""
        while not self._stop:
            chunk = self.s.read(self.s.in_waiting or 1)
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode(errors="replace").strip()
                if text.startswith("READY "):
                    self.banners += 1
                self.lines.put((time.time(), text))

    def send(self, text: str) -> None:
        self.s.write(text.encode() + b"\n")
        self.s.flush()

    def drain(self) -> list[tuple[float, str]]:
        out = []
        while True:
            try:
                out.append(self.lines.get_nowait())
            except queue.Empty:
                return out

    def configure(self, sf: int, bw: int, cr: int, pwr: int,
                  payload: bytes, freq_hz: int, *, preamble: int = 8,
                  sync_word: int = 0x12) -> None:
        for c in config_commands(sf, bw, cr, pwr, payload, freq_hz,
                                 preamble=preamble, sync_word=sync_word):
            self.send(c)
            time.sleep(0.05)

    def ident(self) -> str | None:
        self.drain()
        self.send("IDENT")
        t0 = time.time()
        while time.time() - t0 < 2.0:
            try:
                _, line = self.lines.get(timeout=0.1)
            except queue.Empty:
                continue
            m = re.match(r"IDENT (\S+)", line)
            if m:
                return m.group(1)
        return None

    def close(self) -> None:
        self._stop = True
        self.thread.join(timeout=1.0)
        self.s.close()


def _start(threads: list[threading.Thread], fn) -> None:
    """Start the keying thread on the capture's first frame."""
    t = threading.Thread(target=fn, daemon=True)
    threads.append(t)
    t.start()


def pick(ports: list[tuple[str, str]], suffix: str) -> tuple[str, str]:
    hits = [(sn, dev) for sn, dev in ports if sn.upper().endswith(suffix.upper())]
    if len(hits) != 1:
        raise SystemExit(f"RAK '{suffix}': {len(hits)} matches in {ports}")
    return hits[0]


def parse_listener(lines: list[tuple[float, str]]) -> list[dict]:
    """The listener's RX and RXERR lines, one dict each."""
    out = []
    for t, line in lines:
        m = re.match(r"RX (\d+) (-?\d+) (-?\d+) (\d+) ([0-9A-Fa-f]*)$", line)
        if m:
            out.append({"kind": "rx", "len": int(m.group(1)),
                        "rssi": int(m.group(2)), "snr": int(m.group(3)),
                        "t_us": int(m.group(4)), "hex": m.group(5).upper()})
            continue
        m = re.match(r"RXERR CRC (\d+) (-?\d+) (-?\d+) (\d+) ([0-9A-Fa-f]*)$",
                     line)
        if m:
            out.append({"kind": "crc", "len": int(m.group(1)),
                        "rssi": int(m.group(2)), "snr": int(m.group(3)),
                        "t_us": int(m.group(4)), "hex": m.group(5).upper()})
            continue
        if line.startswith("RXERR HDR"):
            out.append({"kind": "hdr"})
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strong", required=True, help="sender serial suffix")
    ap.add_argument("--weak", required=True, help="sender serial suffix")
    ap.add_argument("--listener", required=True, help="listener serial suffix")
    ap.add_argument("--sf", type=int, default=7)
    ap.add_argument("--bw", type=int, default=125_000, help="Hz")
    ap.add_argument("--cr", type=int, default=1)
    ap.add_argument("--len", type=int, default=8, dest="plen")
    ap.add_argument("--preamble", type=int, default=8,
                    help="preamble symbols (SX126x raises <12 at SF5/6)")
    ap.add_argument("--sync", "--sync-word", dest="sync_word", type=_byte,
                    default=0x12, help="sync byte (default 0x12)")
    ap.add_argument("--os", type=int, default=None,
                    help="saved samples per chip; decimates the Pluto capture "
                         "(one sample per chip is --os 1)")
    ap.add_argument("--pwr-strong", type=int, required=True)
    ap.add_argument("--pwr-weak", type=int, required=True)
    ap.add_argument("--weak-freq-offset", type=int, default=0,
                    help="Hz added to the weak sender's carrier")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--block", type=int, default=10,
                    help="collision trials between solo calibrations")
    ap.add_argument("--span", type=float, default=1.2,
                    help="delay range, in packet lengths either side")
    ap.add_argument("--place-min", type=float, default=None,
                    help="placement range start in symbols, weak minus "
                         "strong (overrides --span)")
    ap.add_argument("--place-max", type=float, default=None)
    ap.add_argument("--gain", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from liblora.hw.pluto import capture
    from shesha.client import DaemonClient

    ports = rak_ports()
    roles = {"strong": args.strong, "weak": args.weak,
             "listener": args.listener}
    boards: dict[str, Board] = {}
    client = None
    log = None
    try:
        for role, suffix in roles.items():
            sn, dev = pick(ports, suffix)
            boards[role] = Board(dev, sn, role)
        for b in boards.values():
            fw = b.ident()
            if fw != "INTEROP2":
                raise SystemExit(f"{b.serial}: firmware {fw}, need INTEROP2")

        payload = {r: interop_payload(args.plen, SEED[r])
                   for r in ("strong", "weak")}
        preamble = effective_preamble(args.sf, args.preamble)
        t_pkt = packet_seconds(args.sf, args.bw, args.cr, args.plen, preamble)
        bw_hz = args.bw
        raw_os = FS // bw_hz
        if FS % bw_hz != 0:
            ap.error(f"--bw {args.bw} does not divide the capture rate {FS}")
        if args.os is not None:
            if args.os < 1 or args.os > raw_os or raw_os % args.os:
                ap.error(f"--os {args.os} must divide the capture os {raw_os}")
            fs_out = bw_hz * args.os
        else:
            fs_out = FS
        boards["strong"].configure(args.sf, args.bw, args.cr, args.pwr_strong,
                                   payload["strong"], FREQ_HZ,
                                   preamble=args.preamble,
                                   sync_word=args.sync_word)
        boards["weak"].configure(args.sf, args.bw, args.cr, args.pwr_weak,
                                 payload["weak"],
                                 FREQ_HZ + args.weak_freq_offset,
                                 preamble=args.preamble,
                                 sync_word=args.sync_word)
        boards["listener"].configure(args.sf, args.bw, args.cr, -9,
                                     payload["strong"], FREQ_HZ,
                                     preamble=args.preamble,
                                     sync_word=args.sync_word)
        time.sleep(1.5)  # SX1262 settle after a bandwidth change
        for b in boards.values():
            b.drain()

        os.makedirs(args.out, exist_ok=True)
        meta = build_meta(
            sf=args.sf, bw_khz=int(round(args.bw / 1000)), cr=args.cr,
            plen=args.plen, freq_hz=FREQ_HZ, fs=fs_out, gain_db=args.gain,
            packet_s=t_pkt, preamble=preamble, sync_word=args.sync_word,
            senders={r: {"serial": boards[r].serial,
                         "pwr_dbm": getattr(args, f"pwr_{r}"),
                         "freq_hz": FREQ_HZ
                         + (args.weak_freq_offset if r == "weak" else 0),
                         "payload_hex": payload[r].hex().upper()}
                     for r in ("strong", "weak")},
            listener=boards["listener"].serial, argv=argv)
        with open(os.path.join(args.out, "run.json"), "w") as f:
            json.dump(meta, f, indent=2)
            f.write("\n")

        sym_s = (1 << args.sf) / args.bw
        lo = (-args.span * t_pkt if args.place_min is None
              else args.place_min * sym_s)
        hi = (args.span * t_pkt if args.place_max is None
              else args.place_max * sym_s)
        rng = random.Random(args.seed)
        plan: list[tuple[str, float]] = []
        while len([p for p in plan if p[0] == "pair"]) < args.trials:
            plan += [("solo-strong", 0.0), ("solo-weak", 0.0)]
            for _ in range(min(args.block,
                               args.trials
                               - len([p for p in plan if p[0] == "pair"]))):
                plan.append(("pair", rng.uniform(lo, hi)))
        plan += [("solo-strong", 0.0), ("solo-weak", 0.0)]

        client = DaemonClient()
        client.connect()
        log = open(os.path.join(args.out, "trials.jsonl"), "a")
        duration = SETTLE_S + 2 * t_pkt + max(abs(lo), abs(hi)) + 0.1
        for i, (kind, delay) in enumerate(plan):
            keyed: dict[str, float] = {}

            def key(kind=kind, delay=delay, keyed=keyed):
                time.sleep(SETTLE_S)
                if kind == "solo-strong":
                    order = [("strong", 0.0)]
                elif kind == "solo-weak":
                    order = [("weak", 0.0)]
                elif delay >= 0:
                    order = [("strong", 0.0), ("weak", delay)]
                else:
                    order = [("weak", 0.0), ("strong", -delay)]
                t0 = time.perf_counter()
                for role, at in order:
                    while time.perf_counter() - t0 < at:
                        pass
                    boards[role].send("TX")
                    keyed[role] = time.perf_counter() - t0

            th: list[threading.Thread] = []
            name = f"t{i:04d}_{kind}"
            capture(os.path.join(args.out, name), sf=args.sf, bw=args.bw,
                    cr=args.cr, lo_offset_hz=lo_offset(args.bw),
                    bw_hz=max(2 * bw_hz, 200_000), freq_hz=FREQ_HZ,
                    gain_db=args.gain, duration=duration, fs=FS,
                    client=client,
                    on_ready=lambda th=th, key=key: _start(th, key),
                    source="shesha iq-rx (collision_capture)")
            if args.os is not None and args.os != raw_os:
                decimate_capture_file(os.path.join(args.out, name + ".iq"),
                                      FS, float(bw_hz), args.os)
            if th:
                th[0].join(timeout=5)
            time.sleep(0.3)  # the listener prints after RX-done
            lines = {r: b.drain() for r, b in boards.items()}
            rec = {
                "trial": i, "name": name, "kind": kind,
                "delay_s": delay, "keyed_s": keyed,
                "txdone": {r: sum(1 for _, l in lines[r] if l == "TXDONE")
                           for r in ("strong", "weak")},
                "listener": parse_listener(lines["listener"]),
                "banners": {r: b.banners for r, b in boards.items()},
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            got = ",".join(f"{x['kind']}:{x.get('hex', '')[:8]}"
                           for x in rec["listener"]) or "-"
            print(f"{name:20s} delay {delay * 1e3:+7.1f} ms  txdone "
                  f"{rec['txdone']}  listener {got}", flush=True)
            if any(b.banners for b in boards.values()):
                print("a RAK printed READY mid-run (reboot); stopping",
                      flush=True)
                return 2
            time.sleep(0.2)
        return 0
    finally:
        try:
            if log is not None:
                log.close()
        finally:
            try:
                if client is not None:
                    client.disconnect()
            finally:
                for b in boards.values():
                    b.close()

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
