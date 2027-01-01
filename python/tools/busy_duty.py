"""Shipped-path receive duty, backlog, and packet drain under a load sweep.

Runs ``lora_radio_probe rx --keep-going`` on the Pluto through its public
radio API and samples ``/proc/<pid>/stat`` ticks over wall-clock windows.  Each
payload length starts with a live-noise baseline, then repeats the same
measurement at channel loads 18.4% (ALOHA peak U*), 50%, and 100% (back-to-back
RAK packets).  Gaps are inserted after each RAK transmission to set the load.

The probe prints a periodic STATUS line with the ring backlog, overrun count,
and decoded count.  After each load stops transmitting, the probe keeps
running until the backlog drains, so the decoded count covers every packet
that reached the ring, not just those decoded while the traffic was running.

Usage:
    PYTHONPATH=python python python/tools/busy_duty.py --windows 5 \\
        --log /tmp/busy-duty.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))

from liblora.hw import probe as pl  # noqa: E402
from liblora.hw.rak import (  # noqa: E402
    Rak,
    default_payload,
    find_rak_port,
    packet_seconds,
)

FREQ_HZ = 915_000_000
FS_HZ = 2_500_000
# The pump consumes whole chunks and leaves the remainder unread.
DRAIN_BACKLOG_SAMPLES = 8192


class _Probe:
    """One long-running probe process with parsed status and event lines."""

    def __init__(self, sf: int, bw: int, cr: int, duration_s: float,
                 status_interval_s: float, detector_only: bool = False,
                 inline_decode: bool = False, decode_cpu: int | None = None,
                 sync: int = 0x12):
        self.records: list[dict] = []
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.detector_only = detector_only
        cmd = (f"{pl.PROBE_REMOTE} rx --sf {sf} --bw {bw // 1000} --cr {cr}"
               f" --freq {FREQ_HZ} --stream-rate {FS_HZ}"
               f" --duration {duration_s:.1f} --keep-going"
               f" --status-interval {status_interval_s:.2f}"
               f" --sync 0x{sync:02X}")
        if detector_only:
            cmd += " --detector-only"
        if inline_decode:
            cmd += " --inline-decode"
        if decode_cpu is not None:
            cmd += f" --decode-cpu {decode_cpu}"
        self.proc = subprocess.Popen(
            pl.ssh_args(cmd),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.reader = threading.Thread(target=self._drain, daemon=True)
        self.reader.start()
        self.err_reader = threading.Thread(target=self._drain_err, daemon=True)
        self.err_reader.start()

    def _record(self, kind: str, text: str, **fields) -> None:
        rec = {"kind": kind, "t": time.monotonic(), "line": text}
        rec.update(fields)
        with self.lock:
            self.records.append(rec)

    def _drain(self) -> None:
        for line in self.proc.stdout:
            text = line.strip()
            if text == "READY":
                self.ready.set()
                self._record("ready", text)
            elif text.startswith("DECODED"):
                self._record("decoded", text)
            elif text.startswith("STATUS"):
                fields = {}
                for tok in text.split()[1:]:
                    m = re.match(r"([a-z_]+)=(.+)", tok)
                    if m:
                        key, val = m.groups()
                        try:
                            fields[key] = int(val)
                        except ValueError:
                            try:
                                fields[key] = float(val)
                            except ValueError:
                                fields[key] = val
                self._record("status", text, **fields)
            else:
                self._record("other", text)

    def _drain_err(self) -> None:
        for _ in self.proc.stderr:
            pass

    def snapshot(self) -> list[dict]:
        with self.lock:
            return list(self.records)

    def status_at(self, t: float) -> dict | None:
        best = None
        for r in self.snapshot():
            if r["kind"] == "status" and r["t"] <= t:
                best = r
        return best

    def latest_status(self) -> dict | None:
        best = None
        for r in self.snapshot():
            if r["kind"] == "status":
                best = r
        return best

    def kill(self) -> None:
        pl.ssh("killall lora_radio_probe 2>/dev/null; true")
        try:
            self.proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join(timeout=2.0)
        self.err_reader.join(timeout=2.0)
        for stream in (self.proc.stdout, self.proc.stderr):
            try:
                stream.close()
            except Exception:
                pass


def _sample_windows(n: int, window_s: float, hz: int
                    ) -> list[dict]:
    """Read busy fraction and local timestamps for n consecutive windows."""
    remote = (
        "pid=$(pidof lora_radio_probe | awk '{print $1}'); "
        "emit() { "
        "printf '%s %s\\n' \"$(cut -d' ' -f1 /proc/uptime)\" "
        "\"$(awk '{print $14+$15}' /proc/$pid/stat)\"; }; "
        "emit; i=0; "
        f"while [ $i -lt {n} ] && kill -0 $pid 2>/dev/null; do "
        f"sleep {window_s}; i=$((i+1)); emit; done"
    )
    proc = subprocess.Popen(
        pl.ssh_args(remote),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    timed_out = threading.Event()

    def kill() -> None:
        timed_out.set()
        try:
            proc.kill()
        except Exception:
            pass

    watchdog = threading.Timer(n * window_s + 25.0, kill)
    watchdog.start()
    samples = []
    err_text = ""
    try:
        for line in proc.stdout:
            parts = line.split()
            if len(parts) == 2:
                samples.append((float(parts[0]), float(parts[1]),
                                time.monotonic()))
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        timed_out.set()
        proc.kill()
        proc.wait()
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        try:
            err_text = proc.stderr.read().strip()
        except Exception:
            pass
        for stream in (proc.stdout, proc.stderr):
            try:
                stream.close()
            except Exception:
                pass
    if timed_out.is_set():
        raise RuntimeError("sampler timed out")
    if len(samples) < n + 1:
        raise RuntimeError(
            f"sampler returned {len(samples)} of {n + 1} samples: {err_text}")
    out = []
    for i in range(1, n + 1):
        dt = samples[i][0] - samples[i - 1][0]
        ticks = samples[i][1] - samples[i - 1][1]
        out.append({
            "busy": ticks / hz / dt,
            "elapsed_s": dt,
            "t_start": samples[i - 1][2],
            "t_end": samples[i][2],
        })
    return out


class _BackToBack:
    """Drive the RAK at a target channel load by gating the inter-packet gap."""

    def __init__(self, rak: Rak, max_wait_s: float, gap_s: float):
        self.rak = rak
        self.max_wait_s = max_wait_s
        self.gap_s = gap_s
        self.stop = threading.Event()
        self.first = threading.Event()
        self.tx_done = 0
        self._lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        s = self.rak.s
        while not self.stop.is_set():
            s.write(b"TX\n")
            s.flush()
            buf = b""
            t0 = time.time()
            ok = False
            while time.time() - t0 < self.max_wait_s:
                chunk = s.read(s.in_waiting or 1)
                if chunk:
                    buf += chunk
                    if b"TXDONE" in buf:
                        ok = True
                        break
                    if b"TXTIMEOUT" in buf or b"ERR" in buf:
                        break
                else:
                    time.sleep(0.002)
            if ok:
                with self._lock:
                    self.tx_done += 1
                self.first.set()
            if self.gap_s > 0.0:
                self.stop.wait(self.gap_s)
        s.reset_input_buffer()

    def wait_first(self, timeout: float) -> bool:
        return self.first.wait(timeout)

    def stop_and_join(self) -> int:
        self.stop.set()
        self.thread.join(timeout=self.max_wait_s + 2.0)
        with self._lock:
            return self.tx_done


def _summary(rows: list[dict]) -> dict:
    if not rows:
        raise RuntimeError("no windows sampled")
    vals = [r["busy"] for r in rows]
    return {
        "windows": rows,
        "mean": round(sum(vals) / len(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "headroom": round(1.0 - max(vals), 4),
    }


def _drain_after_tx(probe: _Probe, t_stop: float, timeout_s: float,
                    quiet_s: float) -> tuple[float, bool, int]:
    """Wait for the backlog to drain below the pump's residual chunk."""
    t0 = time.monotonic()
    zero_since = None
    zero_decoded = None
    last_backlog = -1
    while time.monotonic() - t0 < timeout_s:
        st = probe.latest_status()
        if st is not None and st["t"] >= t_stop:
            backlog = int(st.get("backlog", -1))
            decoded = int(st.get("decoded", -1))
            last_backlog = backlog
            if 0 <= backlog <= DRAIN_BACKLOG_SAMPLES:
                if zero_since is None or zero_decoded != decoded:
                    zero_since = st["t"]
                    zero_decoded = decoded
                elif st["t"] - zero_since >= quiet_s:
                    return time.monotonic() - t_stop, False, backlog
            else:
                zero_since = None
        time.sleep(0.1)
    return time.monotonic() - t_stop, True, last_backlog


def _run_load(probe: _Probe, rak: Rak, sf: int, bw: int, cr: int,
              plen: int, toa: float, load: float, windows: int,
              window_s: float, hz: int, quiet_s: float,
              drain_timeout_s: float) -> dict:
    gap = toa * (1.0 / load - 1.0) if load < 1.0 else 0.0
    period = toa + gap
    win_s = max(window_s, period) if load < 0.5 else window_s
    win_s = round(win_s, 1)

    before = probe.latest_status()
    base_decoded = int(before.get("decoded", 0)) if before else 0
    base_detections = int(before.get("detections", 0)) if before else 0
    base_dropped = int(before.get("dropped", 0)) if before else 0
    base_overruns = int(before.get("overruns", 0)) if before else 0

    tx = _BackToBack(rak, max_wait_s=toa + 3.0, gap_s=gap)
    tx.start()
    if not tx.wait_first(timeout=toa + 5.0):
        tx.stop_and_join()
        raise RuntimeError(f"RAK never reported TXDONE at load {load}")
    rows = _sample_windows(windows, win_s, hz)
    tx_done = tx.stop_and_join()
    t_stop = time.monotonic()
    drain_s, drain_timeout, drain_backlog = _drain_after_tx(
        probe, t_stop, drain_timeout_s, quiet_s)

    for row in rows:
        st_end = probe.status_at(row["t_end"])
        st_start = probe.status_at(row["t_start"])
        row["backlog_start"] = (int(st_start.get("backlog", 0))
                                if st_start else 0)
        row["backlog_end"] = (int(st_end.get("backlog", 0))
                              if st_end else 0)
        row["overruns_end"] = (int(st_end.get("overruns", 0))
                               if st_end else 0)
        row["decoded_end"] = (int(st_end.get("decoded", 0))
                              if st_end else 0)

    snaps = probe.snapshot()
    load_statuses = [r for r in snaps
                     if r["kind"] == "status"
                     and r["t"] >= rows[0]["t_start"]
                     and r["t"] <= t_stop + drain_s]
    after = probe.latest_status()
    final_decoded = int(after.get("decoded", 0)) if after else 0
    final_detections = int(after.get("detections", 0)) if after else 0
    final_dropped = int(after.get("dropped", 0)) if after else 0
    final_overruns = int(after.get("overruns", 0)) if after else 0
    summary = _summary(rows)
    summary.update({
        "load": load,
        "load_pct": round(load * 100.0, 1),
        "gap_s": round(gap, 4),
        "window_s": win_s,
        "backlog_peak": max((int(r.get("backlog", 0))
                             for r in load_statuses), default=0),
        "drain_s": round(drain_s, 3),
        "drain_timeout": drain_timeout,
        "drain_backlog": drain_backlog,
        "tx_done": tx_done,
        "decoded": final_decoded - base_decoded,
        "missing": tx_done - (final_decoded - base_decoded),
        "detections": final_detections - base_detections,
        "det_missing": tx_done - (final_detections - base_detections),
        "dropped": final_dropped - base_dropped,
        "overruns": final_overruns - base_overruns,
    })
    return summary


def _run_arm(probe: _Probe, rak: Rak, sf: int, bw: int, cr: int, plen: int,
             loads: list[float], windows: int, window_s: float, hz: int,
             quiet_s: float, drain_timeout_s: float,
             rak_sync: int = 0x12) -> dict:
    payload = bytes.fromhex(default_payload(plen))
    rak.configure(sf, bw, cr, payload.hex(), sync_word=rak_sync)
    toa = packet_seconds(sf, bw, cr, plen)

    before_idle = probe.latest_status()
    base_overruns = int(before_idle.get("overruns", 0)) if before_idle else 0
    base_detections = (int(before_idle.get("detections", 0))
                       if before_idle else 0)
    idle_rows = _sample_windows(windows, window_s, hz)
    for row in idle_rows:
        st = probe.status_at(row["t_end"])
        row["backlog_end"] = int(st.get("backlog", 0)) if st else 0
    idle = _summary(idle_rows)
    st = probe.latest_status()
    idle["overruns"] = (int(st.get("overruns", 0)) if st else 0) - base_overruns
    idle["detections"] = ((int(st.get("detections", 0)) if st else 0)
                          - base_detections)

    out = {"plen": plen, "toa_s": round(toa, 4), "idle": idle, "loads": []}
    for load in loads:
        out["loads"].append(
            _run_load(probe, rak, sf, bw, cr, plen, toa, load, windows,
                      window_s, hz, quiet_s, drain_timeout_s))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=12)
    ap.add_argument("--bw", type=int, default=500_000, help="Hz")
    ap.add_argument("--cr", type=int, default=1)
    ap.add_argument("--plens", default="32,255")
    ap.add_argument("--loads", default="18.4,50,100",
                    help="channel loads in percent; 100 is back-to-back")
    ap.add_argument("--windows", type=int, default=3,
                    help="sample windows per phase")
    ap.add_argument("--window-s", type=float, default=5.0)
    ap.add_argument("--status-interval", type=float, default=0.5)
    ap.add_argument("--drain-timeout", type=float, default=180.0)
    ap.add_argument("--rak", help="RAK USB serial suffix")
    ap.add_argument("--rak-sync", type=lambda v: int(v, 0), default=0x12,
                    help="RAK sync byte (probe listens for 0x12)")
    ap.add_argument("--detector-only", action="store_true",
                    help="skip window extraction and decode; measure the "
                         "detector alone")
    ap.add_argument("--inline-decode", action="store_true",
                    help="decode on the caller's thread (no worker)")
    ap.add_argument("--decode-cpu", type=int, default=None,
                    help="pin the decode worker to this CPU (0 is valid; "
                         "omit to leave it unpinned)")
    ap.add_argument("--hz", type=int, default=100,
                    help="proc stat ticks per second (Linux USER_HZ)")
    ap.add_argument("--log", help="write JSON results here")
    a = ap.parse_args()
    if a.windows < 1:
        print("--windows must be at least 1", file=sys.stderr)
        return 2

    probe_bin = pl.probe_path()
    if probe_bin is None:
        print("missing ARM lora_radio_probe (run scripts/build_arm.sh)",
              file=sys.stderr)
        return 2
    loads = [float(x) / 100.0 for x in a.loads.split(",") if x.strip()]
    if any(l <= 0.0 or l > 1.0 for l in loads):
        print("--loads must be percentages in (0, 100]", file=sys.stderr)
        return 2

    was_daemon = pl.deploy(probe_bin)
    rak = None
    probe = None
    failure = None
    results = {
        "sf": a.sf, "bw": a.bw, "cr": a.cr, "rak_sync": a.rak_sync,
        "detector_only": a.detector_only,
        "inline_decode": a.inline_decode, "decode_cpu": a.decode_cpu,
        "ticks_hz": a.hz, "windows": a.windows, "window_s": a.window_s,
        "loads_pct": [round(l * 100.0, 1) for l in loads],
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": [],
    }
    try:
        rak = Rak(find_rak_port(a.rak))
        if rak.firmware != "INTEROP2":
            raise RuntimeError(f"RAK runs {rak.firmware!r}, need INTEROP2")
        probe = _Probe(a.sf, a.bw, a.cr, 1800.0, a.status_interval,
                       detector_only=a.detector_only,
                       inline_decode=a.inline_decode,
                       decode_cpu=a.decode_cpu, sync=a.rak_sync)
        if not probe.ready.wait(timeout=45.0):
            raise RuntimeError("probe never printed READY")
        # The worker can still hold a detection or decode after the ring
        # backlog drains; give one decode and the detection tail time to land.
        quiet_s = max(5.0, 2.0 * a.status_interval)
        for plen in [int(x) for x in a.plens.split(",") if x.strip()]:
            print(f"sf{a.sf}/bw{a.bw}/cr{a.cr} len {plen}:", flush=True)
            rec = _run_arm(probe, rak, a.sf, a.bw, a.cr, plen, loads,
                           a.windows, a.window_s, a.hz, quiet_s,
                           a.drain_timeout, a.rak_sync)
            results["arms"].append(rec)
            idle = rec["idle"]
            print(f"  idle busy {idle['mean'] * 100:.1f}%  "
                  f"headroom {idle['headroom'] * 100:.1f}%  "
                  f"detections {idle['detections']}  "
                  f"overruns {idle['overruns']}", flush=True)
            for L in rec["loads"]:
                tail = (f"decoded {L['decoded']} missing {L['missing']}"
                        if not a.detector_only else
                        f"detections {L['detections']} "
                        f"det_missing {L['det_missing']}")
                print(f"  {L['load_pct']:5.1f}% busy {L['mean'] * 100:.1f}%  "
                      f"backlog {L['backlog_peak']}  "
                      f"drain {L['drain_s']:.2f}s/{L['drain_backlog']}"
                      f"{' TIMEOUT' if L['drain_timeout'] else ''}  "
                      f"tx {L['tx_done']} {tail}  "
                      f"dropped {L['dropped']}  "
                      f"overruns {L['overruns']}", flush=True)
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
        failure = exc
        print(f"busy_duty failed: {exc}", file=sys.stderr)
        results["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if probe is not None:
            probe.kill()
        if rak is not None:
            rak.close()
        pl.restore_daemon(was_daemon)
    if a.log:
        with open(a.log, "w") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
        print(f"wrote {a.log}")
    return 1 if failure is not None else 0


if __name__ == "__main__":
    sys.exit(main())
