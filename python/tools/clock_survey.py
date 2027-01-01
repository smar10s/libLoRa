"""Measure each RAK's carrier offset against the Pluto, without the decoder.

Each RAK transmits an unmodulated carrier (the ``CW=`` firmware command).
The Pluto captures it and an FFT locates the tone.  No LoRa demodulation is
involved, so the result does not depend on the receiver under test (D3).

The reported offset is relative: the RAK's error minus the Pluto's error.
The Pluto's share is common to every RAK, so differences between RAKs are
absolute.

Run ``--selftest`` first.  It checks the estimator on synthetic tones of
known frequency.  Each reading also logs the Pluto's die temperatures and
uptime, so drift can be compared against warm-up.

Usage:
    PYTHONPATH=python python python/tools/clock_survey.py --selftest
    PYTHONPATH=python python python/tools/clock_survey.py --rounds 3
    # Warm-up log from a cold boot: one RAK, one reading a minute.
    PYTHONPATH=python python python/tools/clock_survey.py \\
        --rak 0B53 --rounds 90 --gap 60 --log warmup.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time

import numpy as np

FREQ_HZ = 915_000_000
FS = 2_500_000
LO_OFFSET_HZ = 200_000
GAIN_DB = 12.0
CW_SECONDS = 3
CAPTURE_SECONDS = 2.0
CW_POWER_DBM = 0
# A set_freq write re-converges the AD9361 baseband DC tracker.  Skip that
# prefix before locating the tone.
SETTLE_SKIP_S = 0.15


def tone_hz(iq: np.ndarray, fs: float) -> tuple[float, float]:
    """Frequency of the strongest tone, and its peak-to-median power in dB.

    Uses only the loud part of the capture, so the tone's start and stop do
    not smear the spectrum.  A Hann window plus a parabolic fit on the log
    magnitude gives a fraction-of-a-bin estimate.
    """
    blk = 4096
    n = len(iq) // blk
    p = np.array([np.mean(np.abs(iq[k * blk:(k + 1) * blk]) ** 2) for k in range(n)])
    on = np.where(p > 0.5 * p.max())[0]
    lo, hi = (on[0] + 2) * blk, (on[-1] - 1) * blk
    seg = iq[lo:hi]
    if len(seg) < 1 << 16:
        raise RuntimeError(f"tone too short: {len(seg)} samples")
    seg = seg[: 1 << int(np.log2(len(seg)))]
    spec = np.abs(np.fft.fft(seg * np.hanning(len(seg)))) ** 2
    k = int(np.argmax(spec))
    a, b, c = (np.log(spec[(k + d) % len(spec)] + 1e-30) for d in (-1, 0, 1))
    frac = 0.5 * (a - c) / (a - 2 * b + c)
    f = (k + frac) * fs / len(seg)
    if f >= fs / 2:
        f -= fs
    snr_db = 10 * np.log10(spec[k] / np.median(spec))
    return float(f), float(snr_db)


def selftest() -> int:
    """Recover known tones under noise, gated at the start and end."""
    rng = np.random.default_rng(1)
    worst = 0.0
    for f_true in (-27_450.3, -16_012.7, 0.0, 3.1, 15_987.2, 27_450.9):
        n = int(FS * CAPTURE_SECONDS)
        t = np.arange(n) / FS
        x = np.exp(2j * np.pi * f_true * t)
        x[: n // 5] = 0
        x[-n // 6:] = 0
        x += 0.3 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        f, snr = tone_hz(x.astype(np.complex64), FS)
        err = f - f_true
        worst = max(worst, abs(err))
        print(f"  true {f_true:+10.1f} Hz  est {f:+10.2f} Hz  err {err:+.3f} Hz  "
              f"peak {snr:.0f} dB")
    ppm = worst / FREQ_HZ * 1e6
    ok = worst < 1.0
    print(f"worst error {worst:.3f} Hz ({ppm:.5f} ppm): {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _pluto_config() -> tuple[str, str, str]:
    host = os.environ.get("PLUTO_HOST", "192.168.2.1")
    user = os.environ.get("PLUTO_USER", "root")
    password = os.environ.get("PLUTO_PASS", "analog")
    target = host if "@" in host else f"{user}@{host}"
    addr = host.rsplit("@", 1)[-1]
    return target, password, addr


def pluto_temps() -> dict:
    """Pluto die temperatures in deg C, read over SSH.

    Logged beside each reading so clock drift can be tested against
    temperature.  Returns an empty dict when SSH is unavailable.
    """
    target, password, _addr = _pluto_config()

    # Device indices move across boots; select by the IIO device name.
    cmd = ('rf=""; raw=""; off=""; scale=""; '
           "for d in /sys/bus/iio/devices/iio:device*; do "
           "n=$(cat $d/name 2>/dev/null); "
           'if [ "$n" = "ad9361-phy" ]; then '
           "rf=$(cat $d/in_temp0_input 2>/dev/null); fi; "
           'if [ "$n" = "xadc" ]; then '
           "set -- $(cat $d/in_temp0_raw $d/in_temp0_offset "
           "$d/in_temp0_scale 2>/dev/null); "
           "raw=$1; off=$2; scale=$3; fi; done; "
           'echo "$rf $raw $off $scale $(cut -d. -f1 /proc/uptime)"')
    try:
        out = subprocess.run(
            ["sshpass", "-p", password, "ssh",
             "-o", "StrictHostKeyChecking=no",
             "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=3",
             target, cmd],
            capture_output=True, text=True, timeout=10).stdout.split()
        rf, raw, off, scale, up = (float(v) for v in out[:5])
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}
    return {"rfic_temp_c": rf / 1000, "zynq_temp_c": (raw + off) * scale / 1000,
            "pluto_uptime_s": int(up)}


def measure(client, rak, out_dir: str) -> dict:
    from liblora.hw.pluto import capture

    def fire():
        rak.s.write(f"CW={CW_SECONDS}\n".encode())
        rak.s.flush()

    path = os.path.join(out_dir, "cw")
    side = capture(path, sf=7, bw=125_000, cr=1, lo_offset_hz=LO_OFFSET_HZ,
                   freq_hz=FREQ_HZ, gain_db=GAIN_DB, duration=CAPTURE_SECONDS,
                   fs=FS, client=client, on_ready=fire,
                   source="clock_survey cw")
    raw = np.fromfile(path + ".iq", dtype=np.int16).astype(np.float32)
    iq = (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
    skip = int(SETTLE_SKIP_S * side["sample_rate_hz"])
    f, snr = tone_hz(iq[skip:], side["sample_rate_hz"])
    peak = float(np.abs(raw).max()) / 32768
    return {"offset_hz": f, "ppm": f / FREQ_HZ * 1e6, "peak_db": snr,
            "adc_peak": peak, "fs": side["sample_rate_hz"]}


def survey(rounds: int, gap_s: float, log_path: str, only: str | None) -> int:
    from shesha.client import DaemonClient
    from shesha.protocol import DaemonMode

    from liblora.hw.rak import Rak, rak_ports

    ports = [p for p in rak_ports() if only is None or p[0].endswith(only)]
    if not ports:
        raise RuntimeError("no matching RAK attached")
    print("RAKs:", ", ".join(f"{s} ({d})" for s, d in ports))
    raks = {}
    client = None
    log = None
    try:
        for serial_no, dev in ports:
            r = Rak(dev)
            raks[serial_no] = r
            if r.firmware != "INTEROP2":
                raise RuntimeError(
                    f"{serial_no} runs {r.firmware!r}, not INTEROP2")
            for cmd in (f"FREQ={FREQ_HZ}", f"PWR={CW_POWER_DBM}"):
                r.s.write((cmd + "\n").encode())
                r.s.flush()
                time.sleep(0.1)
        time.sleep(1.5)

        _target, _password, addr = _pluto_config()
        client = DaemonClient(addr, 5555, timeout=10.0)
        client.connect()
        rows = []
        log = open(log_path, "a")
        with tempfile.TemporaryDirectory() as tmp:
            for rnd in range(rounds):
                for serial_no, r in raks.items():
                    m = measure(client, r, tmp)
                    m.update(rak=serial_no, round=rnd,
                             time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             **pluto_temps())
                    rows.append(m)
                    log.write(json.dumps(m) + "\n")
                    log.flush()
                    temps = (f"  rfic {m['rfic_temp_c']:.1f}C zynq {m['zynq_temp_c']:.1f}C"
                             f"  up {m['pluto_uptime_s']}s"
                             if "rfic_temp_c" in m else "")
                    print(f"  round {rnd} {serial_no}  {m['offset_hz']:+10.1f} Hz  "
                          f"{m['ppm']:+8.3f} ppm  peak {m['peak_db']:.0f} dB  "
                          f"adc {m['adc_peak']:.2f}{temps}", flush=True)
                    time.sleep(CW_SECONDS + 0.5)
                if rnd + 1 < rounds:
                    time.sleep(gap_s)
    finally:
        try:
            if log is not None:
                log.close()
        finally:
            try:
                if client is not None:
                    client.set_mode(DaemonMode(0))
            finally:
                if client is not None:
                    client.disconnect()
                for r in raks.values():
                    r.close()

    print("\nper RAK (offset vs this Pluto):")
    means = {}
    for serial_no in raks:
        v = np.array([r["ppm"] for r in rows if r["rak"] == serial_no])
        means[serial_no] = v.mean()
        print(f"  {serial_no}  mean {v.mean():+8.3f} ppm  "
              f"range {v.max() - v.min():.3f} ppm  n={len(v)}")
    vals = np.array(list(means.values()))
    print(f"RAK-to-RAK spread (max - min): {vals.max() - vals.min():.3f} ppm")
    print(f"log appended to {log_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--gap", type=float, default=60.0,
                    help="seconds between rounds (exposes drift)")
    ap.add_argument("--log", default="clock_survey.jsonl")
    ap.add_argument("--rak", help="only the RAK whose USB serial ends with this")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    return survey(a.rounds, a.gap, a.log, a.rak)


if __name__ == "__main__":
    raise SystemExit(main())
