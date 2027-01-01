#!/usr/bin/env python3
"""Best-window-count histogram and slot bins from a hardware noise capture.

Mirrors the streaming detector's decimation and slot dechirp on a real
receiver noise capture, then records the distribution of the best agreeing
count in every sliding eight-slot window under the detector's vote.  Also reports
the measured valid-slot fraction and the slot-bin distribution, which the
uniform-bin model only assumes.

The energy floor is reproduced exactly: the first 80 slots seed the 25th
percentile floor, and after that the floor is half the lowest peak in the last
80 slots.  A capture's first 0.5 s holds the AD9361 retune transient and is
skipped by default.

Usage:
    PYTHONPATH=python python python/tools/hardware_noise_hist.py \
        --iq /tmp/noise_bw500.iq --sf 5,6,7 --bw 500 \
        --json /tmp/hw-noise-500.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))

from liblora.common import upchirp  # noqa: E402
from tools.stream_frontend import decimate, streaming_decimation  # noqa: E402

CAL_SLOTS = 80
FLOOR_SLOTS = 80
WINDOW_SLOTS = 8
QUORUM = 6
# A vote counts within one bin of a centre that is within one bin of an
# observed bin, as in the streaming detector.
TOL = 1
SPAN = 1


def load_iq(path: str, skip_s: float) -> tuple[np.ndarray, dict]:
    meta_path = path[:-3] + ".json"
    meta = json.load(open(meta_path))
    raw = np.fromfile(path, dtype=np.int16)
    i = raw[0::2].astype(np.float32)
    q = raw[1::2].astype(np.float32)
    x = ((i + 1j * q) / 16.0).astype(np.complex64)
    skip = int(skip_s * float(meta["sample_rate_hz"]))
    if skip:
        x = x[skip:]
    return x, meta


def slot_bins(x: np.ndarray, N: int, os: int,
              chunk: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """Dechirp every non-overlapping slot; return bin and peak magnitude."""
    sps = N * os
    nslots = len(x) // sps
    dc = np.conj(upchirp(N, symbol=0)).astype(np.complex64)
    bins = np.empty(nslots, dtype=np.int32)
    mags = np.empty(nslots, dtype=np.float32)
    for s in range(0, nslots, chunk):
        e = min(nslots, s + chunk)
        seg = x[s * sps:e * sps].reshape(e - s, N, os).mean(axis=2)
        seg *= dc
        spec = np.abs(np.fft.fft(seg, axis=1))
        bins[s:e] = spec.argmax(axis=1)
        mags[s:e] = spec.max(axis=1)
    return bins, mags


def valid_slots(mags: np.ndarray) -> np.ndarray:
    """Mirror the streaming detector's calibration and tracking floor."""
    valid = np.zeros(len(mags), dtype=bool)
    if len(mags) <= CAL_SLOTS:
        return valid
    floor0 = float(np.percentile(mags[:CAL_SLOTS], 25)) * 0.5
    valid[:CAL_SLOTS] = mags[:CAL_SLOTS] > floor0
    ring = mags[:FLOOR_SLOTS].astype(np.float32).copy()
    pos = 0
    for i in range(CAL_SLOTS, len(mags)):
        ring[pos] = mags[i]
        pos = (pos + 1) % FLOOR_SLOTS
        valid[i] = mags[i] > float(ring.min()) * 0.5
    return valid


def best_counts(bins: np.ndarray, valid: np.ndarray, N: int,
                chunk: int = 200000) -> np.ndarray:
    """Best agreeing count per sliding eight-slot window."""
    tol, span = TOL, SPAN
    nwin = len(bins) - WINDOW_SLOTS + 1
    out = np.zeros(max(nwin, 0), dtype=np.int16)
    for s in range(0, nwin, chunk):
        e = min(nwin, s + chunk)
        wb = np.lib.stride_tricks.sliding_window_view(
            bins[s:e + WINDOW_SLOTS - 1], WINDOW_SLOTS)
        wv = np.lib.stride_tricks.sliding_window_view(
            valid[s:e + WINDOW_SLOTS - 1], WINDOW_SLOTS)
        best = np.zeros(e - s, dtype=np.int16)
        for a in range(WINDOW_SLOTS):
            base = wb[:, a]
            allowed = wv[:, a]
            for d in range(-span, span + 1):
                centre = (base + d) % N
                dist = np.abs(wb - centre[:, None])
                dist = np.minimum(dist, N - dist)
                cnt = np.sum(wv & (dist <= tol), axis=1)
                cnt = np.where(allowed, cnt, 0).astype(np.int16)
                np.maximum(best, cnt, out=best)
        best = np.where(wv.sum(axis=1) >= QUORUM, best, 0).astype(np.int16)
        out[s:e] = best
    return out


def analyse_config(x: np.ndarray, fs: float, bw_khz: int, sf: int) -> dict:
    bw = bw_khz * 1000.0
    decim = streaming_decimation(fs, bw)
    xd = decimate(x, decim, int(round(fs / bw))) if decim > 1 else x
    os_ = int(round(fs / decim / bw))
    N = 1 << sf
    bins, mags = slot_bins(xd, N, os_)
    valid = valid_slots(mags)
    bin_counts = np.bincount(bins, minlength=N).astype(int)
    windows = max(len(bins) - WINDOW_SLOTS + 1, 0)
    h = np.bincount(best_counts(bins, valid, N), minlength=9)
    hist = [int(v) for v in h]
    rates = {
        f">={k}_per_hour": round(
            float(h[k:].sum()) / windows * (len(bins) / (len(x) / fs) * 3600.0),
            1) if windows else 0.0
        for k in (4, 5, 6, 7, 8)
    }
    return {
        "sf": sf, "bw_khz": bw_khz, "os": os_, "decim": decim,
        "slots": int(len(bins)), "windows": int(windows),
        "valid_fraction": round(float(valid.mean()), 6),
        "slot_bin_top_fraction": round(float(bin_counts.max() / len(bins)), 5),
        "slot_bin_min_fraction": round(float(bin_counts.min() / len(bins)), 5),
        "slot_bin_counts": [int(v) for v in bin_counts],
        "best_window_hist": hist,
        "window_quorum_per_hour": rates,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--iq", required=True)
    ap.add_argument("--bw", type=int, default=None, help="kHz; default sidecar bw_khz")
    ap.add_argument("--sf", default="5,6,7")
    ap.add_argument("--skip-s", type=float, default=0.5)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    x, meta = load_iq(args.iq, args.skip_s)
    fs = float(meta["sample_rate_hz"])
    bw = int(args.bw if args.bw is not None else meta["bw_khz"])
    sfs = [int(v) for v in args.sf.split(",") if v.strip()]
    raw = np.fromfile(args.iq, dtype=np.int16)
    i = raw[0::2].astype(np.float32) / 16.0
    q = raw[1::2].astype(np.float32) / 16.0
    results = {
        "source": meta.get("source"),
        "capture": {
            "bw_khz": bw,
            "sample_rate_hz": int(fs),
            "lo_offset_hz": meta.get("lo_offset_hz"),
            "rx_gain_db": meta.get("rx_gain_db"),
            "rx_lo_hz": meta.get("rx_lo_hz"),
            "skip_s": args.skip_s,
            "rms_raw_counts": round(float(np.sqrt(np.mean(i * i + q * q))), 4),
            "mean_i": round(float(i.mean()), 4),
            "mean_q": round(float(q.mean()), 4),
        },
        "configs": {},
    }
    for sf in sfs:
        row = analyse_config(x, fs, bw, sf)
        results["configs"][f"sf{sf}_bw{bw}"] = row
        h = row["best_window_hist"]
        print(f"sf{sf} bw{bw}: slots={row['slots']} valid={row['valid_fraction']:.4f} "
              f"windows={row['windows']} >=6={sum(h[6:])} "
              f"({row['window_quorum_per_hour']['>=6_per_hour']:.0f}/h)", flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)
            f.write("\n")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
