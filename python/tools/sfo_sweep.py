"""SFO tolerance sweep for the libLoRa Python decoder.

Measures the maximum sample-clock offset (SFO) the decoder can tolerate
before PER exceeds 10%.  Each trial encodes a random payload, applies a
sample-clock stretch of ``(1 + eps)`` plus calibrated AWGN, and attempts to
decode.

Uses 255 B payloads by default because SFO drift accumulates over the packet
and is most stressful at long payload lengths.

The SNR operating point defaults to the measured 10% PER threshold + 3 dB
(from the AWGN sensitivity baseline).

Usage:
    PYTHONPATH=python python python/tools/sfo_sweep.py [OPTIONS]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))

from liblora.mod import encode as lora_encode  # noqa: E402
from liblora.acquire import demodulate  # noqa: E402
from liblora.impair import sample_clock_offset  # noqa: E402

# ── 10% PER thresholds from the AWGN baseline (BW125, CR1) ────────────────
# Source: docs/data/sensitivity/bw125-255b.json and bw125-32b.json.

SENSITIVITY_10PCT_255B: dict[int, float] = {
    5:  -0.91,
    6:  -3.47,
    7:  -6.57,
    8:  -9.35,
    9:  -12.32,
    10: -15.20,
    11: -18.00,
    12: -21.03,
}

# Fallback for 32 B (used if plen != 255).
SENSITIVITY_10PCT_32B: dict[int, float] = {
    5:  -1.69,
    6:  -5.02,
    7:  -7.45,
    8:  -10.38,
    9:  -13.09,
    10: -16.08,
    11: -19.07,
    12: -21.71,
}

SNR_MARGIN = 3.0

# ── SFO sweep range ───────────────────────────────────────────────────────
# The clock has a finite decode plateau around the true ratio.  This sweep
# measures that plateau with the clock correction held off; the coherent
# carrier-predicted path is gated separately.  Tolerance depends on SF and
# payload length: more symbols = more drift accumulation.  Focus on the
# 0–100 ppm region where the edges live.
DEFAULT_EPS = [
    0.0, 2e-6, 5e-6, 1e-5, 1.5e-5, 2e-5, 2.5e-5, 3e-5,
    4e-5, 5e-5, 6e-5, 8e-5, 1e-4,
]


# ── Single-trial worker ─────────────────────────────────────────────────────

def _init_worker() -> None:
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"


def _run_trial(
    sf: int,
    cr: int,
    plen: int,
    bw_khz: float,
    fs: float,
    snr_db: float,
    eps: float,
    seed: int,
) -> dict:
    """Encode, impair with SFO + AWGN, decode."""
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, size=plen, dtype=np.uint8))

    N = 1 << sf
    bw = bw_khz * 1000.0
    os_ratio = int(fs / bw)

    packet_iq = lora_encode(payload, sf, bw_khz * 1000.0, cr=cr, fs=fs)

    pad_len = 2 * N * os_ratio
    buf = np.zeros(pad_len + len(packet_iq) + pad_len, dtype=np.complex64)
    buf[pad_len : pad_len + len(packet_iq)] = packet_iq

    # Apply sample-clock offset.
    if eps != 0.0:
        buf = sample_clock_offset(buf, eps)

    # In-band AWGN.
    p_signal = float(np.mean(np.abs(packet_iq.astype(np.complex128)) ** 2))
    p_noise = p_signal * os_ratio / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(p_noise / 2.0)
    noise = (
        rng.standard_normal(len(buf)) + 1j * rng.standard_normal(len(buf))
    ) * scale
    impaired = (buf.astype(np.complex128) + noise).astype(np.complex64)

    t0 = time.perf_counter()
    results = demodulate(impaired, sf, bw, rf_hz=915e6, fs=fs)
    dt = time.perf_counter() - t0

    if not results:
        return {"ok": False, "crc_fail": False, "decode_fail": True, "dt": dt}
    r = results[0]
    if not r.crc_ok:
        return {"ok": False, "crc_fail": True, "decode_fail": False, "dt": dt}
    if bytes(r.payload) != payload:
        return {"ok": False, "crc_fail": False, "decode_fail": False, "dt": dt}
    return {"ok": True, "crc_fail": False, "decode_fail": False, "dt": dt}


def _aggregate(results: list[dict]) -> tuple[int, int, int, float]:
    errors = sum(1 for r in results if not r["ok"])
    decode_failures = sum(1 for r in results if r["decode_fail"])
    crc_failures = sum(1 for r in results if r["crc_fail"])
    mean_dt = float(np.mean([r["dt"] for r in results])) if results else 0.0
    return errors, decode_failures, crc_failures, mean_dt


def _print_row(
    sf: int, cr: int, plen: int, eps: float, snr_db: float,
    trials: int, errors: int, mean_dt: float,
) -> None:
    per = errors / trials if trials > 0 else 0.0
    passed = trials - errors
    print(
        f"SF{sf:<2d} CR{cr}  {plen:>3d}B  eps={eps:>+10.1e}  "
        f"SNR={snr_db:>5.1f}dB: "
        f"{passed}/{trials} (PER={per:.2f})  [{mean_dt:.2f}s/trial]",
        flush=True,
    )


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--sf", default="5,6,7,8,9,10,11,12",
        help="Spreading factors, comma-separated (default: 5,6,7,8,9,10,11,12)",
    )
    ap.add_argument("--cr", default="1", help="Coding rate (default: 1)")
    ap.add_argument("--plen", default="255", help="Payload length (default: 255)")
    ap.add_argument("--bw", type=float, default=125.0, help="Bandwidth kHz (default: 125)")
    ap.add_argument(
        "--eps", default=None,
        help="SFO eps values, comma-separated (overrides default sweep)",
    )
    ap.add_argument(
        "--snr-margin", type=float, default=SNR_MARGIN,
        help="dB above 10%% PER threshold (default: 3.0)",
    )
    ap.add_argument(
        "--snr", type=float, default=None,
        help="Explicit SNR in dB (overrides margin-based auto)",
    )
    ap.add_argument("--trials", type=int, default=100, help="Trials per point (default: 100)")
    ap.add_argument("--workers", type=int, default=1, help="Parallel workers (default: 1)")
    ap.add_argument("--json", default=None, help="Write JSON results to PATH")
    ap.add_argument("--csv", default=None, help="Write CSV results to PATH")
    ap.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42)")
    ap.add_argument("--fs", type=float, default=2_500_000.0, help="Sample rate (default: 2500000)")
    ap.add_argument(
        "--bidirectional", action="store_true",
        help="Sweep both +eps and -eps (default: positive only)",
    )
    args = ap.parse_args()

    sfs = [int(x) for x in args.sf.split(",")]
    crs = [int(x) for x in args.cr.split(",")]
    plens = [int(x) for x in args.plen.split(",")]
    bw_khz = args.bw
    fs = args.fs
    trials = args.trials
    base_seed = args.seed

    if args.eps:
        eps_list = [float(x) for x in args.eps.split(",")]
    else:
        eps_list = list(DEFAULT_EPS)
        if args.bidirectional:
            neg = [-e for e in DEFAULT_EPS if e > 0]
            eps_list = sorted(set(eps_list + neg))

    # Build job list.
    Job = tuple[int, int, int, float, float, float, float, int]
    jobs: list[Job] = []
    group_keys: list[tuple[int, int, int, float, float]] = []
    seen: set[tuple[int, int, int, float, float]] = set()

    for sf in sfs:
        for cr in crs:
            for plen in plens:
                if args.snr is not None:
                    snr_db = args.snr
                else:
                    table = (SENSITIVITY_10PCT_255B if plen >= 200
                             else SENSITIVITY_10PCT_32B)
                    snr_db = round(table.get(sf, -10.0) + args.snr_margin, 1)
                for eps in eps_list:
                    key = (sf, cr, plen, eps, snr_db)
                    if key not in seen:
                        group_keys.append(key)
                        seen.add(key)
                    for t in range(trials):
                        seed = (
                            base_seed
                            + sf * 10_000_000
                            + cr * 1_000_000
                            + plen * 1_000
                            + int((eps + 1e-3) * 1e8) * trials
                            + t
                        )
                        jobs.append((sf, cr, plen, bw_khz, fs, snr_db, eps, seed))

    collected: dict[tuple, list[dict]] = {k: [] for k in group_keys}
    completed_groups: set[tuple] = set()

    t_start = time.perf_counter()

    max_workers = max(1, args.workers)
    with ProcessPoolExecutor(
        max_workers=max_workers, initializer=_init_worker,
    ) as pool:
        futs = {
            pool.submit(_run_trial, *job): (job[0], job[1], job[2], job[6], job[5])
            for job in jobs
        }
        for fut in as_completed(futs):
            key = futs[fut]
            result = fut.result()
            collected[key].append(result)
            if len(collected[key]) == trials and key not in completed_groups:
                completed_groups.add(key)
                sf_k, cr_k, plen_k, eps_k, snr_k = key
                errors, _, _, mean_dt = _aggregate(collected[key])
                _print_row(sf_k, cr_k, plen_k, eps_k, snr_k, trials, errors, mean_dt)

    elapsed = time.perf_counter() - t_start
    print(f"\nDone: {len(group_keys)} points, {len(jobs)} trials, "
          f"{elapsed:.1f}s total", flush=True)

    # Output rows.
    out_rows: list[dict] = []
    for key in group_keys:
        sf_k, cr_k, plen_k, eps_k, snr_k = key
        errors, decode_failures, crc_failures, mean_dt = _aggregate(collected[key])
        out_rows.append({
            "sf": sf_k,
            "cr": cr_k,
            "payload_len": plen_k,
            "bw_khz": bw_khz,
            "eps": eps_k,
            "snr_db": snr_k,
            "trials": trials,
            "errors": errors,
            "per": round(errors / trials, 4) if trials > 0 else 0.0,
            "decode_failures": decode_failures,
            "crc_failures": crc_failures,
            "mean_decode_s": round(mean_dt, 4),
        })

    if args.json:
        blob = {
            "meta": {
                "bw_khz": bw_khz,
                "fs": fs,
                "trials": trials,
                "seed": base_seed,
                "snr_margin_db": args.snr_margin,
                "date": datetime.now(timezone.utc).isoformat(),
            },
            "results": out_rows,
        }
        with open(args.json, "w") as f:
            json.dump(blob, f, indent=2)
        print(f"JSON written to {args.json}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["sf", "cr", "payload_len", "bw_khz",
                               "eps", "snr_db", "trials", "errors", "per"],
            )
            writer.writeheader()
            for row in out_rows:
                writer.writerow({k: row[k] for k in writer.fieldnames})
        print(f"CSV written to {args.csv}")

    # Summary table.
    print(f"\n{'Config':16s} {'SNR(dB)':>8s}  ", end="")
    for eps in eps_list:
        print(f"{eps:>10.1e}", end="")
    print("  (eps)")
    for sf in sfs:
        for cr in crs:
            for plen in plens:
                if args.snr is not None:
                    snr_db = args.snr
                else:
                    table = SENSITIVITY_10PCT_255B if plen >= 200 else SENSITIVITY_10PCT_32B
                    snr_db = round(table.get(sf, -10.0) + args.snr_margin, 1)
                label = f"SF{sf} CR{cr} {plen}B"
                print(f"{label:16s} {snr_db:>8.1f}  ", end="")
                for eps in eps_list:
                    key = (sf, cr, plen, eps, snr_db)
                    if key in collected:
                        errors, _, _, _ = _aggregate(collected[key])
                        per = errors / trials
                        print(f"{per:>10.2f}", end="")
                    else:
                        print(f"{'---':>10s}", end="")
                print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
