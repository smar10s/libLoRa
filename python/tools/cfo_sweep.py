"""CFO tolerance sweep for the libLoRa Python decoder.

Measures the maximum carrier frequency offset the decoder can tolerate before
PER exceeds 10%.  Each trial encodes a random payload, injects a precise
fractional-bin carrier offset plus calibrated AWGN, and attempts to decode.

The SNR operating point defaults to the measured 10% PER threshold + 3 dB
(from the AWGN sensitivity baseline), so the only stressor is the CFO.

Usage:
    PYTHONPATH=python python python/tools/cfo_sweep.py [OPTIONS]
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
from liblora.impair import tone_offset  # noqa: E402

# ── 10% PER thresholds from the AWGN baseline (BW125, CR1, 32 B) ──────────
# These are the measured in-band SNR values at which PER = 10%.
# Source: docs/data/sensitivity/bw125-32b.json.

SENSITIVITY_10PCT: dict[int, float] = {
    5:  -1.69,
    6:  -5.02,
    7:  -7.45,
    8:  -10.38,
    9:  -13.09,
    10: -16.08,
    11: -19.07,
    12: -21.71,
}

# Default: operate 3 dB above the 10% PER cliff.
SNR_MARGIN = 3.0

# ── CFO sweep range ────────────────────────────────────────────────────────
# The preamble run detects any integer offset; the residual CFO grid covers
# ±1.5 bins.  The practical limit is the wrap ambiguity at N/2 bins (= BW/2
# in Hz).  Default sweep: fraction of N from 0 to ~N/2, so the edges are
# comparable across SFs.
DEFAULT_CFO_FRACS = [
    0.0, 1/128, 1/64, 1/32, 1/16, 1/8, 3/16, 1/4, 5/16, 3/8, 7/16,
]


# ── Single-trial worker ─────────────────────────────────────────────────────

def _init_worker() -> None:
    """Suppress BLAS thread oversubscription inside worker processes."""
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"


def _run_trial(
    sf: int,
    cr: int,
    plen: int,
    bw_khz: float,
    fs: float,
    snr_db: float,
    cfo_bins: float,
    seed: int,
) -> dict:
    """Encode, impair with CFO + AWGN, decode.  Returns a result dict."""
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, size=plen, dtype=np.uint8))

    N = 1 << sf
    bw = bw_khz * 1000.0
    os_ratio = int(fs / bw)

    # Encode.
    packet_iq = lora_encode(payload, sf, bw_khz * 1000.0, cr=cr, fs=fs)

    # Silence padding: 2 symbol durations each side.
    pad_len = 2 * N * os_ratio
    buf = np.zeros(pad_len + len(packet_iq) + pad_len, dtype=np.complex64)
    buf[pad_len : pad_len + len(packet_iq)] = packet_iq

    # Apply carrier offset.
    if cfo_bins != 0.0:
        buf = tone_offset(buf, cfo_bins, N, bw, fs)

    # In-band AWGN (same calibration as sensitivity_sweep.py).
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


# ── Aggregation ─────────────────────────────────────────────────────────────

def _aggregate(results: list[dict]) -> tuple[int, int, int, float]:
    errors = sum(1 for r in results if not r["ok"])
    decode_failures = sum(1 for r in results if r["decode_fail"])
    crc_failures = sum(1 for r in results if r["crc_fail"])
    mean_dt = float(np.mean([r["dt"] for r in results])) if results else 0.0
    return errors, decode_failures, crc_failures, mean_dt


def _print_row(
    sf: int, cr: int, plen: int, cfo_bins: float, snr_db: float,
    trials: int, errors: int, mean_dt: float,
) -> None:
    per = errors / trials if trials > 0 else 0.0
    passed = trials - errors
    print(
        f"SF{sf:<2d} CR{cr}  {plen:>3d}B  CFO={cfo_bins:>5.1f}bins  "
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
    ap.add_argument("--plen", default="32", help="Payload length (default: 32)")
    ap.add_argument("--bw", type=float, default=125.0, help="Bandwidth kHz (default: 125)")
    ap.add_argument(
        "--cfo", default=None,
        help="CFO values in bins, comma-separated (overrides default sweep)",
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
    args = ap.parse_args()

    sfs = [int(x) for x in args.sf.split(",")]
    crs = [int(x) for x in args.cr.split(",")]
    plens = [int(x) for x in args.plen.split(",")]
    bw_khz = args.bw
    fs = args.fs
    trials = args.trials
    base_seed = args.seed

    cfo_override = (
        [float(x) for x in args.cfo.split(",")]
        if args.cfo else None
    )

    # Build job list.  When --cfo is not given, the default sweep is in
    # fractions of N so the edges stay at the same physical frequency
    # (fraction of BW) across SFs.
    Job = tuple[int, int, int, float, float, float, float, int]
    jobs: list[Job] = []
    group_keys: list[tuple[int, int, int, float, float]] = []
    seen: set[tuple[int, int, int, float, float]] = set()

    # Per-SF CFO lists (bins).
    sf_cfo_bins: dict[int, list[float]] = {}
    for sf in sfs:
        N = 1 << sf
        if cfo_override is not None:
            sf_cfo_bins[sf] = cfo_override
        else:
            sf_cfo_bins[sf] = sorted(set(round(f * N, 1) for f in DEFAULT_CFO_FRACS))

    for sf in sfs:
        if args.snr is not None:
            snr_db = args.snr
        else:
            base_snr = SENSITIVITY_10PCT.get(sf, -10.0)
            snr_db = round(base_snr + args.snr_margin, 1)
        cfo_list = sf_cfo_bins[sf]
        for cr in crs:
            for plen in plens:
                for cfo in cfo_list:
                    key = (sf, cr, plen, cfo, snr_db)
                    if key not in seen:
                        group_keys.append(key)
                        seen.add(key)
                    for t in range(trials):
                        seed = (
                            base_seed
                            + sf * 10_000_000
                            + cr * 1_000_000
                            + plen * 1_000
                            + int((cfo + 30) * 100) * trials
                            + t
                        )
                        jobs.append((sf, cr, plen, bw_khz, fs, snr_db, cfo, seed))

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
                sf_k, cr_k, plen_k, cfo_k, snr_k = key
                errors, _, _, mean_dt = _aggregate(collected[key])
                _print_row(sf_k, cr_k, plen_k, cfo_k, snr_k, trials, errors, mean_dt)

    elapsed = time.perf_counter() - t_start
    print(f"\nDone: {len(group_keys)} points, {len(jobs)} trials, "
          f"{elapsed:.1f}s total", flush=True)

    # Output rows.
    out_rows: list[dict] = []
    for key in group_keys:
        sf_k, cr_k, plen_k, cfo_k, snr_k = key
        errors, decode_failures, crc_failures, mean_dt = _aggregate(collected[key])
        out_rows.append({
            "sf": sf_k,
            "cr": cr_k,
            "payload_len": plen_k,
            "bw_khz": bw_khz,
            "cfo_bins": cfo_k,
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
                               "cfo_bins", "snr_db", "trials", "errors", "per"],
            )
            writer.writeheader()
            for row in out_rows:
                writer.writerow({k: row[k] for k in writer.fieldnames})
        print(f"CSV written to {args.csv}")

    # Summary table: one block per SF (CFO bins differ across SFs).
    for sf in sfs:
        cfo_list = sf_cfo_bins[sf]
        N = 1 << sf
        print(f"\nSF{sf} (N={N}):  ", end="")
        for cfo in cfo_list:
            print(f"{cfo:>7.1f}", end="")
        print("  (CFO bins)")
        print(f"{'':16s} {'SNR(dB)':>8s}  ", end="")
        for cfo in cfo_list:
            frac = cfo / N
            print(f"{frac:>7.3f}", end="")
        print("  (frac of N)")
        for cr in crs:
            for plen in plens:
                if args.snr is not None:
                    snr_db = args.snr
                else:
                    snr_db = round(SENSITIVITY_10PCT.get(sf, -10.0) + args.snr_margin, 1)
                label = f"  CR{cr} {plen}B"
                print(f"{label:16s} {snr_db:>8.1f}  ", end="")
                for cfo in cfo_list:
                    key = (sf, cr, plen, cfo, snr_db)
                    if key in collected:
                        errors, _, _, _ = _aggregate(collected[key])
                        per = errors / trials
                        print(f"{per:>7.2f}", end="")
                    else:
                        print(f"{'---':>7s}", end="")
                print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
