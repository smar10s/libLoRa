"""PER vs SNR sensitivity sweep for the libLoRa Python decoder.

Generates synthetic LoRa waveforms at controlled per-symbol SNR levels and
measures the packet error rate.  Each trial encodes a random payload, pads it
with silence, injects AWGN calibrated to the in-packet signal power, and
attempts to decode.

Per-symbol SNR definition: noise power is uniform across the whole capture but
set so the ratio of signal power (measured over the chirp-only portion) to
noise power equals the target.  This matches the physical model — constant
noise floor, signal present only during the packet.  ``impair.awgn()`` is NOT
used because it averages over the whole capture (including silence).

Usage:
    PYTHONPATH=python python python/tools/sensitivity_sweep.py [OPTIONS]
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

# ── Auto SNR ranges (per-symbol, dB) ────────────────────────────────────────
# Covers the ~1%–90% PER region based on theoretical LoRa sensitivity.

AUTO_SNR: dict[int, tuple[float, float, float]] = {
    # SF5/6 are extrapolated from the measured SF7-12 trend (3 dB per SF);
    # their real ranges are unmeasured.
    5:  (4.0,   -4.0,  -1.0),
    6:  (1.0,   -7.0,  -1.0),
    7:  (-2.0,  -10.0, -1.0),
    8:  (-5.0,  -13.0, -1.0),
    9:  (-8.0,  -16.0, -1.0),
    10: (-11.0, -19.0, -1.0),
    11: (-14.0, -22.0, -1.0),
    12: (-17.0, -25.0, -1.0),
}


def _snr_range(sf: int, override: tuple[float, float, float] | None) -> list[float]:
    """SNR values for one spreading factor, high to low."""
    if override is not None:
        lo, hi, step = override
    else:
        lo, hi, step = AUTO_SNR[sf]
    # numpy arange with float step can miss the endpoint; round to avoid it.
    vals = np.arange(lo, hi + step * 0.5, step)
    return [round(float(v), 1) for v in vals]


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
    seed: int,
) -> dict:
    """Encode, impair, decode one trial.  Returns a result dict."""
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, size=plen, dtype=np.uint8))

    # Encode the clean packet.
    packet_iq = lora_encode(payload, sf, bw_khz * 1000.0, cr=cr, fs=fs)

    # Silence padding: 2 symbol durations on each side.
    N = 1 << sf
    os_ratio = int(fs / (bw_khz * 1000.0))
    pad_len = 2 * N * os_ratio
    buf = np.zeros(pad_len + len(packet_iq) + pad_len, dtype=np.complex64)
    buf[pad_len : pad_len + len(packet_iq)] = packet_iq

    # In-band AWGN: noise calibrated so that the in-band SNR (signal power
    # divided by noise power in the signal bandwidth) matches the target.
    #
    # The noise is wideband (sampled at fs), but only the portion in BW
    # matters to the decoder.  The per-sample noise variance must account
    # for the oversampling ratio os = fs / BW:
    #
    #   sigma^2 = P_signal * os / 10^(snr_db / 10)
    #
    # Without the os factor the noise is os times too weak and the label
    # is wideband SNR, not in-band SNR.
    p_signal = float(np.mean(np.abs(packet_iq.astype(np.complex128)) ** 2))
    p_noise = p_signal * os_ratio / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(p_noise / 2.0)
    noise = (
        rng.standard_normal(len(buf)) + 1j * rng.standard_normal(len(buf))
    ) * scale
    impaired = (buf.astype(np.complex128) + noise).astype(np.complex64)

    t0 = time.perf_counter()
    results = demodulate(impaired, sf, bw_khz * 1000.0, rf_hz=915e6, fs=fs)
    dt = time.perf_counter() - t0

    # Score.
    if not results:
        return {"ok": False, "crc_fail": False, "decode_fail": True, "dt": dt}
    r = results[0]
    if not r.crc_ok:
        return {"ok": False, "crc_fail": True, "decode_fail": False, "dt": dt}
    if bytes(r.payload) != payload:
        return {"ok": False, "crc_fail": False, "decode_fail": False, "dt": dt}
    return {"ok": True, "crc_fail": False, "decode_fail": False, "dt": dt}


# ── Aggregation and output ──────────────────────────────────────────────────

def _aggregate(
    results: list[dict],
) -> tuple[int, int, int, float]:
    """(errors, decode_failures, crc_failures, mean_dt) from trial results."""
    errors = sum(1 for r in results if not r["ok"])
    decode_failures = sum(1 for r in results if r["decode_fail"])
    crc_failures = sum(1 for r in results if r["crc_fail"])
    mean_dt = float(np.mean([r["dt"] for r in results])) if results else 0.0
    return errors, decode_failures, crc_failures, mean_dt


def _print_row(
    sf: int, cr: int, plen: int, snr_db: float,
    trials: int, errors: int, mean_dt: float,
) -> None:
    """Print one progress line."""
    passed = trials - errors
    per = errors / trials if trials > 0 else 0.0
    print(
        f"SF{sf:<2d} CR{cr}  {plen:>3d}B  SNR={snr_db:>5.1f}dB: "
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
    ap.add_argument(
        "--cr", default="1,4",
        help="Coding rates, comma-separated (default: 1,4)",
    )
    ap.add_argument(
        "--plen", default="32,255",
        help="Payload lengths, comma-separated (default: 32,255)",
    )
    ap.add_argument("--bw", type=float, default=125.0, help="Bandwidth in kHz (default: 125)")
    ap.add_argument(
        "--snr-range", default=None,
        help="SNR range as LO,HI,STEP in dB (overrides auto per-SF)",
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

    snr_override: tuple[float, float, float] | None = None
    if args.snr_range is not None:
        parts = [float(x) for x in args.snr_range.split(",")]
        lo, hi, step = parts[0], parts[1], parts[2]
        # The step sign must agree with the sweep direction.
        if lo > hi and step > 0:
            step = -step
        elif lo < hi and step < 0:
            step = -step
        snr_override = (lo, hi, step)

    # Build the full job list: (sf, cr, plen, snr_db, trial_index, seed).
    Job = tuple[int, int, int, float, float, float, int]
    jobs: list[Job] = []
    # Track the grouping order for deterministic output.
    group_keys: list[tuple[int, int, int, float]] = []
    seen: set[tuple[int, int, int, float]] = set()

    for sf in sfs:
        snrs = _snr_range(sf, snr_override)
        for cr in crs:
            for plen in plens:
                for snr_db in snrs:
                    key = (sf, cr, plen, snr_db)
                    if key not in seen:
                        group_keys.append(key)
                        seen.add(key)
                    for t in range(trials):
                        # Unique seed per trial: deterministic and collision-free.
                        seed = base_seed + sf * 10_000_000 + cr * 1_000_000 + plen * 1_000 + int((snr_db + 30) * 10) * trials + t
                        jobs.append((sf, cr, plen, bw_khz, fs, snr_db, seed))

    # Collect results keyed by (sf, cr, plen, snr_db).
    collected: dict[tuple[int, int, int, float], list[dict]] = {k: [] for k in group_keys}
    completed_groups: set[tuple[int, int, int, float]] = set()

    t_start = time.perf_counter()

    # Run with a process pool (or serial if workers=1).
    max_workers = max(1, args.workers)
    with ProcessPoolExecutor(
        max_workers=max_workers, initializer=_init_worker,
    ) as pool:
        futs = {
            pool.submit(_run_trial, *job): (job[0], job[1], job[2], job[5])
            for job in jobs
        }
        for fut in as_completed(futs):
            key = futs[fut]
            result = fut.result()
            collected[key].append(result)
            # Print when a group completes.
            if len(collected[key]) == trials and key not in completed_groups:
                completed_groups.add(key)
                sf_k, cr_k, plen_k, snr_k = key
                errors, _, _, mean_dt = _aggregate(collected[key])
                _print_row(sf_k, cr_k, plen_k, snr_k, trials, errors, mean_dt)

    elapsed = time.perf_counter() - t_start
    print(f"\nDone: {len(group_keys)} points, {len(jobs)} trials, "
          f"{elapsed:.1f}s total", flush=True)

    # Build output rows in the original group order.
    out_rows: list[dict] = []
    for key in group_keys:
        sf_k, cr_k, plen_k, snr_k = key
        errors, decode_failures, crc_failures, mean_dt = _aggregate(collected[key])
        out_rows.append({
            "sf": sf_k,
            "cr": cr_k,
            "payload_len": plen_k,
            "snr_db": snr_k,
            "trials": trials,
            "errors": errors,
            "per": round(errors / trials, 4) if trials > 0 else 0.0,
            "decode_failures": decode_failures,
            "crc_failures": crc_failures,
            "mean_decode_s": round(mean_dt, 4),
        })

    # JSON output.
    if args.json:
        blob = {
            "meta": {
                "bw_khz": bw_khz,
                "fs": fs,
                "trials": trials,
                "seed": base_seed,
                "date": datetime.now(timezone.utc).isoformat(),
            },
            "results": out_rows,
        }
        with open(args.json, "w") as f:
            json.dump(blob, f, indent=2)
        print(f"JSON written to {args.json}")

    # CSV output.
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["sf", "cr", "payload_len", "snr_db",
                               "trials", "errors", "per"],
            )
            writer.writeheader()
            for row in out_rows:
                writer.writerow({k: row[k] for k in writer.fieldnames})
        print(f"CSV written to {args.csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
