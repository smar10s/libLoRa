"""Extract the 10% PER point from a ``sensitivity_sweep.py`` JSON result.

The sweep records PER at each SNR grid point.  This tool interpolates the
in-band SNR where PER crosses 10% and compares it with the non-coherent
orthogonal bound from ``theory.py``.

Usage:
    PYTHONPATH=python python python/tools/sensitivity_summary.py \
        results.json [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "python"))

from liblora.theory import inband_sensitivity  # noqa: E402

TARGET_PER = 0.10


def per_at_target(rows: list[dict], target: float = TARGET_PER) -> float | None:
    """Interpolate the SNR where PER crosses ``target``.

    Rows are sorted by SNR, highest first.  Returns ``None`` when the sweep
    does not bracket the target.
    """
    ordered = sorted(rows, key=lambda row: row["snr_db"], reverse=True)

    for row in ordered:
        if abs(row["per"] - target) < 1e-12:
            return float(row["snr_db"])

    for high, low in zip(ordered, ordered[1:]):
        if high["per"] < target < low["per"]:
            span = low["per"] - high["per"]
            frac = (target - high["per"]) / span
            return float(high["snr_db"]
                         + frac * (low["snr_db"] - high["snr_db"]))
    return None


def summarize(results: list[dict]) -> list[dict]:
    """One summary row per (bandwidth, sf, cr, payload_len) group."""
    groups: dict[tuple[float, int, int, int], list[dict]] = {}
    for row in results:
        bw_khz = float(row.get("bw_khz", 125.0))
        key = (bw_khz, int(row["sf"]), int(row["cr"]),
               int(row["payload_len"]))
        groups.setdefault(key, []).append(row)

    out = []
    for (bw_khz, sf, cr, plen), rows in sorted(groups.items()):
        measured = per_at_target(rows)
        theory = round(float(inband_sensitivity(sf, cr, plen,
                                                bw=bw_khz * 1000.0)), 2)
        out.append({
            "bw_khz": bw_khz,
            "sf": sf,
            "cr": cr,
            "payload_len": plen,
            "measured_db": None if measured is None else round(measured, 2),
            "theory_db": theory,
            "loss_db": None if measured is None else round(measured - theory, 2),
            "points": len(rows),
            "trials_per_point": int(rows[0]["trials"]),
            "brackets_target": measured is not None,
        })
    return out


def _load(path: str) -> list[dict]:
    with open(path) as f:
        doc = json.load(f)
    rows = doc["results"]
    bw_khz = doc.get("meta", {}).get("bw_khz")
    if bw_khz is not None:
        for row in rows:
            row.setdefault("bw_khz", bw_khz)
    return rows


def _print_table(rows: list[dict]) -> None:
    print(f"{'BW':>5} {'SF':>3} {'CR':>2} {'PLEN':>4} {'MEAS':>7} {'THEORY':>7} "
          f"{'LOSS':>6}")
    for row in rows:
        measured = ("n/a" if row["measured_db"] is None
                    else f"{row['measured_db']:.2f}")
        loss = "n/a" if row["loss_db"] is None else f"{row['loss_db']:.2f}"
        print(f"{row['bw_khz']:5.0f} {row['sf']:3d} {row['cr']:2d} "
              f"{row['payload_len']:4d} "
              f"{measured:>7} {row['theory_db']:7.2f} {loss:>6}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--json", default=None, help="write the summary to PATH")
    args = ap.parse_args(argv)

    results: list[dict] = []
    for path in args.results:
        results.extend(_load(path))

    rows = summarize(results)
    _print_table(rows)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"rows": rows}, f, indent=2)
        print(f"JSON written to {args.json}")

    missing = [row for row in rows if not row["brackets_target"]]
    if missing:
        print(f"{len(missing)} group(s) did not bracket 10% PER",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
