"""Summarize scored collision runs by overlap region.

Reads ``scored.jsonl`` from one or more ``collision_score.py`` runs and
prints one table: overlap region by run. Each cell shows how often the
listener (SX) and libLoRa (LL) decoded the strong and the weak packet.

Placement is the weak start minus the strong start, in symbols. P is the
packet length, H the head (preamble, sync and SFD) and ``pre`` the preamble
length from the run sidecar. The regions are:

| Region | Placement | What overlaps |
|---|---|---|
| clear-  | p <= -P          | nothing; weak first |
| wtail   | -P < p <= -(P-pre) | weak tail over the strong preamble |
| A       | -(P-pre) < p <= -pre | strong preamble inside the weak packet |
| near    | -pre < p < pre     | the two preambles overlap |
| B       | pre <= p < P-H     | weak preamble and SFD under the strong payload |
| C-sfd   | P-H <= p < P-pre   | strong tail over the weak sync and SFD |
| C       | P-pre <= p < P     | strong tail over the weak preamble only |
| clear+  | p >= P           | nothing; strong first |

Usage:
    PYTHONPATH=python python python/tools/collision_summary.py RUN [RUN ...]
"""

from __future__ import annotations

import json
import os
import sys

REGIONS = ("clear-", "wtail", "A", "near", "B", "C-sfd", "C", "clear+")


def region(p: float, P: float, H: float, pre: int = 8) -> str:
    if p <= -P:
        return "clear-"
    if p <= -(P - pre):
        return "wtail"
    if p <= -pre:
        return "A"
    if p < pre:
        return "near"
    if p < P - H:
        return "B"
    if p < P - pre:
        return "C-sfd"
    if p < P:
        return "C"
    return "clear+"


def frame(meta: dict) -> tuple[float, float]:
    """``(P, H)``: packet and head length in symbols, from the run's config."""
    from liblora.hw.rak import packet_seconds

    sf, bw = meta["sf"], meta["bw_khz"]
    pre = meta.get("preamble", 8)
    sym = (1 << sf) / (bw * 1000.0)
    P = packet_seconds(sf, bw * 1000.0, meta["cr"], meta["payload_len"],
                       pre) / sym
    H = pre + 4.25 + (2 if sf <= 6 else 0)
    return P, H


def _load(run: str) -> tuple[dict, list[dict]]:
    with open(os.path.join(run, "run.json")) as f:
        meta = json.load(f)
    with open(os.path.join(run, "scored.jsonl")) as f:
        rows = [json.loads(x) for x in f]
    return meta, rows


def summarize(run: str) -> tuple[str, dict, float]:
    meta, rows = _load(run)
    P, H = frame(meta)
    pre = meta.get("preamble", 8)
    pairs = [r for r in rows if r["kind"] == "pair"]
    gaps = sorted(r["gap_db"] for r in pairs if r.get("source") == "measured")
    gap = gaps[len(gaps) // 2] if gaps else float("nan")
    cells: dict[str, dict] = {}
    for r in pairs:
        c = cells.setdefault(region(r["placement_sym"], P, H, pre),
                             {"n": 0, "sx": [0, 0], "ll": [0, 0], "sx_on": True})
        c["n"] += 1
        for i, role in enumerate(("strong", "weak")):
            if r["listener"][role] is None:
                c["sx_on"] = False
            else:
                c["sx"][i] += bool(r["listener"][role])
            c["ll"][i] += bool(r.get("liblora", {}).get(role))
    return os.path.basename(run.rstrip("/")), cells, gap


def covered_detail(run: str) -> None:
    """Region C split by how many weak preamble symbols the tail covers."""
    meta, rows = _load(run)
    P, _ = frame(meta)
    pre = meta.get("preamble", 8)
    bins: dict[int, list] = {}
    for r in rows:
        if r["kind"] != "pair":
            continue
        cov = P - r["placement_sym"]
        if not -1 <= cov < pre + 4:
            continue
        b = bins.setdefault(int(cov // 1) if cov >= 0 else -1, [0, 0, 0, None])
        b[0] += 1
        b[2] += bool(r.get("liblora_detected", {}).get("weak"))
        if r["listener"]["weak"] is not None:
            b[3] = (b[3] or 0) + bool(r["listener"]["weak"])
        b[1] += bool(r.get("liblora", {}).get("weak"))
    print(f"\n{os.path.basename(run.rstrip('/'))}: weak packet by preamble "
          f"symbols under the strong tail (>= {pre} means its SFD too)")
    for k in sorted(bins):
        n, ll, det, sx = bins[k]
        label = "none" if k < 0 else f"[{k},{k + 1})"
        sxs = "-" if sx is None else f"{sx}/{n}"
        print(f"  {label:>8s}  n {n:3d}  SX weak {sxs:>6s}  LL weak {ll}/{n}"
              f"  LL detected {det}/{n}")


def main(argv: list[str] | None = None) -> int:
    import argparse

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--covered", action="store_true",
                    help="also print the weak-preamble coverage detail")
    ap.add_argument("runs", nargs="*", help="scored run directories")
    args = ap.parse_args(argv)
    if not args.runs:
        ap.error("at least one RUN is required")
    runs = [summarize(r) for r in args.runs]
    print("cell = SX strong/weak | LL strong/weak, as counts of n\n")
    head = f"{'run':28s} {'gap':>5s} " + " ".join(f"{r:>17s}" for r in REGIONS)
    print(head)
    for name, cells, gap in runs:
        out = []
        for reg in REGIONS:
            c = cells.get(reg)
            if not c:
                out.append(f"{'-':>17s}")
                continue
            sx = f"{c['sx'][0]}/{c['sx'][1]}" if c["sx_on"] else "-"
            out.append(f"{c['n']:2d}:{sx:>5s}|{c['ll'][0]}/{c['ll'][1]:<3d}".rjust(17))
        print(f"{name[:28]:28s} {gap:5.1f} " + " ".join(out))
    if args.covered:
        for r in args.runs:
            covered_detail(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
