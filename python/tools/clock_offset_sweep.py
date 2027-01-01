"""Clock-offset sweep: does every config decode at every crystal offset?

A real transmitter's crystal shifts its carrier and its sample clock by
the same fraction.  This tool encodes a known packet, applies that matched
offset (``impair.crystal_offset``), adds mild noise, and decodes.  It
records, per case: success, decode time, and how many clock hypotheses the
search tried.

The goldens all sit near +17.5 ppm on this scale, so that column is the
one the decoder was tuned on.  Every other column is new coverage.  ``probes``
counts decode attempts, not clock hypotheses; the production path allows two.

``--snr`` selects the in-band SNR (default 20 dB) and ``--trials`` repeats
each case with paired payloads and noise across ppm values, so a PER gap
separates a clock-path failure from ordinary sensitivity misses.

Usage:
    PYTHONPATH=python python python/tools/clock_offset_sweep.py
    PYTHONPATH=python python python/tools/clock_offset_sweep.py \\
        --sf 11,12 --bw 500 --ppm -30,-17.5,0,17.5,30 --plen 255
    PYTHONPATH=python python python/tools/clock_offset_sweep.py \\
        --sf 12 --bw 125 --plen 255 --ppm -30,0,30 --snr -17.8 --trials 100
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(_HERE)), "python"))

FS = 2_500_000.0
FC = 915e6
SNR_DB = 20.0  # in-band; far above sensitivity, so failures are acquisition
DEFAULT_PPM = [-30, -20, -17.5, -10, -5, 0, 5, 10, 17.5, 20, 30]


class _Timeout(Exception):
    pass


def _alarm(_sig, _frm):
    raise _Timeout


def run_case(sf: int, bw_khz: int, cr: int, plen: int, ppm: float,
             seed: int, timeout_s: int, snr_db: float = SNR_DB,
             trial: int = 0) -> dict:
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    from liblora import acquire as acq
    from liblora.impair import crystal_offset
    from liblora.mod import encode

    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, size=plen, dtype=np.uint8))
    os_ = int(FS / (bw_khz * 1e3))
    x = encode(payload, sf, bw_khz * 1000.0, cr=cr, fs=FS)
    pad = np.zeros(4 * (1 << sf) * os_, dtype=np.complex64)
    x = np.concatenate([pad, x, pad])
    x = crystal_offset(x, ppm, FC, FS)
    p_sig = float(np.mean(np.abs(encode(payload, sf, bw_khz * 1000.0, cr=cr, fs=FS)) ** 2))
    sigma = np.sqrt(p_sig * os_ / 10 ** (snr_db / 10) / 2)
    x = (x + sigma * (rng.standard_normal(len(x))
                      + 1j * rng.standard_normal(len(x)))).astype(np.complex64)

    probes = {"n": 0}
    core = acq._decode_candidate

    def counted(*a, **k):
        probes["n"] += 1
        return core(*a, **k)

    acq._decode_candidate = counted
    out = {"sf": sf, "bw": bw_khz, "cr": cr, "plen": plen, "ppm": ppm,
           "snr_db": snr_db, "trial": trial}
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout_s)
    t0 = time.perf_counter()
    try:
        res = acq.demodulate(x, sf, bw_khz * 1e3, fs=FS, rf_hz=FC)
        status = ("ok" if res and bytes(res[0].payload) == payload
                  else "wrong" if res else "miss")
        eps = res[0].sfo_eps if res else None
    except _Timeout:
        status, eps = "timeout", None
    finally:
        signal.alarm(0)
        acq._decode_candidate = core
    out.update(status=status, dt=time.perf_counter() - t0,
               probes=probes["n"], sfo_eps=eps)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", default="5,6,7,8,9,10,11,12")
    ap.add_argument("--bw", default="125,250,500")
    ap.add_argument("--cr", type=int, default=1)
    ap.add_argument("--plen", type=int, default=255)
    ap.add_argument("--ppm", default=",".join(str(p) for p in DEFAULT_PPM))
    ap.add_argument("--timeout", type=int, default=900, help="seconds per case")
    ap.add_argument("--snr", type=float, default=SNR_DB,
                    help="in-band SNR in dB (default 20)")
    ap.add_argument("--trials", type=int, default=1,
                    help="paired trials per case (default 1)")
    ap.add_argument("--seed", type=int, default=42, help="base seed")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="clock_offset_sweep.jsonl")
    ap.add_argument("--json", default=None,
                    help="write all rows as one JSON object to PATH")
    a = ap.parse_args()

    sfs = [int(s) for s in a.sf.split(",")]
    bws = [int(b) for b in a.bw.split(",")]
    ppms = [float(p) for p in a.ppm.split(",")]
    cases = []
    for trial in range(a.trials):
        for sf in sfs:
            for bw in bws:
                seed = (a.seed + 10_000_000 * sf + 100_000 * bw
                        + 100 * a.plen + trial)
                for ppm in ppms:
                    cases.append((sf, bw, a.cr, a.plen, ppm, seed,
                                  a.timeout, a.snr, trial))
    # Longest first, so the slow cases do not trail at the end.
    cases.sort(key=lambda c: -(1 << c[0]) / c[1])

    rows = []
    with open(a.out, "a") as log, ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run_case, *c) for c in cases]
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(f"  sf{r['sf']:<2} bw{r['bw']:<3} {r['ppm']:+6.1f} ppm  "
                  f"{r['status']:<7} {r['dt']:7.1f}s  probes {r['probes']:3d}",
                  flush=True)

    print(f"\n{a.plen} B, CR{a.cr}, {a.snr:.1f} dB in-band, "
          f"{a.trials} paired trial(s).  "
          "Cell: probes (ok) / MISS / WRONG / T/O.")
    print(f"{'config':<11}" + "".join(f"{p:>+8.1f}" for p in ppms))
    for sf in sfs:
        for bw in bws:
            line = f"sf{sf} bw{bw:<4}"
            for p in ppms:
                cell_rows = [x for x in rows
                             if (x["sf"], x["bw"], x["ppm"]) == (sf, bw, p)]
                ok = sum(x["status"] == "ok" for x in cell_rows)
                if a.trials == 1 and ok == 1:
                    cell = str(cell_rows[0]["probes"])
                elif ok == len(cell_rows):
                    cell = f"{ok}/{len(cell_rows)}"
                else:
                    kinds = sorted({x["status"] for x in cell_rows
                                    if x["status"] != "ok"})
                    cell = f"{ok}/{len(cell_rows)}" + (
                        " " + "/".join(kinds) if kinds else "")
                line += f"{cell:>8}"
            print(line)
    bad = sum(r["status"] != "ok" for r in rows)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"meta": {"sf": sfs, "bw": bws, "cr": a.cr,
                                "plen": a.plen, "ppm": ppms,
                                "snr_db": a.snr, "trials": a.trials,
                                "seed": a.seed},
                       "rows": rows}, f, indent=1)
            f.write("\n")
        print(f"written {a.json}")
    print(f"\n{len(rows) - bad}/{len(rows)} decoded")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
