"""Score collision captures: where each packet landed, and who decoded it.

Reads a ``collision_capture.py`` run. For each trial it measures, from the
capture alone, each sender's packet start and level. It then records the
listener's result and runs libLoRa's batch receiver on the same IQ.

Placement uses a known-payload locator. Each sender's payload is known,
so its data symbols are known. The locator dechirps the capture on every
chip phase and sums the spectrum at the expected bin of each data symbol.
The best start is that packet's data start. It is a measurement tool, not
a receiver: it uses the payload, which a receiver never has.

Timing and carrier offset alias in a dechirp, so the locator removes each
sender's carrier offset first. The offsets come from ``clock_survey.py``
and are passed in ppm.  The sender's crystal also moves its sample clock, so
the locator resamples by the same ppm before reading the fixed chip grid;
at SF12 that drift is a chip over the payload.

``--os N`` rescores a capture at N samples per chip (``--os 1`` is one sample
per chip), band-limiting and decimating with the receiver's front end.  The
preamble length and sync byte come from the run sidecar.  ``--workers N``
scores N trials in parallel; an SF12 locator scan is minutes per packet.

The output is one JSON line per trial and a table binned by placement.
Placement is the weak start minus the strong start, in symbols.

Usage:
    PYTHONPATH=python python python/tools/collision_score.py \\
        captures/collisions/run1 --ppm 8653=2.085 --ppm 8A4B=2.288
    PYTHONPATH=python python python/tools/collision_score.py \\
        captures/collisions/run1 --os 1 --workers 8
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from liblora.acquire import (_get_antialias, _oversampling, _resample,
                             decode_window, detect)
from liblora.common import upchirp
from liblora.mod import encode_symbols


# Symbols from the packet start to the data start, less one chip: eight
# preamble chirps, two sync chirps and the 2.25-symbol SFD
# (docs/lora-phy.md#frame-geometry).  SF5/6 add two chirps.
def _head_symbols(sf: int, preamble: int) -> float:
    return preamble + 4.25 + (2 if sf <= 6 else 0)


def load_iq(path: str) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int16).astype(np.float32)
    return (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)


def save_iq(path: str, iq: np.ndarray) -> None:
    """Write complex IQ in the capture format: int16 interleaved, same scale."""
    out = np.empty(2 * len(iq), dtype=np.int16)
    out[0::2] = np.clip(np.round(iq.real), -32768, 32767)
    out[1::2] = np.clip(np.round(iq.imag), -32768, 32767)
    out.tofile(path)


def decimate_to_os(iq: np.ndarray, fs: float, bw: float,
                   target_os: int) -> tuple[np.ndarray, float]:
    """Band-limit to BW/2 and decimate a capture to ``target_os`` per chip.

    The filter is the receiver's front end, so a one-sample-per-chip scoring
    sees the same band-limited signal as the decoder.  The target must divide
    the capture's oversampling exactly; both ends stay on the chip grid.
    """
    ratio = _oversampling(fs, bw)
    if target_os < 1 or target_os > ratio:
        raise ValueError(
            f"target os {target_os} must be in 1..{ratio} for fs={fs} bw={bw}"
        )
    if ratio % target_os:
        raise ValueError(
            f"target os {target_os} does not divide capture os {ratio}"
        )
    if target_os == ratio:
        return iq, float(fs)
    step = ratio // target_os
    h = _get_antialias(1.0 / (2.0 * ratio))
    filtered = np.convolve(iq, h, mode="same")
    out = filtered[::step].astype(np.complex64, copy=False).copy()
    return out, float(fs) / step


def sync_words_from_meta(meta: dict) -> tuple[int, ...]:
    """The sync bytes a run's packets use; old runs default to private 0x12."""
    if "sync_words" in meta:
        words = tuple(int(w) for w in meta["sync_words"])
        if not words:
            raise ValueError("run sync_words is empty")
        return words
    return (int(meta.get("sync_word", 0x12)),)


def to_chips(iq: np.ndarray, os_: int, phase: int = 0) -> np.ndarray:
    """One sample per chip, by averaging each chip's samples.

    ``phase`` skips that many input samples first, to land the chip grid
    on a packet that starts between chips.
    """
    n = (len(iq) - phase) // os_
    return iq[phase: phase + n * os_].reshape(n, os_).mean(axis=1)


HEADER_SYMBOLS = 8


# Sub-chip grid phases tried per packet.  A packet between chips loses up
# to ~4 dB of dechirp peak; a quarter-chip grid keeps that under ~0.3 dB.
SUBCHIP = 4


def locate_fine(iq: np.ndarray, os_: int, symbols: np.ndarray, N: int,
                cfo_hz: float, bw: float, ppm: float = 0.0,
                final_block: int = 0) -> dict:
    """:func:`locate` on the best of ``SUBCHIP`` chip-grid phases.

    ``ppm`` is the sender's crystal offset.  The sender's clock moves its
    carrier and its sample clock together, so the capture is resampled by
    the inverse of that fraction before the fixed chip grid is read.  At SF12
    a 25 ppm gap otherwise drifts the payload by a chip, which moves a symbol
    past the expected bin.  The residual is second order (ppm^2).  The last
    ``final_block`` data symbols are the SX1262's unknown final interleave
    block (D5) and are not matched.

    The data start is returned in chips of the unshifted grid.
    """
    if ppm:
        iq = _resample(iq, -ppm * 1e-6)
    best = None
    for ph in sorted({q * os_ // SUBCHIP for q in range(SUBCHIP)}):
        r = locate(to_chips(iq, os_, ph), symbols, N, cfo_hz, bw,
                   final_block=final_block)
        if best is None or (r["hits"], r["level_db"]) > (best["hits"], best["level_db"]):
            r["data_chip"] = r["data_chip"] + ph / os_
            best = r
    return best


def locate(x: np.ndarray, symbols: np.ndarray, N: int, cfo_hz: float,
           bw: float, final_block: int = 0) -> dict:
    """Data start (in chips) and level of one known packet in ``x``.

    ``x`` is one sample per chip.  Only the symbols after the eight-symbol
    header block are matched: two senders with one config send the same
    header, so a loud sender's header would pull a quiet sender's match.
    ``final_block`` drops the SX1262's unknown final interleave block (D5).
    The level is the mean dechirp peak at the
    expected bins, as dB of a unit-amplitude chirp.  ``hits`` counts the
    matched symbols whose slot peaks at the expected bin.  Noise alone hits
    one symbol in N, so a third of them is a confident placement.
    """
    t = np.arange(len(x))
    y = x * np.exp(-2j * np.pi * cfo_hz / bw * t)
    dc = np.conj(upchirp(N, symbol=0))
    symbols = symbols[HEADER_SYMBOLS:]
    if final_block and len(symbols) > final_block:
        symbols = symbols[:-final_block]
    L = len(symbols)
    best = (-1.0, 0, 0, 0.0, 0)
    for p in range(N):
        k = (len(y) - p) // N
        seg = y[p:p + k * N].reshape(k, N) * dc
        A = np.abs(np.fft.fft(seg, axis=1))
        if k < L:
            continue
        # Match on each bin as a share of its slot's peak.  A slot counts
        # fully only when the expected bin is the slot's strongest.  A louder
        # packet's energy then cannot outscore a clean quiet peak.
        R = A / (A.max(axis=1, keepdims=True) + 1e-12)
        for b in (-1, 0, 1):
            idx = (symbols + b) % N
            # score[k0] = sum_i R[k0 + i, idx[i]]
            s = np.zeros(k - L + 1)
            lv = np.zeros(k - L + 1)
            for i in range(L):
                s += R[i:k - L + 1 + i, idx[i]]
                lv += A[i:k - L + 1 + i, idx[i]]
            j = int(np.argmax(s))
            if s[j] > best[0]:
                hits = sum(int(np.argmax(A[j + i]) == idx[i]) for i in range(L))
                best = (float(s[j]), p + j * N, b, float(lv[j]), hits)
    _, start, b, level, hits = best
    start -= HEADER_SYMBOLS * N
    min_hits = 3 if L <= 5 and N >= 1024 else max(4, L // 3)
    return {"data_chip": start, "bin": b, "level_db":
            float(20 * np.log10(max(level / L / N, 1e-12))),
            "hits": hits, "of": L, "placed": hits >= min_hits}


def librx(iq: np.ndarray, sf: int, bw: float, cr: int, fs: float,
          rf_hz: float, sync_words: tuple[int, ...] = (0x12,)
          ) -> tuple[list[str], list[float]]:
    """libLoRa's batch receiver on the capture.

    Returns the payloads (hex) it decodes, and each detection's coarse
    start in symbols.  The starts tell a detector miss from a decode miss.
    """
    got = []
    starts = []
    sym = (1 << sf) * fs / bw
    for det in detect(iq, sf, bw, sync_words=sync_words, fs=fs):
        starts.append(det.coarse / sym)
        r = decode_window(iq, det, sf, bw, rf_hz=rf_hz,
                          sync_words=sync_words, fs=fs)
        if r is not None and r.crc_ok:
            h = r.payload.hex().upper()
            if h not in got:
                got.append(h)
    return got, starts


# A detection belongs to a packet when its coarse start falls in that
# packet's preamble: from a symbol before it to its last preamble symbol.
def _detected(starts: list[float], start_sym: float, preamble: int) -> bool:
    return any(start_sym - 1 <= s <= start_sym + preamble for s in starts)


def _score_trial(task: tuple[dict, dict]) -> dict:
    """Place and score one trial from the run's sidecar context."""
    tr, ctx = task
    run = ctx["run"]
    meta = ctx["meta"]
    sf, bw, cr = ctx["sf"], ctx["bw"], ctx["cr"]
    N, fs, os_ = ctx["N"], ctx["fs"], ctx["os_"]
    preamble, sync_words, head = ctx["preamble"], ctx["sync_words"], ctx["head"]
    syms, cfo, role_ppm = ctx["syms"], ctx["cfo"], ctx["role_ppm"]
    score_os, no_liblora = ctx["score_os"], ctx["no_liblora"]
    final_block = ctx["final_block"]

    iq = load_iq(os.path.join(run, tr["name"] + ".iq"))
    roles = {"solo-strong": ["strong"], "solo-weak": ["weak"],
             "pair": ["strong", "weak"]}[tr["kind"]]
    scored_iq = iq
    fs_score = fs
    os_score = os_
    if score_os is not None and score_os != os_:
        scored_iq, fs_score = decimate_to_os(iq, fs, bw, score_os)
        os_score = score_os
    loc = {r: locate_fine(scored_iq, os_score, syms[r], N, cfo[r], bw,
                          ppm=role_ppm[r], final_block=final_block)
           for r in roles}
    for r in roles:
        loc[r]["start_sym"] = loc[r]["data_chip"] / N - head + 1 / N
    synthetic = bool(meta.get("synthetic"))
    heard = {r: None if synthetic else any(e["kind"] == "rx" and e["hex"] ==
                    meta["senders"][r]["payload_hex"]
                    for e in tr["listener"]) for r in roles}
    rec = {"trial": tr["trial"], "kind": tr["kind"], "loc": loc,
           "listener": heard,
           "peak_fs": float(np.max(np.abs(iq.view(np.float32)))) / 32768}
    if "true_start_s" in tr:
        for r in roles:
            loc[r]["true_sym"] = tr["true_start_s"][r] * bw / N
    if tr["kind"] == "pair":
        k = tr["keyed_s"]
        rec["keyed_sym"] = (k["weak"] - k["strong"]) * bw / N
        if loc["strong"]["placed"] and loc["weak"]["placed"]:
            rec["placement_sym"] = (loc["weak"]["start_sym"]
                                    - loc["strong"]["start_sym"])
            rec["gap_db"] = (loc["strong"]["level_db"]
                             - loc["weak"]["level_db"])
    if not no_liblora:
        got, starts = librx(scored_iq, sf, bw, cr, fs_score,
                            meta["freq_hz"], sync_words=sync_words)
        rec["liblora"] = {r: meta["senders"][r]["payload_hex"] in got
                          for r in roles}
        rec["liblora_detected"] = {
            r: _detected(starts, loc[r]["start_sym"], preamble)
            for r in roles if loc[r]["placed"]}
        rec["liblora_other"] = [h for h in got if h not in
                                [meta["senders"][r]["payload_hex"]
                                 for r in syms]]
    return rec


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--ppm", action="append", default=[],
                    help="SERIALSUFFIX=ppm, a sender's offset vs the Pluto")
    ap.add_argument("--no-liblora", action="store_true")
    ap.add_argument("--os", dest="score_os", type=int, default=None,
                    help="rescore at this many samples per chip")
    ap.add_argument("--workers", type=int, default=1,
                    help="score trials in parallel (default 1)")
    ap.add_argument("--bin", type=float, default=4.0,
                    help="placement bin width in symbols for the table")
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error("--workers must be at least 1")

    with open(os.path.join(args.run, "run.json")) as f:
        meta = json.load(f)
    sf, bw, cr = meta["sf"], meta["bw_khz"] * 1000.0, meta["cr"]
    N = 1 << sf
    fs = meta["fs"]
    os_ = int(round(fs / bw))
    preamble = meta.get("preamble", 8)
    sync_words = sync_words_from_meta(meta)
    head = _head_symbols(sf, preamble)
    ppm = {}
    for item in args.ppm:
        k, v = item.split("=")
        ppm[k.upper()] = float(v)
    role_ppm = {}
    syms = {}
    for role, s in meta["senders"].items():
        hits = [v for k, v in ppm.items() if s["serial"].upper().endswith(k)]
        role_ppm[role] = hits[0] if hits else float(s.get("ppm", 0.0))
        syms[role] = encode_symbols(bytes.fromhex(s["payload_hex"]), sf,
                                    meta["bw_khz"] * 1000.0, cr=cr).astype(int)
    cfo = {r: role_ppm[r] * 1e-6 * meta["senders"][r]["freq_hz"]
           + (meta["senders"][r]["freq_hz"] - meta["freq_hz"])
           for r in syms}
    data_syms = len(syms["strong"]) - HEADER_SYMBOLS
    final_block = cr + 4 if data_syms > cr + 4 else 0
    pkt_syms = head + len(syms["strong"])

    out_path = os.path.join(args.run, "scored.jsonl")
    with open(os.path.join(args.run, "trials.jsonl")) as f:
        trials = [json.loads(line) for line in f]
    ctx = {
        "run": args.run, "meta": meta, "sf": sf, "bw": bw, "cr": cr, "N": N,
        "fs": fs, "os_": os_, "preamble": preamble, "sync_words": sync_words,
        "head": head, "syms": syms, "cfo": cfo, "role_ppm": role_ppm,
        "final_block": final_block, "score_os": args.score_os,
        "no_liblora": args.no_liblora,
    }
    tasks = [(tr, ctx) for tr in trials]
    rows = []
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for rec in ex.map(_score_trial, tasks, chunksize=1):
                rows.append(rec)
                print(_line(rec), flush=True)
    else:
        for task in tasks:
            rec = _score_trial(task)
            rows.append(rec)
            print(_line(rec), flush=True)

    _fill_unplaced(rows)
    with open(out_path, "w") as out:
        for rec in rows:
            out.write(json.dumps(rec) + "\n")
    solo = {r: [x["loc"][r]["level_db"] for x in rows if x["kind"] == f"solo-{r}"]
            for r in ("strong", "weak")}
    if solo["strong"] and solo["weak"]:
        print(f"\nsolo levels at the Pluto: strong {np.median(solo['strong']):.1f} dB, "
              f"weak {np.median(solo['weak']):.1f} dB, gap "
              f"{np.median(solo['strong']) - np.median(solo['weak']):.1f} dB")
    print(f"packet {pkt_syms:.2f} symbols; placement = weak start - strong start")
    _table(rows, args.bin, pkt_syms)
    errs = [abs(v["start_sym"] - v["true_sym"]) for x in rows
            for v in x["loc"].values() if "true_sym" in v and v["placed"]]
    if errs:
        print(f"\nlocator vs truth: {len(errs)} placed packets, worst "
              f"{max(errs):.3f} sym, "
              f"{sum(1 for x in rows for v in x['loc'].values() if not v['placed'])}"
              f" unplaced")
    print(f"\nscored {len(rows)} trials -> {out_path}")
    return 0


def _fill_unplaced(rows: list[dict]) -> None:
    """Predict the placement of pairs the locator could not place.

    A weak packet whose payload lies under the strong one has no clean
    symbols to match.  Its placement is the host's keying offset plus the
    run's median keying bias, measured on the pairs that were placed.
    The gap is the median solo gap.  Both are marked as predicted.
    """
    placed = [r for r in rows if r["kind"] == "pair" and "placement_sym" in r]
    bias = (float(np.median([r["placement_sym"] - r["keyed_sym"] for r in placed]))
            if placed else 0.0)
    lv = {k: [r["loc"][k]["level_db"] for r in rows if r["kind"] == f"solo-{k}"]
          for k in ("strong", "weak")}
    gap = (float(np.median(lv["strong"]) - np.median(lv["weak"]))
           if lv["strong"] and lv["weak"] else float("nan"))
    for r in rows:
        if r["kind"] != "pair":
            continue
        if "placement_sym" in r:
            r["source"] = "measured"
            continue
        r["placement_sym"] = r["keyed_sym"] + bias
        r["gap_db"] = gap
        r["source"] = "predicted"
    if placed:
        jit = [r["placement_sym"] - r["keyed_sym"] - bias for r in placed]
        print(f"\nkeying bias {bias:+.2f} sym, jitter rms "
              f"{float(np.sqrt(np.mean(np.square(jit)))):.2f} sym over "
              f"{len(placed)} placed pairs")


def _line(rec: dict) -> str:
    parts = [f"t{rec['trial']:04d} {rec['kind']:12s}"]
    for r, v in rec["loc"].items():
        parts.append(f"{r[0]}@{v['start_sym']:+7.2f} {v['level_db']:6.1f}dB "
                     f"h{v['hits']:2d}/{v['of']}")
    if "placement_sym" in rec and "gap_db" in rec:
        parts.append(f"place {rec['placement_sym']:+6.2f} gap {rec['gap_db']:5.1f}")
    if None not in rec["listener"].values():
        parts.append("sx " + "".join(r[0].upper() if v else "." for r, v in
                                     rec["listener"].items()))
    if "liblora" in rec:
        parts.append("ll " + "".join(r[0].upper() if v else "." for r, v in
                                     rec["liblora"].items()))
    return "  ".join(parts)


def _table(rows: list[dict], width: float, pkt: float) -> None:
    pairs = [r for r in rows if r["kind"] == "pair"]
    if not pairs:
        return
    print(f"\n{'placement':>16s} {'n':>3s} {'gap':>5s}  "
          f"{'SX strong':>9s} {'SX weak':>8s}  {'LL strong':>9s} {'LL weak':>8s}")
    edges = np.arange(np.floor(min(r["placement_sym"] for r in pairs) / width) * width,
                      max(r["placement_sym"] for r in pairs) + width, width)
    for lo, hi in itertools.pairwise(edges):
        b = [r for r in pairs if lo <= r["placement_sym"] < hi]
        if not b:
            continue

        def frac(key, role, b=b):
            v = [r[key][role] for r in b
                 if key in r and r[key][role] is not None]
            return f"{sum(v)}/{len(v)}" if v else "-"
        gap = np.median([r["gap_db"] for r in b])
        print(f"[{lo:+6.1f},{hi:+6.1f}) {len(b):3d} {gap:5.1f}  "
              f"{frac('listener', 'strong'):>9s} {frac('listener', 'weak'):>8s}  "
              f"{frac('liblora', 'strong'):>9s} {frac('liblora', 'weak'):>8s}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
