"""LoRa CSS packet acquisition — IQ samples to dechirped symbol values.

Preamble detection, joint timing/CFO frame estimation, the data-start pin,
carrier-predicted clock placement, and the top-level detect/decode split.  The
deterministic symbol-value to payload decode it feeds is in
:mod:`liblora.demod`.
"""

from __future__ import annotations

import numpy as np
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from liblora.common import (
    OS_TOLERANCE,
    SYNC_WORD,
    check_sf_bw,
    has_ldro,
    sync_bins,
    total_symbol_count,
    upchirp,
)
from liblora.demod import _decode_header, decode_symbol_bins

# Public surface.  The `_`-prefixed helpers are implementation detail; the C
# header is the real cross-language contract.
__all__ = [
    "demodulate",
    "detect",
    "decode_window",
    "Detection",
    "Packet",
    "FrameTiming",
    "decimate",
    "frame_timing",
    "clock_prior",
    "extract_bins",
]


# ---------------------------------------------------------------------------
# Chirp dechirp
# ---------------------------------------------------------------------------

def _fold_symbols(
    pkt: np.ndarray, start: int, n_syms: int, sps: int, N: int, os: int,
    dc: np.ndarray | None = None,
) -> np.ndarray:
    """Fold consecutive symbols to chip rate, optionally multiplied by ``dc``."""
    avail = (len(pkt) - start) // sps
    n = min(n_syms, avail)
    if n <= 0:
        return np.empty((0, N), dtype=np.complex64)
    segs = pkt[start:start + n * sps].reshape(n, sps)
    folded = segs.reshape(n, N, os).mean(axis=2)
    if dc is not None:
        folded = folded * dc
    return folded


def _dechirp_fold(seg: np.ndarray, dc_ref: np.ndarray, N: int, os: int) -> tuple[int, float]:
    """Dechirp one symbol: fold os→1 samples per chip, multiply, FFT.

    The dc_ref is a chip-rate complex conjugate upchirp (N samples).
    Folding before multiplication avoids ±1 bin errors from oversampled references.
    """
    sps = N * os
    folded = seg[:sps].reshape(N, os).mean(axis=1)
    mixed = folded * dc_ref
    spec = np.abs(np.fft.fft(mixed))
    sym = int(np.argmax(spec))
    return sym, float(spec[sym])



# ---------------------------------------------------------------------------
# Preamble detection and alignment
# ---------------------------------------------------------------------------

# The preamble is a run of identical up-chirps, eight or more.  A windowed
# majority over eight slots tolerates a flipped symbol; a consecutive-run rule
# does not.  Six of
# eight keeps the detector sensitive at the noise edge and still leaves a
# large false-alarm margin on noise-only captures.
_PREAMBLE_SLOTS = 8
_PREAMBLE_MIN_AGREE = 6

# An agreeing slot below this fraction of the window's strongest peak is a
# weak leading chirp, not the preamble.  The streaming detector uses the same
# fraction to pin its coarse start.
_START_PEAK_FRAC = 0.25


def _preamble_runs(iq: np.ndarray, N: int, os: int
                   ) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """Coarse preamble search: a windowed bin majority over symbol slots.

    Dechirp every non-overlapping slot and keep the sliding eight-slot window
    whose bins agree within ±1.  Six agreeing slots out of eight is a lock.
    The bin-agreement statistic is the detector; there is no magnitude cliff,
    so a weak but consistent preamble is not lost to a threshold.

    A candidate is only valid if a full eight-symbol alignment window remains
    after it, so a lock that reaches the end of the capture is dropped; a
    capture shorter than one symbol yields no candidates.

    Returns:
        ``(runs, peaks)``.  ``runs`` lists ``(sample_offset, cfo_bin,
        run_end)``, where ``run_end`` is the sample one past the run's last
        on-bin slot.  It is good to a symbol.  ``peaks`` is every slot's
        dechirped peak bin, before any level floor.
    """
    sps = N * os
    dc = np.conj(upchirp(N, symbol=0))

    n_slots = len(iq) // sps
    if n_slots == 0:
        return [], np.zeros(0, dtype=int)
    syms = np.zeros(n_slots, dtype=int)
    mags = np.zeros(n_slots)
    for i in range(n_slots):
        syms[i], mags[i] = _dechirp_fold(iq[i * sps:(i + 1) * sps], dc, N, os)
    peaks = syms.copy()

    # Reject only near-empty slots.  Half the smallest slot magnitude never
    # exceeds a real slot, so a weak packet is kept wherever the capture's
    # strongest packet is.  It drops exact-silence slots, whose bins are all
    # zero and would otherwise look like a perfect run.
    floor = 0.5 * float(np.min(mags))
    syms[mags <= floor] = -1

    candidates: list[tuple[int, int, int]] = []
    i = 0
    while i + _PREAMBLE_SLOTS <= n_slots:
        window = syms[i:i + _PREAMBLE_SLOTS]
        valid = window[window >= 0]
        if len(valid) < _PREAMBLE_MIN_AGREE:
            i += 1
            continue
        # Evaluate a three-bin window centred at an observed bin +/- 1, not
        # only on an observed bin.  A preamble split across two bins two apart
        # then still reaches a quorum.
        best_bin = int(valid[0])
        best_count = 0
        for b in valid:
            for delta in (-1, 0, 1):
                centre = (int(b) + delta) % N
                count = int(np.sum(
                    np.minimum((valid - centre) % N,
                               (centre - valid) % N) <= 1))
                if count > best_count:
                    best_count, best_bin = count, centre
        if best_count < _PREAMBLE_MIN_AGREE:
            i += 1
            continue

        agree = (window >= 0) & (
            np.minimum((window - best_bin) % N, (best_bin - window) % N) <= 1
        )
        first = int(np.argmax(agree))
        start = i + first
        cfo = Counter(int(s) for s in window[agree]).most_common(1)[0][0]

        # One packet, one candidate, at any preamble length (D11).  Hold while
        # the sliding window keeps a quorum on this bin; the run is still
        # preamble.
        def on(k: int) -> bool:
            b = syms[k]
            return b >= 0 and min((b - best_bin) % N, (best_bin - b) % N) <= 1

        hits = [on(k) for k in range(start, min(start + _PREAMBLE_SLOTS, n_slots))]
        j = start + _PREAMBLE_SLOTS
        while j < n_slots:
            hits.append(on(j))
            if sum(hits[-_PREAMBLE_SLOTS:]) < _PREAMBLE_MIN_AGREE:
                break
            j += 1
        last = start + max(k for k, h in enumerate(hits) if h)

        # Even with the near-empty floor, a weak leading chirp can agree with
        # the preamble bin.  Start at the first agreeing slot of the run within
        # a quarter of the run's strongest agreeing peak, so a weak prefix
        # does not pull the coarse start ahead of the real preamble.
        agree_idx = [k for k in range(start, last + 1) if on(k)]
        best_peak = max(mags[k] for k in agree_idx)
        gate = _START_PEAK_FRAC * best_peak
        start = next(k for k in agree_idx if mags[k] >= gate)
        candidates.append((start * sps, cfo, (last + 1) * sps))
        i = max(start + _PREAMBLE_SLOTS, j)

    # The alignment anchor must be followed by a full eight-symbol window
    # (the SFD estimator reads from it).  A lock that reaches the capture end
    # cannot supply one, so drop it rather than let the estimator dereference
    # a short window.
    return [c for c in candidates if c[0] + 8 * sps <= len(iq)], peaks



# ---------------------------------------------------------------------------
# Joint (timing, CFO) SFD frame-timing estimator (D7)
# ---------------------------------------------------------------------------

# A sub-symbol timing offset aliases into the dechirped bin with *opposite*
# sign for the up-chirp preamble and the down-chirp SFD, so timing and CFO must
# be solved jointly or the residual does not cancel (a two-stage estimate capped
# at 149 of the then-current 150 vectors and is O(N^2)).  The estimator below
# scans a fixed number of
# dechirp-sharpness candidates (step ``sps / _SFD_COARSE_DIV``) to localize the
# SFD down-chirps, then solves ``off`` and ``cfo`` in closed form from one
# down-chirp and the preamble up-chirps -- independent of ``N`` and payload.
#
# The scan is full-rate (no `os`-fold), but the decoder reads the payload with
# an `os`-sample fold, whose phase centre sits ``(os-1)/(2*os)`` chips late.
# The read pin is the SX1262 one-chip data offset plus that fold centre:
# ``1 + (os-1)/(2*os)`` chips.  It is applied to the unrounded SFD estimate.
# A fixed 1.5-chip pin is only correct as os grows; at os=2 it is 0.25 chip
# early.
#
# The data start lands between samples.  Its whole-sample part indexes the
# window; the fraction is carried into the symbol reads (D7).  At one sample
# per chip, dropping the fraction costs up to half a chip.

_DECHIRP_ZP = 4  # zero-pad factor for the sub-bin dechirp peak
_SFD_COARSE_DIV = 8  # coarse step = sps/8; must beat the sharpness peak's sps/4 width
# Scan points inside the SFD share one flat sharpness plateau; FFT rounding
# moves them by a few ulps.  Treat values this close as tied and keep the
# first, the leading edge at the SFD's true start.
_SFD_SHARP_TIE = 1e-5


def _pin_chips(os: int) -> float:
    """Decoder read pin in chips: one chip of hardware offset + fold centre."""
    return 1.0 + (os - 1) / (2.0 * os)


def _dechirp_zp(seg: np.ndarray, ref: np.ndarray) -> float:
    """Signed zero-padded dechirp bin (+ parabolic fraction), folded to [-N/2,N/2)."""
    spec = np.abs(np.fft.fft(seg * ref, n=len(seg) * _DECHIRP_ZP))
    k = int(np.argmax(spec))
    kk = k if k <= len(spec) // 2 else k - len(spec)
    y0, y1, y2 = spec[(k - 1) % len(spec)], spec[k], spec[(k + 1) % len(spec)]
    den = y0 - 2 * y1 + y2
    frac = (0.5 * (y0 - y2) / den) if den != 0 else 0.0
    return (kk + frac) / _DECHIRP_ZP


def _dechirp_zp_at(iq: np.ndarray, start: float, ref: np.ndarray,
                   sps: int) -> float | None:
    """Sub-bin dechirp of ``sps`` samples read from fractional ``start``."""
    i0 = int(np.floor(start))
    frac = start - i0
    n = len(iq)
    if frac < 1e-6:
        if i0 < 0 or i0 + sps > n:
            return None
        seg = iq[i0:i0 + sps]
    elif frac > 1.0 - 1e-6:
        if i0 + 1 < 0 or i0 + 1 + sps > n:
            return None
        seg = iq[i0 + 1:i0 + 1 + sps]
    else:
        if i0 < 0 or i0 + sps + 1 > n:
            return None
        seg = (iq[i0:i0 + sps] * (1.0 - frac)
               + iq[i0 + 1:i0 + 1 + sps] * frac)
    return _dechirp_zp(seg, ref)


def _sharp_fold(seg: np.ndarray, ref: np.ndarray, N: int, os: int) -> float:
    """Peak-to-mean of the chip-folded dechirp (one N-point FFT)."""
    folded = seg[: N * os] * ref
    folded = folded.reshape(N, os).mean(axis=1)
    spec = np.abs(np.fft.fft(folded))
    return float(spec.max()) / (float(spec.mean()) + 1e-30)


def _header_sharpness(iq: np.ndarray, data: int, N: int, os: int) -> float:
    """Mean dechirp sharpness of the eight-symbol header block.

    The header symbols are up-chirps.  At the true frame timing each
    dechirps to one clean tone; half a symbol off, each window holds two
    tone pieces and the peak-to-mean falls.  Eight symbols average past
    interference that can tie the SFD's two down-chirps.
    """
    sps = N * os
    dc = np.conj(upchirp(N, 0))
    vals = []
    for k in range(8):
        start = data + k * sps
        if start < 0 or start + sps > len(iq):
            break
        # Fold the raw symbol to chip rate before the dechirp product.  A
        # full-rate product phase-spreads high symbol values across a chip,
        # which lets noise win the alias score at low SNR.
        folded = iq[start:start + sps].reshape(N, os).mean(axis=1)
        spec = np.abs(np.fft.fft(folded * dc))
        vals.append(float(spec.max()) / (float(spec.mean()) + 1e-30))
    return float(np.mean(vals)) if vals else -1.0


def _best_alias(iq: np.ndarray, data: float, half: int,
                N: int, os: int) -> int:
    """The half-symbol alias whose header block is sharpest.

    The joint solve knows the SFD offset only to half a symbol, and the two
    down-chirps can tie under interference.  Resolve the alias from the
    eight-symbol header block instead, measured with no CRC.  Returns a
    move in samples: 0 or ``+/- half``.
    """
    best_move, best = 0, -1.0
    for move in (0, half, -half):
        score = _header_sharpness(iq, int(round(data + move)), N, os)
        if score > best:
            best, best_move = score, move
    return best_move


# The preamble is a run of identical up-chirps of any length (D11).  The
# decoder measures the run from the detection instead of counting a default.
# The run lasts while an eight-slot window keeps the detector's quorum on the
# run's bin, so a preamble the detector accepted is walked at the same
# sensitivity.  Its last on-bin slot in the last quorum window ends it.


def _preamble_run_end(iq: np.ndarray, coarse: int, N: int, os: int
                      ) -> int | None:
    """End of the preamble run, in symbol slots from ``coarse``.

    The run is found as the detector found it: the first eight-slot window
    from ``coarse`` with the 6/8 quorum, searched up to eight slots in.  A
    caller's detection may sit a few slots ahead of the preamble.  The run
    lasts while the sliding window keeps the quorum on its bin.  The result
    is one past the run's last slot.  The slots are not aligned to the
    packet, so it is good to a symbol; it places the SFD search, not the
    count.  Returns ``None`` when no window has a quorum or the capture ends
    inside the run.
    """
    sps = N * os
    dc = np.conj(upchirp(N, symbol=0))
    bins: list[int] = []

    def slot(k: int) -> int | None:
        while len(bins) <= k:
            a = coarse + len(bins) * sps
            if a < 0 or a + sps > len(iq):
                return None
            bins.append(_dechirp_fold(iq[a:a + sps], dc, N, os)[0])
        return bins[k]

    near = lambda b, c: min((b - c) % N, (c - b) % N) <= 1  # noqa: E731
    for w in range(_PREAMBLE_SLOTS + 1):
        if slot(w + _PREAMBLE_SLOTS - 1) is None:
            return None
        head = bins[w:w + _PREAMBLE_SLOTS]
        centre = max(((b + d) % N for b in head for d in (-1, 0, 1)),
                     key=lambda c: sum(near(b, c) for b in head))
        if sum(near(b, centre) for b in head) >= _PREAMBLE_MIN_AGREE:
            break
    else:
        return None
    hits = [near(b, centre) for b in bins[:w + _PREAMBLE_SLOTS]]
    while True:
        b = slot(w + _PREAMBLE_SLOTS)
        if b is None:
            return None
        hits.append(near(b, centre))
        if sum(hits[w + 1:w + 1 + _PREAMBLE_SLOTS]) < _PREAMBLE_MIN_AGREE:
            break
        w += 1
    last = max(k for k in range(w, w + _PREAMBLE_SLOTS) if hits[k])
    return last + 1


# A louder packet's tail can cover most of a preamble, so the run fails the
# quorum.  The packet's frame head is then still clear: two sync chirps and
# the SFD.  The decoder finds it in the window and ends the run there
# (D12; docs/performance.md#covered-preambles-characterization).
#
# A trigger reads each symbol slot's peak bin.  It fires where two slots step
# as the frame head does: preamble to sync 1, sync 1 to sync 2, or preamble
# straight to sync 2.  Slots straddle symbols, so all three steps occur.  A
# confirm then looks for the SFD's two down-chirps on one bin.  The sync peak
# and the SFD peak give the frame's chip offset and carrier: up-chirps peak
# at c - tau and down-chirps at c + tau.  It dechirps the four frame-head
# symbols on that grid.  Each adds its expected-bin peak over its spectrum
# mean.

# A hypothesis stops at its first symbol below this.  Noise gives about 2.5.
_HEAD_PRUNE = 4.0
# The four symbols' total a frame head needs.  Real frames scored 31-170 on
# the 2026-12-17 collision captures; noise never reached it in 1M slots.
_HEAD_SCORE = 24.0
# The trigger is the SFD's two consecutive down-chirps on one bin (within
# one bin).  Each must have a peak-to-mean-power ratio at least this high.
# A real down-chirp scored 18-82; noise rarely clears 8, and a pair never
# did in the collision tests.  This replaces the clean slot-step trigger,
# which a mixture of two packets can hide.
_HEAD_DOWN_PROM = 8.0
_HEAD_DOWN_TOL = 1
# How far past the detection the locator looks for the sync word, in
# symbols.  It bounds the scan to one window (D8).  A 16-symbol preamble
# found at its first symbol still fits.
_HEAD_REACH = 16
# A frame head within this many symbols of a preamble run's end belongs to
# that run's packet.  The run's end is good to a symbol here; the C
# streaming run can end 2.3 symbols early when the preamble's bin walks.
# Another packet's run ending this close overlaps the frame head anyway.
_HEAD_DEDUP = 3
# The frame path runs only for a sync set with at most this many distinct
# chirp pairs.  Its cost grows with each pair; all 256 bytes cost 143 times
# one byte at SF7 in Python.  Private, LoRaWAN and Meshtastic need three.  A
# wider set is preamble-only.
_HEAD_MAX_PAIRS = 4


def _near_bin(a: int, b: int, N: int, tol: int = 1) -> bool:
    return min((a - b) % N, (b - a) % N) <= tol


def _peak_ratio(seg: np.ndarray, ref: np.ndarray, b: int, N: int) -> float:
    """Best of three bins around ``b`` over the dechirped spectrum's mean."""
    spec = np.abs(np.fft.fft(seg * ref))
    m = max(spec[(b + d) % N] for d in (-1, 0, 1))
    return float(m / (spec.mean() + 1e-12))


def _confirm_head(x: np.ndarray, j: int, peaks: np.ndarray, N: int,
                  sync: tuple[int, int]) -> tuple[float, int, int] | None:
    """Score the frame head a trigger at slot ``j`` implies.

    ``x`` is at one sample per chip.  Returns ``(score, sync1_chip, bin)``
    for the best hypothesis, where ``bin`` is the frame's up-chirp bin.
    Returns ``None`` when the SFD is not found.
    """
    s1, s2 = sync
    up = upchirp(N, 0)
    dn = np.conj(up)
    down: dict[int, int] = {}

    def down_peak(k: int) -> int | None:
        if k not in down:
            if (k + 1) * N > len(x):
                return None
            down[k] = int(np.argmax(np.abs(np.fft.fft(x[k * N:(k + 1) * N] * up))))
        return down[k]

    # The seed slot carries the preamble or sync 1.  A mixture can corrupt
    # one slot's peak, so also try the two slots before it.
    seeds: list[int] = []
    for off in (0, 1, 2):
        if j - off < 0:
            continue
        b = int(peaks[j - off]) % N
        for u in (b, (b - s1) % N):
            if u not in seeds:
                seeds.append(u)
    best: tuple[float, int, int] | None = None
    # The SFD's two down-chirps fill two consecutive slots soon after.
    for k in range(j + 1, j + 4):
        a, b = down_peak(k), down_peak(k + 1)
        if a is None or b is None:
            break
        if not _near_bin(a, b, N):
            continue
        for u in seeds:
            two_tau = (a - u) % N
            for tau2 in (two_tau, two_tau + N):
                tau = tau2 / 2.0
                c = int(round(u + tau)) % N
                # Sync 1 starts two or three slots before the SFD's slot, at
                # a chip congruent to tau.
                for back in (2, 3):
                    s = int(round((k - back) * N + (tau % N)))
                    if s < 0 or s + 4 * N > len(x):
                        continue
                    expect = [((c + s1) % N, dn), ((c + s2) % N, dn),
                              (c, up), (c, up)]
                    score = 0.0
                    for i, (bin_, ref) in enumerate(expect):
                        r = _peak_ratio(x[s + i * N:s + (i + 1) * N], ref, bin_, N)
                        if r < _HEAD_PRUNE:
                            score = 0.0
                            break
                        score += r
                    if best is None or score > best[0]:
                        best = (score, s, int(round(u)) % N)
    return best


def _scan_heads(x: np.ndarray, N: int, sync_words: Iterable[int],
                peaks: np.ndarray | None = None,
                ) -> list[tuple[float, int, int]]:
    """Every confirmed frame head in ``x``: ``(score, sync1_chip, bin)``.

    ``x`` is at one sample per chip, with slots from its first sample.
    ``peaks`` are the slots' dechirped peak bins, if already computed.  One
    frame can trigger at neighbouring slots, so only the best head within
    four symbols is kept.  The list is in time order.  It is empty for a
    sync set wider than ``_HEAD_MAX_PAIRS`` distinct chirp pairs.
    """
    k = len(x) // N
    pairs = sorted({sync_bins(w, N) for w in sync_words})
    if k < 6 or len(pairs) > _HEAD_MAX_PAIRS:
        return []
    up = upchirp(N, 0)
    if peaks is None:
        dn = np.conj(up)
        spec = np.abs(np.fft.fft(x[:k * N].reshape(k, N) * dn, axis=1))
        peaks = np.argmax(spec, axis=1)
    peaks = np.asarray(peaks[:k])
    down_pow = np.abs(np.fft.fft(x[:k * N].reshape(k, N) * up, axis=1)) ** 2
    down_bins = down_pow.argmax(axis=1)
    down_prom = (down_pow.max(axis=1)
                 / (down_pow.mean(axis=1) + 1e-20))
    pair = np.zeros(max(k - 1, 0), bool)
    if k >= 2:
        dd = np.abs(down_bins[1:] - down_bins[:-1])
        dd = np.minimum(dd, N - dd)
        pair = ((dd <= _HEAD_DOWN_TOL)
                & (down_prom[:-1] >= _HEAD_DOWN_PROM)
                & (down_prom[1:] >= _HEAD_DOWN_PROM))
    trig = np.zeros(max(k - 1, 0), bool)
    for d in np.nonzero(pair)[0]:
        for j in (int(d) - 3, int(d) - 2, int(d) - 1):
            if 0 <= j < k - 1:
                trig[j] = True
    found: list[tuple[float, int, int]] = []
    for j in np.nonzero(trig)[0]:
        for sync in pairs:
            r = _confirm_head(x, int(j), peaks, N, sync)
            if r is not None and r[0] >= _HEAD_SCORE:
                found.append(r)
    kept: list[tuple[float, int, int]] = []
    for r in sorted(found, key=lambda t: -t[0]):
        if all(abs(r[1] - q[1]) > 4 * N for q in kept):
            kept.append(r)
    return sorted(kept, key=lambda t: t[1])


def _frame_head(iq: np.ndarray, coarse: int, N: int, os: int,
                sync_words: Iterable[int] = (SYNC_WORD,)) -> int | None:
    """Start of the first confirmed frame head after ``coarse``, in samples.

    The result is sync 1's first sample, good to a chip.  The search starts
    a symbol before ``coarse`` and reaches ``_HEAD_REACH`` symbols past it.
    Returns ``None`` when no frame head of an accepted sync byte clears the
    score.
    """
    sps = N * os
    lo = max(0, coarse - sps)
    hi = min(len(iq), coarse + (_HEAD_REACH + 5) * sps)
    n = (hi - lo) // os
    x = iq[lo:lo + n * os].reshape(n, os).mean(axis=1)
    for _, s, _ in _scan_heads(x, N, sync_words):
        if lo + s * os >= coarse:
            return lo + s * os
    return None


def _locate_sfd_joint(
    iq: np.ndarray, coarse: int, N: int, os: int,
    sync_words: Iterable[int] = (SYNC_WORD,),
) -> tuple[float, float, float, int]:
    """Locate the two SFD down-chirps: ``(sfd_sample, d, u, preamble_len)``.

    ``sfd_sample`` is the unrounded estimate; the caller applies the read pin
    and rounds once, so a sub-sample SFD fraction is not discarded here.
    A fixed coarse scan scores consecutive down-chirps by dechirp sharpness
    (~``_SFD_COARSE_DIV`` candidates per symbol, independent of ``N``); the
    residual sub-symbol offset aliases the dechirped bin with opposite sign for
    the up-chirp preamble (``u = cfo - off*N/sps``) and the down-chirp SFD
    (``d = cfo + off*N/sps``), so one dechirp of each solves both.

    The scan spans eight symbols around the end of the measured preamble run:
    two before it to six after.  The SFD sits two symbols past the run.
    When the run fails the quorum, it ends at the window's first frame head.
    ``preamble_len`` is counted back from the sync word on the SFD's own
    symbol grid, where each window holds one whole symbol.  It is 0 when no
    run is found.
    """
    sps = N * os
    up = upchirp(N, 0, os)
    end = _preamble_run_end(iq, coarse, N, os)
    if end is not None:
        run_end = coarse + end * sps
    else:
        head = _frame_head(iq, coarse, N, os, sync_words)
        if head is None:
            return float(coarse), 0.0, 0.0, 0
        run_end = head
    step = max(os, sps // _SFD_COARSE_DIV)
    lo = max(0, run_end - 2 * sps)
    hi = min(len(iq) - 2 * sps, run_end + 6 * sps)
    if lo >= hi:
        return float(coarse), 0.0, 0.0, 0
    best_s, best = lo, -1.0
    for s in range(lo, hi, step):
        v = _sfd_sharpness(iq, s, N, os, up)
        if best < 0.0 or v > best * (1.0 + _SFD_SHARP_TIE):
            best, best_s = v, s

    solved = _solve_sfd_at(iq, best_s, N, os, up, sync_words)
    if solved is None:
        return float(coarse), 0.0, 0.0, 0
    # Solve again from the first answer.  The solve is exact only for a
    # window that holds whole symbols.  The scan's pick can sit up to half a
    # symbol from the SFD.  There the dechirp peaks are biased, by most of a
    # chip at one sample per chip.  The first answer is close enough that
    # the second solve's windows hold whole symbols.
    again = _solve_sfd_at(iq, int(round(solved[0])), N, os, up, sync_words)
    sfd, d, u = again if again is not None else solved
    return sfd, d, u, _count_preamble(iq, int(round(sfd)), N, os)


# Up-chirp estimates within this many bins of a frame's own estimate agree
# with it.  A clean estimate is good to a small fraction of a bin; a chirp
# from another packet lands anywhere.
_UP_AGREE_BINS = 0.5


def _fold_bin(v: float, N: int) -> float:
    """A bin value folded to ``[-N/2, N/2)``."""
    return float(v - N * np.floor((v + N / 2) / N))


def _up_estimate(pre: list[float], sync: list[float], N: int,
                 pairs: set[tuple[int, int]]) -> tuple[float, int]:
    """The frame's up-chirp bin, from the largest agreeing group of chirps.

    ``pre`` holds the preamble chirps in time order, ending at the one just
    before the sync word.  The candidates are those chirps, and each sync
    chirp less each value an accepted sync byte gives it.  A louder packet
    over the preamble scatters its chirps; the frame's own chirps agree, so
    they form the largest group.  A sync value shared by many bytes counts
    once, so a wide sync set cannot outvote the preamble.

    The whole group chooses the frame, but not every member sets its value.
    The value is the median of the group's best tier present:

    1. Preamble chirps two or more symbols before the sync word, when at
       least two of them are in the group.  One alone may be a stray chirp
       from the covering packet.
    2. The chirp just before the sync word.  Adding it to tier 1 lost a
       net 2 of 1,000 paired trials at the SF7 10% PER point.
    3. The sync chirps.  On the integer grid these read up to 0.7 bins off
       the preamble at SF5 and one sample per chip; the solve re-reads them
       on the frame's fractional grid when they set the value.

    A packet covered up to its last preamble symbol keeps tiers 2 and 3.
    """
    cand = [(v, 0) for v in pre[:-1]] + [(v, 1) for v in pre[-1:]]
    for i, x in enumerate(sync):
        cand += [(_fold_bin(x - v, N), 2)
                 for v in sorted({p[i] for p in pairs})]
    seed, best, spread = 0.0, [], 0.0
    for v, _ in cand:
        # Unwrapped around the seed, so a group can straddle the fold.
        group = [(v + d, tier) for w, tier in cand
                 if abs(d := _fold_bin(w - v, N)) <= _UP_AGREE_BINS]
        # A frame's own chirps agree tightly; a stray chirp from another
        # packet lands anywhere in the window.  So a tie goes to the
        # tighter group.
        s = float(np.ptp([w for w, _ in group]))
        if len(group) > len(best) or (len(group) == len(best) and s < spread):
            seed, best, spread = v, group, s
    if not best:
        return seed, 3
    tiers = [[w for w, t in best if t == k] for k in range(3)]
    if len(tiers[0]) < 2:
        tiers[0] = []
    for k in range(3):
        if tiers[k]:
            return _fold_bin(float(np.median(tiers[k])), N), k
    return _fold_bin(float(np.median([w for w, _ in best])), N), 3


def _solve_sfd_at(iq: np.ndarray, s: int, N: int, os: int, up: np.ndarray,
                  sync_words: Iterable[int] = (SYNC_WORD,),
                  ) -> tuple[float, float, float] | None:
    """Joint solve from a scan point ``s``: ``(sfd_sample, d, u)``.

    One down-chirp dechirp at ``s`` and the frame's up-chirp estimate give
    the timing offset and the carrier.  The up-chirp estimate uses the
    seven preamble chirps before the sync word and the two sync chirps,
    keeping those that agree with the frame.  Returns ``None`` when no
    preamble up-chirp fits in the capture.
    """
    sps = N * os
    if s < 0 or s + sps > len(iq):
        return None
    d = _dechirp_zp(iq[s:s + sps], up)
    dn = np.conj(up)
    sync = s - 2 * sps
    pre = []
    for k in range(7, 0, -1):
        a = sync - k * sps
        if a < 0 or a + sps > len(iq):
            continue
        pre.append(_dechirp_zp(iq[a:a + sps], dn))
    if not pre:
        return None
    sync_est = [_dechirp_zp(iq[a:a + sps], dn) for a in (sync, sync + sps)
                if a >= 0 and a + sps <= len(iq)]
    pairs = {sync_bins(w, N) for w in sync_words}
    u, tier = _up_estimate(pre, sync_est, N, pairs)
    diff = d - u
    diff -= N * np.floor((diff + N / 2) / N)  # fold to [-N/2, N/2): 2*off*N/sps
    off = diff * sps / (2.0 * N)
    off = _resolve_half_symbol(iq, s, off, N, os, up)

    if tier >= 2 and len(sync_est) == 2:
        # The sync chirps' zero-padded peak is biased on the integer sample
        # grid: at the frame's fractional timing offset the frequency wrap
        # falls inside the window, by an amount that grows with the chirp's
        # value.  At SF5 and one sample per chip that is up to 0.7 bins.
        # Re-read them on the frame's fractional grid and solve again.
        sync_pos = s - 2 * sps
        for _ in range(2):
            aligned = []
            for k in range(2):
                v = _dechirp_zp_at(iq, sync_pos + k * sps + off, dn, sps)
                if v is None:
                    break
                aligned.append(v - off * N / sps)
            if len(aligned) != len(sync_est):
                break
            u2, tier2 = _up_estimate(pre, aligned, N, pairs)
            diff2 = d - u2
            diff2 -= N * np.floor((diff2 + N / 2) / N)
            off2 = diff2 * sps / (2.0 * N)
            if abs(u2 - u) < 1e-7 and abs(off2 - off) < 1e-7:
                u, off = u2, off2
                break
            u, off = u2, off2
            if tier2 < 2:
                break

    # The carrier follows the resolved offset: d = cfo + off*N/sps.
    d = u + 2.0 * off * N / sps
    return float(s) + float(off), float(d), u


def _sfd_sharpness(iq: np.ndarray, s: int, N: int, os: int,
                   up: np.ndarray) -> float:
    """The weaker sharpness of two down-chirp windows from ``s``.

    Returns -1 when the two windows do not fit in the capture.
    """
    sps = N * os
    if s < 0 or s + 2 * sps > len(iq):
        return -1.0
    return min(_sharp_fold(iq[s:s + sps], up, N, os),
               _sharp_fold(iq[s + sps:s + 2 * sps], up, N, os))


def _resolve_half_symbol(iq: np.ndarray, best_s: int, off: float, N: int,
                         os: int, up: np.ndarray) -> float:
    """Pick the SFD offset among the joint solve's half-symbol aliases.

    The solve reads the offset from a bin difference folded to one symbol.
    So the offset is known only to half a symbol.  The scan's pick can sit
    near a quarter symbol from the SFD, where the fold wraps.  The frame then
    lands half a symbol out, and the carrier half the bins off.

    Only the true SFD puts both down-chirps whole in their windows.  So the
    sharpest of the three is kept.  A tie keeps the solve's own answer.
    """
    sps = N * os
    best_off = off
    best = _sfd_sharpness(iq, int(round(best_s + off)), N, os, up)
    for alt in (off - sps / 2.0, off + sps / 2.0):
        v = _sfd_sharpness(iq, int(round(best_s + alt)), N, os, up)
        if v > best:
            best, best_off = v, alt
    return best_off


def _count_preamble(iq: np.ndarray, sfd: int, N: int, os: int) -> int:
    """Preamble up-chirps before the sync word, counted back from the SFD.

    The windows sit on the packet's own symbol grid, so each holds one whole
    symbol.  The symbol before the sync word sets the bin and the level.  A
    window must match the bin and reach a quarter of the level; the floor
    keeps silence, which dechirps to bin 0, from counting.  One miss is a
    flipped preamble symbol; two in a row are the end.
    """
    sps = N * os
    dc = np.conj(upchirp(N, symbol=0))
    sync = sfd - 2 * sps

    def peak_at(k: int) -> tuple[int, float] | None:
        a = sync - k * sps
        if a < 0:
            return None
        return _dechirp_fold(iq[a:a + sps], dc, N, os)

    first = peak_at(1)
    if first is None:
        return 0
    ref, level = first
    last, misses, k = 1, 0, 2
    while misses < 2:
        p = peak_at(k)
        if p is None:
            break
        b, mag = p
        if (min((b - ref) % N, (ref - b) % N) <= 1
                and mag >= _COUNT_PEAK_FRAC * level):
            last, misses = k, 0
        else:
            misses += 1
        k += 1
    return last


# A preamble symbol's dechirp peak is within a few dB of its neighbours'.
# The count stops at a window under a quarter of the last preamble symbol's
# peak, the same fraction the streaming detector uses for the coarse start.
_COUNT_PEAK_FRAC = 0.25


def _sfd_overhead(sf: int) -> float:
    """SFD-to-header distance in symbols: 2.25, plus 2 at SF5/6.

    SF5/6 carry two value-0 up-chirps between the SFD and the header (docs/lora-phy.md#frame).
    """
    return 4.25 if sf <= 6 else 2.25


@dataclass(frozen=True)
class FrameTiming:
    """One packet's measured frame, in samples of the decoded signal.

    ``preamble_start`` is the first preamble symbol and ``preamble_len`` the
    whole symbols before the sync word.  ``data_start`` is the first header
    symbol, unrounded.  ``cfo`` is the fractional carrier offset in bins,
    signed in ``[-N/2, N/2)``.  An unplaceable frame has ``preamble_len`` 0.
    """

    preamble_start: int
    preamble_len: int
    data_start: float
    cfo: float


def _frame_timing(
    iq: np.ndarray, coarse: int, N: int, os: int, sfd_overhead: float = 2.25,
    sync_words: Iterable[int] = (SYNC_WORD,),
) -> FrameTiming:
    """Measure the frame from the detection at ``coarse``.

    The data start is the unrounded SFD plus ``sfd_overhead`` symbols minus
    the read pin (``_pin_chips(os)``).  ``sfd_overhead`` spans the SFD and
    any fixed post-SFD chirps; the default keeps the SF7-12 geometry.
    ``sync_words`` are the accepted sync bytes; the carrier estimate keeps
    the chirps that agree with one of them.  The half-symbol alias is
    resolved from the header block, so the returned frame is the one the
    decoder and the clock prior both use.
    """
    sps = N * os
    sfd, d, u, pl = _locate_sfd_joint(iq, coarse, N, os, sync_words)
    preamble = int(round(sfd)) - (pl + 2) * sps
    data = sfd + sfd_overhead * sps - _pin_chips(os) * os
    cfo = 0.5 * (d + u)
    cfo -= N * np.floor((cfo + N / 2) / N)
    if pl == 0:
        return FrameTiming(preamble, pl, float(data), float(cfo))
    move = _best_alias(iq, data, sps // 2, N, os)
    if move:
        preamble += move
        data += move
        cfo -= move * N / sps
        cfo -= N * np.floor((cfo + N / 2) / N)
    return FrameTiming(preamble, pl, float(data), float(cfo))


def frame_timing(iq: np.ndarray, coarse: int, sf: int, bw: float, fs: float,
                 *, sync_words: Iterable[int] = (SYNC_WORD,)) -> FrameTiming:
    """Measure the frame at ``coarse`` in ``iq`` (at rate ``fs``).

    ``coarse`` is a sample index in ``iq``; ``sf``, ``bw`` and ``fs`` carry
    the PHY parameters in Hz.  Returns the same measured frame the decoder
    uses, with ``preamble_len`` 0 when the frame cannot be placed.
    """
    check_sf_bw(sf, bw)
    os_ = _oversampling(fs, bw)
    return _frame_timing(iq, coarse, 1 << sf, os_, _sfd_overhead(sf),
                         sync_words)


# ---------------------------------------------------------------------------
# Decimation for the capture rate
# ---------------------------------------------------------------------------

_AA_TAPS = 31  # anti-alias FIR length (odd, type-I linear phase)
_AA_STOPBAND_DB = 50  # target stopband attenuation


def _design_antialias(ntaps: int, fc: float) -> np.ndarray:
    """Kaiser-windowed sinc lowpass with cutoff ``fc`` cycles/input-sample.

    ``fc`` is the signal band edge (BW/2), not the decimated Nyquist.  A LoRa
    chirp fills its whole bandwidth, so a cutoff at the decimated Nyquist lets
    in-band-adjacent noise through to the chip fold; cutting at BW/2 rejects it
    and recovers the boxcar's band-edge droop.  The filter is still a valid
    anti-alias: BW/2 sits below the decimated Nyquist.
    """
    n = np.arange(ntaps) - (ntaps - 1) / 2.0
    h = np.sinc(2 * fc * n)
    As = _AA_STOPBAND_DB
    beta = 0.5842 * (As - 21) ** 0.4 + 0.07886 * (As - 21)
    h *= np.kaiser(ntaps, beta)
    h /= np.sum(h)
    return h


# Cache: keyed by (ntaps, cutoff).  Only a few combinations exist.
_aa_cache: dict[tuple[int, float], np.ndarray] = {}


def _get_antialias(fc: float) -> np.ndarray:
    """Return the cached anti-alias kernel for a given cutoff."""
    key = (_AA_TAPS, float(fc))
    if key not in _aa_cache:
        _aa_cache[key] = _design_antialias(_AA_TAPS, float(fc))
    return _aa_cache[key]


def _oversampling(fs: float, bw: float) -> int:
    """Whole samples per chip for a rate that must be a multiple of BW.

    Rounds rather than truncates: truncating 9.999996 to 9 misaligns every
    symbol window, so a rate 1 Hz below nominal decodes nothing.
    """
    ratio = fs / bw
    os_ = int(round(ratio))
    if os_ < 1 or abs(ratio - os_) > OS_TOLERANCE * os_:
        raise ValueError(
            f"sample rate {fs} Hz is not a whole multiple of BW {bw} Hz"
        )
    return os_


def _decimation_factor(fs: float, bw: float) -> int:
    """Integer decimation factor that keeps ``fs / bw`` an integer.

    The demod windows each symbol as ``N * os`` samples, so a fractional
    ratio misaligns every symbol.  Pick the largest integer factor toward
    ~8 samples/chip that still divides ``fs / bw`` exactly (captures are
    integer multiples of BW).
    """
    ratio = _oversampling(fs, bw)
    if ratio <= 8:
        return 1
    decim = ratio // 8
    while decim > 1 and ratio % decim != 0:
        decim -= 1
    return decim


def _bin_close(a: int, b: int, N: int, tol: int = 2) -> bool:
    """Circular bin distance within ``tol`` (the sync-word tolerance)."""
    d = abs(a - b)
    return d <= tol or d >= N - tol


def _sync_set(sync_words: Iterable[int]) -> tuple[int, ...]:
    """The accepted sync bytes, sorted and deduplicated.

    Raises:
        ValueError: if the set is empty or holds a value outside 0..255.
    """
    items = list(sync_words)
    for w in items:
        if isinstance(w, bool) or not isinstance(w, (int, np.integer)):
            raise ValueError(f"sync word must be a byte, got {w!r}")
        if not 0 <= int(w) <= 0xFF:
            raise ValueError("sync_words must be in 0..255")
    words = tuple(sorted({int(w) for w in items}))
    if not words:
        raise ValueError("sync_words must name at least one byte")
    return words


# A sync check with one read can be fooled when two near-equal packets
# overlap: the frame's tone and the interferer's split the peak, so the
# argmax picks the interferer.  A local peak within this fraction of the
# strongest bin still matches the sync chirp.
_SYNC_TIE_FRAC = 0.75


def _sync_chirp_matches(spec: np.ndarray, expected: int, N: int) -> bool:
    """True when a local peak near ``expected`` is close to the strongest bin.

    The search covers +/-2 bins, the sync tolerance.  A peak tied with a
    neighbour still counts; exact silence does not.
    """
    maxv = float(spec.max())
    if maxv <= 0.0:
        return False
    best = _SYNC_TIE_FRAC * maxv
    for d in (-2, -1, 0, 1, 2):
        k = (expected + d) % N
        if (float(spec[k]) >= best
                and spec[k] >= spec[(k - 1) % N]
                and spec[k] >= spec[(k + 1) % N]):
            return True
    return False


def _match_sync_spectra(specs: np.ndarray, N: int,
                        words: tuple[int, ...]) -> int | None:
    """The lowest accepted byte whose chirps match, tolerating a tied peak.

    ``specs`` holds the two sync chirps' magnitude spectra.  A direct bin
    match is tried first; a strong local peak at the sync bins covers a peak
    split between the frame and an overlapping packet.
    """
    if len(specs) < 2:
        return None
    b0 = int(specs[0].argmax())
    b1 = int(specs[1].argmax())
    for w in words:
        s0, s1 = sync_bins(w, N)
        if _bin_close(b0, s0, N) and _bin_close(b1, s1, N):
            return w
        if (_sync_chirp_matches(specs[0], s0, N)
                and _sync_chirp_matches(specs[1], s1, N)):
            return w
    return None


def _extract_specs_batch(
    pkt: np.ndarray, start: int, n_syms: int, sps: int, N: int, os: int,
    dc: np.ndarray,
) -> np.ndarray:
    """Magnitude spectra for ``n_syms`` consecutive symbols (vectorized)."""
    folded = _fold_symbols(pkt, start, n_syms, sps, N, os, dc)
    return np.abs(np.fft.fft(folded, axis=1))


def _extract_bins_batch(
    pkt: np.ndarray, start: int, n_syms: int, sps: int, N: int, os: int,
    dc: np.ndarray,
) -> np.ndarray:
    """Dechirp ``n_syms`` consecutive symbols starting at ``start`` (vectorized).

    Folds ``os`` samples/chip, multiplies by the chip-rate conjugate reference
    ``dc``, FFTs, and returns the argmax bin per symbol.
    """
    return _extract_specs_batch(pkt, start, n_syms, sps, N, os, dc).argmax(axis=1)


def extract_bins(iq: np.ndarray, start: int, count: int, sf: int, bw: float,
                 fs: float, *, dc: np.ndarray | None = None) -> np.ndarray:
    """Dechirp ``count`` symbols from ``start`` and return their peak bins.

    ``start`` is a sample index in ``iq`` at rate ``fs``; ``bw`` and ``fs``
    are in Hz.  ``dc`` overrides the default conjugate up-chirp reference
    (for example, a residual carrier offset).  Symbols past the end of
    ``iq`` are omitted.

    Raises:
        ValueError: if ``start`` is negative, or ``sf`` or ``bw`` are out of
            range.
    """
    check_sf_bw(sf, bw)
    if start < 0:
        raise ValueError(f"start must be a non-negative sample index, got {start!r}")
    N = 1 << sf
    os_ = _oversampling(fs, bw)
    if dc is None:
        dc = np.conj(upchirp(N, symbol=0))
    return _extract_bins_batch(iq, start, count, N * os_, N, os_, dc)


# Signal bins counted around the argmax when estimating SNR.  The dechirped
# symbol is a tone, but fractional timing and carrier residual split it over a
# few bins.  Five bins capture the tone; the remaining bins are the noise
# reference.
_SNR_SIGNAL_BINS = 5


def _estimate_snr_db(
    pkt: np.ndarray, start: int, n_syms: int, sps: int, N: int, os: int,
    dc: np.ndarray,
) -> float:
    """In-band SNR estimate from the dechirped symbol spectra.

    Each symbol's spectrum is a tone over a flat noise floor.  The sum over the
    tone's five-bin neighbourhood, minus the noise expected in those bins, over
    the per-bin noise power is the symbol SNR in units of N (the FFT length).
    The result is averaged in linear power and returned in dB; it saturates
    near 20 dB where the residual tone leakage sets the floor.
    """
    if N <= _SNR_SIGNAL_BINS:
        return 0.0
    spec = _extract_specs_batch(pkt, start, n_syms, sps, N, os, dc) ** 2
    if len(spec) == 0:
        return 0.0
    total = spec.sum(axis=1)
    idx = spec.argmax(axis=1)
    offsets = np.arange(-(_SNR_SIGNAL_BINS // 2), _SNR_SIGNAL_BINS // 2 + 1)
    bins = (idx[:, None] + offsets) % N
    signal = np.take_along_axis(spec, bins, axis=1).sum(axis=1)
    noise_bins = N - _SNR_SIGNAL_BINS
    noise_per_bin = (total - signal) / noise_bins
    est = ((signal - _SNR_SIGNAL_BINS * noise_per_bin)
           / np.maximum(noise_per_bin, 1e-30) / N)
    return float(10.0 * np.log10(np.mean(np.maximum(est, 0.0)) + 1e-30))


# ---------------------------------------------------------------------------
# Per-symbol carrier-drift tracker (D9)
# ---------------------------------------------------------------------------

# A linear carrier ramp leaves a growing residual after the one-shot preamble
# estimate.  The tail of a long LDRO packet can cross a payload-bin boundary,
# which the integer-bin decode cannot recover.  The tracker reads the residual
# slope from the dechirped symbols themselves and subtracts the integer bins it
# has crossed.  It runs only after the ordinary decode fails, so a clean packet
# pays nothing.
#
# The SX1261/2 datasheet allows 16/3 bins of drift with LDRO and 1/3 without.
# The bound below is 1.5x the LDRO allowance: a physical drift beyond the
# datasheet never needs tracking, so a larger apparent ramp is a false lock.
_TRACKER_MAX_BINS = 8.0
_TRACKER_MIN_SYMBOLS = 8
_TRACKER_RMS_MAX = 0.2
_TRACKER_SEG_MIN = 64


def _symbol_frac(
    folded: np.ndarray, N: int,
) -> np.ndarray:
    """Fractional residual (in bins) for each dechirped symbol.

    A drifting carrier places a phase step at the chirp wrap (chip ``N - bin``).
    Splitting each symbol at that wrap and fitting a line to each segment keeps
    the step out of the estimate.  The two segment slopes measure the same
    residual, so their length-weighted mean is the per-symbol value.  The
    absolute value may differ from the truth by an integer bin; only the change
    between symbols is used, so that ambiguity cancels in the tracker fit.
    """
    n = len(folded)
    k = np.arange(N)
    spec = np.abs(np.fft.fft(folded, axis=1))
    bins = spec.argmax(axis=1)
    frac = np.zeros(n)
    for i in range(n):
        y = folded[i] * np.exp(-2j * np.pi * bins[i] * k / N)
        wrap = (N - int(bins[i])) % N
        slopes: list[float] = []
        weights: list[float] = []
        for seg in (np.arange(0, wrap), np.arange(wrap, N)):
            if len(seg) < _TRACKER_SEG_MIN:
                continue
            seg = seg[8:-8]
            ph = np.unwrap(np.angle(y[seg]))
            x = seg - seg.mean()
            A = np.vstack([x, np.ones(len(seg))]).T
            coef, *_ = np.linalg.lstsq(A, ph, rcond=None)
            resid = ph - A @ coef
            keep = np.abs(resid - np.median(resid)) < 2.5 * np.std(resid)
            if keep.sum() > 32:
                coef, *_ = np.linalg.lstsq(A[keep], ph[keep], rcond=None)
            slopes.append(coef[0])
            weights.append(float(keep.sum()))
        frac[i] = (np.average(slopes, weights=weights) * N / (2.0 * np.pi)
                   if slopes else 0.0)
    return frac


def _track_corrections(frac: np.ndarray, max_bins: float) -> tuple[np.ndarray, bool]:
    """Integer bin correction per symbol from the fractional residual sequence.

    The fraction is measured relative to each symbol's argmax bin, so it can
    exceed half a bin when a chirp-wrap leak flips that bin early.  Each step
    between neighbouring symbols is folded to one bin before unwrapping, and
    the start anchors the ramp to the carrier residual rather than to zero.
    A robust line fit suppresses the per-symbol noise.  The correction is the
    integer gap between the fitted residual and the measured fraction.
    Returns ``(corr, ok)``; ``ok`` is false when the sequence does not look
    like a slow ramp, which keeps a noisy or carrier-only window on the
    ordinary decode path.
    """
    n = len(frac)
    if n < _TRACKER_MIN_SYMBOLS:
        return np.zeros(n, dtype=int), False
    deltas = (np.diff(frac) + 0.5) % 1.0 - 0.5
    anchor = frac[0] - np.round(frac[0])
    ramp = np.concatenate([[0.0], np.cumsum(deltas)]) + anchor
    t = np.arange(n, dtype=float)
    keep = np.ones(n, bool)
    for _ in range(2):
        if keep.sum() < _TRACKER_MIN_SYMBOLS:
            return np.zeros(n, dtype=int), False
        slope, intercept = np.polyfit(t[keep], ramp[keep], 1)
        resid = ramp - (slope * t + intercept)
        keep = np.abs(resid - np.median(resid[keep])) < 0.25
    if abs(slope) > max_bins / max(n - 1, 1):
        return np.zeros(n, dtype=int), False
    if np.sqrt(np.mean((ramp[keep] - (slope * t[keep] + intercept)) ** 2)) > _TRACKER_RMS_MAX:
        return np.zeros(n, dtype=int), False
    fitted = slope * t + intercept
    corr = np.round(fitted - frac).astype(int)
    drift = np.round(fitted) - np.round(fitted[0])
    if np.max(np.abs(drift)) > max_bins:
        return np.zeros(n, dtype=int), False
    return corr, True


# Sample-clock-offset (SFO) search, seeded by the carrier offset.
#
# The TX and RX run on independent clocks, so a long packet accumulates a
# linear timing drift.  A single fixed ``eps`` cannot track it, but the
# packet still decodes across a narrow *plateau* of ``eps`` around the true
# clock ratio (about 1 ppm wide at SF12/BW500, 255 B).
#
# One crystal drives both a radio's carrier and its sample clock.  So the
# carrier offset predicts the clock ratio: ``eps = -cfo_hz / rf_hz``.  The
# joint frame estimator measures the carrier to well under 0.1 ppm.
#
# D8 applies that ratio once, before re-acquisition: predict, resample the
# window, map the coarse, decode once.  A zero-offset retry covers a
# carrier-only detune.  At most two decode attempts per candidate.
MAX_DECODES = 2

# A prediction this close to zero is treated as exactly zero.  The zero
# point reads samples directly instead of interpolating, which is cheaper.
# A calibrated receiver sees offsets this small.  The bound is a tenth of
# the narrowest decode plateau (about +/-0.5 ppm), so it costs no margin.
CLOCK_SNAP = 5e-8

# A passive receiver never ACKs, so a false lock must not run an unbounded
# search or it starves its receive buffer.  Each candidate costs at most
# ``MAX_DECODES`` decodes, and the detector allows this many candidates per
# longest-packet air time.  Noise in one span cannot starve a later packet,
# and the total cost scales with the capture's air time.
MAX_PREAMBLE_CANDIDATES = 8


def _max_frame_symbols(sf: int) -> int:
    """Longest frame's header and payload symbols, with 16 symbols of slack."""
    return total_symbol_count(sf, 4, 255, True, ldro=True) + 16


def _resample(iq: np.ndarray, eps: float, shift: float = 0.0) -> np.ndarray:
    """Read ``iq`` at ``i * (1 + eps) + shift`` (linear interp).

    ``eps`` models a sample-clock offset: the transmitter and receiver run on
    independent clocks, so the received packet is stretched/compressed by
    ``1 + eps``.  ``shift`` moves every read by a fraction of a sample, to
    carry frame timing finer than the sample grid.  Length is preserved;
    output samples whose source time falls outside ``[0, len-1]`` are
    zero-filled rather than clamped (a clamped constant tail can forge a long
    run of identical symbols that resembles a preamble).  Linear interpolation
    is adequate: a fractional read at one sample per chip decodes the
    one-sample-per-chip captures, and the clock read has only ``sinc^2``
    droop <3% for ``os >= 5``.
    """
    if eps == 0.0 and shift == 0.0:
        return iq
    n = len(iq)
    idx = np.arange(n, dtype=np.float64)
    tn = idx * (1.0 + eps) + shift
    valid = (tn >= 0.0) & (tn <= n - 1)
    out = np.zeros(n, dtype=np.complex64)
    src = tn[valid]
    i0 = np.floor(src).astype(np.intp)
    frac = (src - i0).astype(np.float32)
    i1 = np.minimum(i0 + 1, n - 1)
    out[valid] = iq[i0] * (1.0 - frac) + iq[i1] * frac
    return out


def _check_rf_hz(rf_hz: float) -> None:
    """Reject a carrier frequency that cannot be physical.

    A receiver always knows its tuned frequency.  There is no "unknown" value.
    """
    try:
        ok = bool(np.isfinite(rf_hz)) and float(rf_hz) > 0.0
    except TypeError:
        ok = False
    if not ok:
        raise ValueError(f"rf_hz must be a finite positive frequency, got {rf_hz!r}")


@dataclass(frozen=True)
class _DecodedFrame:
    """One candidate's decoded frame, in samples of the signal it was read from.

    The data start is the first header symbol's boundary and the end is one
    past the last payload symbol.  The carrier offset is the one the frame
    was measured at.  The decode driver maps these into the caller's
    coordinates and builds the public :class:`Packet`.
    """

    payload: bytes
    cr: int
    has_crc: bool
    crc_ok: bool | None
    ldro: bool
    sync_word: int
    preamble_len: int
    data_start: float
    end: float
    cfo_hz: float
    snr_db: float
    tracked: bool
    drift_bins: int | None


@dataclass(frozen=True)
class Packet:
    """A decoded packet in input-sample coordinates; frequencies are in Hz."""

    payload: bytes
    sf: int
    bw: float
    cr: int
    has_crc: bool
    crc_ok: bool | None
    ldro: bool
    sync_word: int
    preamble_len: int
    data_start: int
    end: int
    freq_offset_hz: float
    snr_db: float
    rssi_db: float
    sfo_eps: float
    tracked: bool
    drift_bins: int | None


def demodulate(
    iq: np.ndarray,
    sf: int,
    bw: float,
    *,
    fs: float,
    rf_hz: float,
    allow_crc_off: bool = False,
    sync_words: Iterable[int] = (SYNC_WORD,),
) -> list[Packet]:
    """Demodulate LoRa packet(s) from IQ samples.

    Detects candidate windows, decodes every detection with at most two
    attempts: the sample-clock ratio predicted from that window's carrier
    offset, then a zero-offset retry.  One crystal drives both the LO and the
    ADC, so the measured carrier offset predicts the clock ratio (``rf_hz``
    converts it to a ratio).  The retry covers a carrier-only detune, which
    predicts a clock offset that is not there (D8).

    Two decodes whose ends lie within one symbol are the same packet found
    twice; the first is kept.  Results come back in time order.

    There is no per-hypothesis ppm ladder and no vote quorum.  The joint
    estimator supplies the fractional carrier correction; the decode path
    carries no residual-CFO, timing or rotation grid (D7).

    The failure path is bounded by the detector's candidate cap per longest
    packet of air time.  A passive receiver never ACKs, so an unbounded miss
    would starve its receive buffer.

    Args:
        iq: complex64 IQ array.
        sf: spreading factor (5-12).
        bw: bandwidth in Hz (125000, 250000 or 500000).
        fs: sample rate of IQ data, in Hz.
        rf_hz: RF carrier frequency the capture was tuned to, in Hz.  It
            relates the measured carrier offset to the clock offset.  Must be
            finite and positive.
        allow_crc_off: accept a frame whose explicit header says the payload
            CRC is absent.  Such a frame is unverified: ``has_crc`` is false
            and ``crc_ok`` is None.  Default rejects it, because the payload
            CRC is the final guard against a false packet (D10).
        sync_words: the sync bytes to accept.  The default is the private
            0x12.  All 256 bytes accept any sync word.  Each extra byte is
            one more chance for noise to pass the sync check.

    Returns:
        list of :class:`Packet`, in time order.  ``crc_ok`` is None for an
        accepted CRC-off frame.  ``freq_offset_hz`` and ``bw`` are in Hz;
        ``data_start`` and ``end`` are input-sample indices.

    Raises:
        ValueError: if ``rf_hz`` is not finite and positive, ``sf`` or ``bw``
            are out of range, or the sample rate is not a multiple of ``bw``.
    """
    _check_rf_hz(rf_hz)
    check_sf_bw(sf, bw)
    words = _sync_set(sync_words)
    sps = (1 << sf) * (fs / bw)
    results: list[Packet] = []
    for detection in detect(iq, sf, bw, fs=fs, sync_words=words):
        packet = decode_window(iq, detection, sf, bw, fs=fs, rf_hz=rf_hz,
                               allow_crc_off=allow_crc_off, sync_words=words)
        if packet is None:
            continue
        if any(abs(packet.end - kept.end) <= sps for kept in results):
            continue
        results.append(packet)
    return results


# ---------------------------------------------------------------------------
# Detector / decoder split (D6)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Detection:
    """A preamble candidate window emitted by :func:`detect`.

    Coordinates are in the input IQ sample domain (pre-decimation).  The window
    spans from a safety margin before the coarse lock to the longest packet the
    SF can carry, so its size is independent of the actual payload length.
    """

    window_start: int
    window_end: int
    coarse: int
    cfo_bin: int


def decimate(iq: np.ndarray, fs: float, bw: float
             ) -> tuple[np.ndarray, float, int]:
    """Band-limit to the signal edge, then decimate toward ``os = 8``.

    ``fs`` and ``bw`` are in Hz.  The low-pass runs at every rate, decimated
    or not.  It is the decoder's front end, not only an anti-alias guard:
    noise between BW/2 and the sample-rate Nyquist otherwise reaches the chip
    fold.  Without it BW250 and BW500 trailed BW125 by 0.4-1.3 dB
    (``docs/performance.md``).

    Returns ``(decimated_iq, fs_decimated, factor)``.  The factor is the
    largest integer that divides ``fs / bw`` and brings the rate toward
    ``8 * bw``; the resulting rate is ``fs / factor``, which may stay above
    that target.
    """
    decim = _decimation_factor(fs, bw)
    os_in = _oversampling(fs, bw)
    # At one sample per chip the band edge is Nyquist: the kernel is an
    # identity, so skip it.
    if len(iq) == 0 or os_in == 1:
        return iq[::decim].copy() if decim > 1 else iq, fs / decim, decim
    h = _get_antialias(1.0 / (2 * os_in))
    filtered = np.convolve(iq, h, mode='same')
    if decim > 1:
        return filtered[::decim].copy(), fs / decim, decim
    return filtered, fs, 1


def _detect_decimated(
    iq: np.ndarray, sf: int, os: int,
    sync_words: Iterable[int] = (SYNC_WORD,),
) -> tuple[list[tuple[int, int]], int]:
    """Preamble and frame-head candidates on an already-decimated signal.

    Returns ``(candidates, N)`` where ``candidates`` is a list of
    ``(coarse_sample, cfo_bin)`` in time order, capped at
    ``MAX_PREAMBLE_CANDIDATES`` per longest-packet air time.  No FEC and no
    symbol extraction: this is the payload-independent detector primitive
    (D6).

    A preamble that holds the quorum gives a candidate at its start.  A
    confirmed frame head gives one a symbol before its sync word, unless a
    preamble run ends within ``_HEAD_DEDUP`` symbols of that sync word.
    That run is the same packet's, so it already has its candidate.
    """
    N = 1 << sf
    sps = N * os
    runs, peaks = _preamble_runs(iq, N, os)
    cands = [(s, c) for s, c, _ in runs]
    n = len(peaks) * N
    x = iq[:n * os].reshape(n, os).mean(axis=1)
    for _, s, c in _scan_heads(x, N, sync_words, peaks):
        sync1 = s * os
        if any(abs(sync1 - end) <= _HEAD_DEDUP * sps for _, _, end in runs):
            continue
        cands.append((max(0, sync1 - sps), c))
    cands.sort()
    window = _max_frame_symbols(sf) * sps
    kept: list[tuple[int, int]] = []
    counts: dict[int, int] = {}
    for cand in cands:
        span = cand[0] // window
        n_kept = counts.get(span, 0)
        if n_kept >= MAX_PREAMBLE_CANDIDATES:
            continue
        counts[span] = n_kept + 1
        kept.append(cand)
    return kept, N


def detect(
    iq: np.ndarray,
    sf: int,
    bw: float,
    *,
    fs: float,
    sync_words: Iterable[int] = (SYNC_WORD,),
) -> list[Detection]:
    """Detect preamble candidate windows — the payload-independent detector.

    Runs the coarse preamble search over the whole capture and emits one
    :class:`Detection` per lock.  A packet whose preamble another packet
    covers is found by its frame head instead: its sync chirps and SFD.
    Cost is independent of payload length and of the decoder's search
    width: no FEC, no header decode, no symbol extraction.

    Args:
        iq: complex64 IQ array.
        sf: spreading factor (5-12).
        bw: bandwidth in Hz (125000, 250000 or 500000).
        fs: sample rate of IQ data, in Hz.
        sync_words: the sync bytes whose frame heads to look for, as for
            :func:`demodulate`.

    Returns:
        list of :class:`Detection` windows (may be empty).
    """
    check_sf_bw(sf, bw)
    words = _sync_set(sync_words)
    det_iq, fs_dec, decim = decimate(iq, fs, bw)
    os = _oversampling(fs_dec, bw)
    preambles, N = _detect_decimated(det_iq, sf, os, words)
    sps = N * os
    # Window length is a fixed SF bound, not the measured packet length.
    max_syms = _max_frame_symbols(sf)
    detections: list[Detection] = []
    for coarse_d, cfo_bin in preambles:
        start_d = max(0, coarse_d - 8 * sps)
        end_d = min(len(det_iq), coarse_d + (max_syms + 32) * sps)
        detections.append(
            Detection(
                window_start=start_d * decim,
                window_end=min(len(iq), end_d * decim),
                coarse=coarse_d * decim,
                cfo_bin=cfo_bin,
            )
        )
    return detections


def _frame_placeable(frame: FrameTiming, n_samples: int) -> bool:
    """Whether a measured frame's data start lies inside its signal.

    A frame the estimator could not place, or one whose data start falls
    before its preamble or past the signal, is not placeable.
    """
    return (frame.preamble_len != 0 and 0 <= frame.preamble_start
            < frame.data_start < n_samples)


def clock_prior(frame: FrameTiming, sf: int, bw: float, rf_hz: float) -> float:
    """The sample-clock ratio that a measured frame's carrier offset predicts.

    One crystal drives a radio's carrier and its sample clock, so a carrier
    offset between the transmitter and the receiver comes with a clock
    offset of the same fraction.  The decoder resamples a window by this
    ratio before decoding it.  The result is 0.0 for a frame that could not
    be placed, and for an offset small enough to read as zero.

    Args:
        frame: a frame from :func:`frame_timing`.
        sf: spreading factor (5-12).
        bw: bandwidth in Hz.
        rf_hz: RF carrier frequency the signal was tuned to, in Hz.  Must be
            finite and positive.

    Raises:
        ValueError: if ``rf_hz`` is not finite and positive, or ``sf`` or
            ``bw`` are out of range.
    """
    _check_rf_hz(rf_hz)
    check_sf_bw(sf, bw)
    if frame.preamble_len == 0:
        return 0.0
    eps = -frame.cfo * bw / (1 << sf) / rf_hz
    return 0.0 if abs(eps) < CLOCK_SNAP else eps


def _map_coarse(coarse: int, eps: float) -> int:
    """Map a source index into a window resampled by ``(1 + eps)``.

    ``_resample`` reads source index ``i * (1 + eps)``, so source index ``s``
    lands at ``s / (1 + eps)``.
    """
    return int(round(coarse / (1.0 + eps)))


def decode_window(
    iq: np.ndarray,
    detection: Detection,
    sf: int,
    bw: float,
    *,
    fs: float,
    rf_hz: float,
    allow_crc_off: bool = False,
    sync_words: Iterable[int] = (SYNC_WORD,),
) -> Packet | None:
    """Decode one :class:`Detection` window.

    Predicts the sample-clock ratio once from the window's carrier offset,
    resamples the window by it, maps the coarse lock, and decodes once at zero
    residual.  On failure it retries at zero offset, which covers a
    carrier-only detune.  At most two decode attempts per candidate; no clock
    ladder and no vote.

    Args:
        iq: complex64 IQ array the detection was computed from.
        detection: a window from :func:`detect`.
        sf: spreading factor (5-12).
        bw: bandwidth in Hz.
        fs: sample rate of IQ data, in Hz.
        rf_hz: RF carrier frequency the capture was tuned to, in Hz.  It
            relates the measured carrier offset to the clock offset.  Must be
            finite and positive.
        allow_crc_off: accept a header that declares the payload CRC absent
            (D10).  Default rejects it.
        sync_words: the sync bytes to accept, as for :func:`demodulate`.

    The preamble may be any length: the decoder measures it (D11).

    Returns:
        the :class:`Packet`, or ``None`` if the window does not decode.
        ``data_start`` and ``end`` are sample indices of ``iq``: the first
        header symbol and one past the last payload symbol.

    Raises:
        ValueError: if ``rf_hz`` is not a finite positive number, ``sf`` or
            ``bw`` are out of range, or ``sync_words`` is empty or holds a
            value outside 0..255.
    """
    _check_rf_hz(rf_hz)
    check_sf_bw(sf, bw)
    words = _sync_set(sync_words)
    if detection.coarse < detection.window_start:
        return None
    if detection.coarse >= detection.window_end:
        return None
    window = iq[detection.window_start:detection.window_end]
    det_iq, fs_dec, decim = decimate(window, fs, bw)
    os = _oversampling(fs_dec, bw)
    N = 1 << sf
    coarse_d = (detection.coarse - detection.window_start) // decim
    if coarse_d >= len(det_iq):
        return None
    frame = _frame_timing(det_iq, coarse_d, N, os, _sfd_overhead(sf), words)
    eps = clock_prior(frame, sf, bw, rf_hz) if _frame_placeable(frame, len(det_iq)) else 0.0

    if eps != 0.0:
        coarse_r = _map_coarse(coarse_d, eps)
        iq_r = _resample(det_iq, eps)
        if 0 <= coarse_r < len(iq_r):
            decoded = _decode_candidate(
                iq_r, coarse_r, N, os, sf, bw, fs_dec,
                allow_crc_off=allow_crc_off, allow_tracker=False,
                sync_words=words,
            )
            if decoded is not None:
                return _make_packet(decoded, sf, bw, eps=eps, decim=decim,
                                    window_start=detection.window_start, iq=iq)

    # The tracker runs on the zero-offset attempt only.  That keeps a shredded
    # frame at six CRC tests (two attempts, two LDRO models, plus one tracked
    # pass) instead of eight, under the 1e-4 false-accept target (D8/D10).
    decoded = _decode_candidate(
        det_iq, coarse_d, N, os, sf, bw, fs_dec,
        allow_crc_off=allow_crc_off, allow_tracker=True,
        sync_words=words, frame=frame,
    )
    if decoded is None:
        return None
    return _make_packet(decoded, sf, bw, eps=0.0, decim=decim,
                        window_start=detection.window_start, iq=iq)


def _make_packet(frame: _DecodedFrame, sf: int, bw: float, *, eps: float,
                 decim: int, window_start: int, iq: np.ndarray) -> Packet:
    """Build the packet in input-sample coordinates from a decoded window.

    The window was decimated by ``decim`` and resampled by the clock ratio
    ``eps``, so its sample positions scale by both.  The carrier was measured
    on the resampled timebase, so it scales back by the same ratio.
    """
    scale = (1.0 + eps) * decim
    data_start = window_start + int(round(frame.data_start * scale))
    end = window_start + int(round(frame.end * scale))
    return Packet(
        payload=frame.payload,
        sf=sf,
        bw=bw,
        cr=frame.cr,
        has_crc=frame.has_crc,
        crc_ok=frame.crc_ok,
        ldro=frame.ldro,
        sync_word=frame.sync_word,
        preamble_len=frame.preamble_len,
        data_start=data_start,
        end=end,
        freq_offset_hz=frame.cfo_hz / (1.0 + eps),
        snr_db=frame.snr_db,
        rssi_db=_rssi_db(iq, data_start, end),
        sfo_eps=eps,
        tracked=frame.tracked,
        drift_bins=frame.drift_bins,
    )


def _rssi_db(iq: np.ndarray, start: int, end: int) -> float:
    """Mean input power over ``[start, end)`` in dB.

    The reference is 1.0 sample amplitude (0 dB), so the caller's sample
    scaling sets the offset: subtract the full-scale value for dBFS, or add a
    gain calibration for dBm.
    """
    n = len(iq)
    lo = max(0, min(n, start))
    hi = max(lo, min(n, end))
    p = 0.0
    if hi > lo:
        seg = iq[lo:hi]
        p = float(np.mean(seg.real.astype(np.float64) ** 2
                          + seg.imag.astype(np.float64) ** 2))
    return float(10.0 * np.log10(p + 1e-30))


def _ldro_models(sf: int, bw: float) -> list[bool]:
    """Order the LDRO hypotheses by the SX1262's (sf, BW) rule (D10).

    The predicted model is tried first.  The other stays as a fallback for a
    transmitter that does not follow the SX1262 rule.  Trying the wrong model
    first spends a CRC test on every clean LDRO packet and can accept a
    wrong-model collision before the correct decode.
    """
    if sf < 11:
        return [False]
    predicted = has_ldro(sf, bw)
    return [predicted, not predicted]


def _decode_candidate(
    iq: np.ndarray,
    coarse: int,
    N: int,
    os: int,
    sf: int,
    bw: float,
    fs: float,
    *,
    allow_crc_off: bool = False,
    allow_tracker: bool = True,
    sync_words: tuple[int, ...] = (SYNC_WORD,),
    frame: FrameTiming | None = None,
) -> _DecodedFrame | None:
    """Decode one preamble candidate on a decimated signal.

    Joint fractional-CFO/timing estimate plus symbol decode for the one
    candidate; no ladder and no vote.  Returns a :class:`_DecodedFrame` in the
    supplied signal's sample coordinates, or ``None``.

    A frame is accepted on a passing CRC.  A header that declares no CRC is
    accepted only when ``allow_crc_off`` is set; ``crc_ok`` is then None
    (D10).

    ``allow_tracker`` enables the per-symbol drift retry.  The caller sets it
    on the zero-offset attempt only, so a corrupted frame costs one extra CRC
    pass rather than two.
    """
    sps = N * os

    ft = frame
    if ft is None:
        ft = _frame_timing(iq, coarse, N, os, _sfd_overhead(sf), sync_words)
    preamble_len = ft.preamble_len
    preamble_start = ft.preamble_start
    data_exact = ft.data_start
    data_start = int(round(data_exact))
    if not _frame_placeable(ft, len(iq)):
        return None

    # Time-domain CFO correction using the sub-bin preamble estimate.
    freq_offset = ft.cfo * bw / N
    # The header (which carries the payload length) is decoded only after this
    # window is built, so bound it with the longest packet this SF can carry:
    # CR4, 255 B, CRC.  LDRO always yields more symbols than the non-LDRO model,
    # so evaluating with ldro=True is a safe upper bound for either.  (+16
    # symbols of slack for the header offset.)
    max_syms = _max_frame_symbols(sf)
    pkt_len_est = data_start - preamble_start + max_syms * sps
    pkt_end = min(preamble_start + pkt_len_est, len(iq))
    t = np.arange(preamble_start, pkt_end) / fs
    # Carry the data start's fraction of a sample into the reads (D7).  The
    # carrier correction runs on the same grid as the shifted read.
    baseband = _resample(iq[preamble_start:pkt_end],
                         0.0, data_exact - data_start).copy()
    baseband *= np.exp(-2j * np.pi * freq_offset * t).astype(np.complex64)
    data_rel = data_start - preamble_start
    n_pkt = len(baseband)

    models = _ldro_models(sf, bw)
    dc0 = np.conj(upchirp(N, symbol=0))

    # The two sync chirps follow the preamble.  After the carrier correction
    # they dechirp to the sync byte's bins.  A byte outside the accepted set
    # is a wrong frame.
    sspec = _extract_specs_batch(baseband, preamble_len * sps, 2, sps, N, os, dc0)
    if len(sspec) < 2:
        return None
    sync_word = _match_sync_spectra(sspec, N, sync_words)
    if sync_word is None:
        return None

    hbins = _extract_bins_batch(baseband, data_rel, 8, sps, N, os, dc0)
    if len(hbins) < 8:
        return None
    hdr = _decode_header(hbins.tolist(), sf)
    if hdr is None:
        return None

    pl, cr, has_crc = hdr["payload_len"], hdr["cr"], hdr["has_crc"]

    # The two LDRO models need different total symbol counts (LDRO always
    # more).  Extract the larger window once and slice per model instead of
    # dechirping the data region twice.  The count is total (header + payload),
    # so the payload symbols are all_bins[8:n_total]; adding 8 again over-reads
    # the packet.
    n_total_min = min(
        total_symbol_count(sf, cr, pl, has_crc, ldro=m)
        for m in models
    )
    n_total_max = max(
        total_symbol_count(sf, cr, pl, has_crc, ldro=m)
        for m in models
    )
    all_bins = _extract_bins_batch(baseband, data_rel, n_total_max, sps, N, os, dc0)
    if len(all_bins) < n_total_min:
        return None

    def try_models(bins: np.ndarray, corr: np.ndarray | None) -> _DecodedFrame | None:
        for ldro in models:
            n_total = total_symbol_count(sf, cr, pl, has_crc, ldro=ldro)
            if len(bins) < n_total:
                continue
            result = decode_symbol_bins(list(bins[:n_total]), sf, ldro=ldro)
            if result is None:
                continue
            if result.get("crc_ok") or (not has_crc and allow_crc_off):
                # The symbol boundary, not the read position: the read sits
                # the fold's phase centre early.
                boundary = data_exact + (os - 1) / 2.0
                return _DecodedFrame(
                    payload=result["payload"],
                    cr=cr,
                    has_crc=has_crc,
                    crc_ok=bool(result.get("crc_ok")) if has_crc else None,
                    ldro=ldro,
                    sync_word=sync_word,
                    preamble_len=preamble_len,
                    data_start=boundary,
                    end=boundary + n_total * sps,
                    cfo_hz=freq_offset,
                    snr_db=_estimate_snr_db(
                        baseband, data_rel, n_total, sps, N, os, dc0),
                    tracked=corr is not None,
                    drift_bins=int(corr[n_total - 1]) if corr is not None else None,
                )
        return None

    best_result = try_models(all_bins, None)
    # The ordinary decode runs first.  A drifting carrier that crossed
    # a payload-bin boundary fails CRC there; the tracker then reads
    # the residual slope and retries the payload with the payload bins
    # corrected.  Only the zero-residual production path tracks.
    if best_result is None and allow_tracker and sf >= 11:
        avail = (n_pkt - data_rel) // sps
        n_trk = min(n_total_max, avail)
        if n_trk >= n_total_min:
            folded = _fold_symbols(baseband, data_rel, n_trk, sps, N, os, dc0)
            frac = _symbol_frac(folded, N)
            corr, ok = _track_corrections(frac, _TRACKER_MAX_BINS)
            n_corr = min(n_total_max, n_trk)
            if ok and np.any(corr[8:n_corr]):
                corrected = all_bins.copy()
                end = min(len(corrected), len(corr))
                corrected[8:end] = (corrected[8:end] - corr[8:end]) % N
                best_result = try_models(corrected, corr)

    return best_result
