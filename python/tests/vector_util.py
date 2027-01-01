"""Shared helpers for golden-vector tests.

The capture directory is resolved relative to this file, so tests run from
any cwd (the previous cwd-relative glob in test_vectors.py was a footgun).
"""

import os
from collections import Counter

import numpy as np

from liblora.acquire import (
    _decimation_factor,
    _preamble_runs,
    _resample,
    demodulate,
    extract_bins,
    frame_timing,
)
from liblora.io import load_vector
from liblora.common import has_ldro, total_symbol_count, upchirp
from liblora.demod import _decode_header
from liblora.mod import encode_symbols, preamble_length

CAPTURES = os.path.join(os.path.dirname(__file__), "..", "..", "captures", "passing")

MISSING_CAPTURES = """golden capture IQ files are absent: {path}

The 204 .iq files are ~4 GB of release assets, not tracked in git. Fetch them
with scripts/fetch_captures.py (verified against captures/MANIFEST.sha256):

    python scripts/fetch_captures.py --short   # 32 B and len 1/2 only
    python scripts/fetch_captures.py           # all 204 vectors
"""

# Small integer residual-CFO grid (bins); the bulk of the CFO is removed
# by the fractional preamble estimate.
_CFO_RESIDUALS = (0, 1, -1, 2, -2)


def require_captures() -> list[str]:
    """Return the sorted golden vector paths, or raise if none are present.

    An empty capture directory would make the vector gates parametrize over
    nothing, which pytest reports as success.  A gate that silently disappears
    is worse than no gate, so absence is an error here — the same rule the
    hardware interop tests follow.
    """
    import glob

    vectors = sorted(glob.glob(os.path.join(CAPTURES, "*.iq")))
    if not vectors:
        raise RuntimeError(MISSING_CAPTURES.format(path=CAPTURES))
    return vectors


def vector_path(name: str) -> str:
    """Absolute path to a golden vector given its bare name (no extension)."""
    path = os.path.join(CAPTURES, name + ".iq")
    if not os.path.exists(path):
        raise FileNotFoundError(MISSING_CAPTURES.format(path=path))
    return path


def _peak_mean(pkt: np.ndarray, start: int, n: int, sps: int, N: int, os_: int,
               dc: np.ndarray, nmax: int = 24) -> float:
    vals = []
    for i in range(min(nmax, n)):
        pos = start + i * sps
        if pos + sps > len(pkt):
            break
        folded = pkt[pos:pos + sps].reshape(N, os_).mean(axis=1)
        spec = np.abs(np.fft.fft(folded * dc))
        mean = float(spec.mean())
        if mean > 0:
            vals.append(float(spec.max()) / mean)
    return float(np.mean(vals)) if vals else 0.0


def _residual_shift(bins: np.ndarray, expected: np.ndarray, cr: int,
                    N: int) -> int:
    """Global integer residual-CFO shift from header + first payload block."""
    n = min(len(bins), len(expected))
    probe = min(n, 8 + cr + 4)
    diffs = [(int(bins[i]) - int(expected[i])) % N for i in range(probe)]
    return Counter(diffs).most_common(1)[0][0]


def symbol_mismatch_indices(bins: np.ndarray, expected: np.ndarray, sf: int,
                            cr: int, ldro: bool, N: int) -> list[int]:
    """Indices where capture and expected symbols differ.

    A global integer residual-CFO shift is estimated from the header plus the
    first payload block, then applied; the SF7-12 reduced-rate header (and
    LDRO payload) is compared on its ``sf - 2`` data bits (``// 4``).  SF5/6
    headers are full rate, so every symbol is compared on all ``sf`` bits.
    The comparison is exact: a one-bin difference is a Gray error the FEC
    could otherwise hide.  Indices are into the header + payload stream.
    """
    n = min(len(bins), len(expected))
    if n == 0:
        return []
    shift = _residual_shift(bins[:n], expected[:n], cr, N)
    eff = sf - 2
    bad = []
    for i in range(n):
        a = (int(bins[i]) - shift) % N
        if sf > 6 and (i < 8 or ldro):
            M = 1 << eff
            a, b = (a // 4) % M, (int(expected[i]) // 4) % M
        else:
            M, b = N, int(expected[i])
        if a != b:
            bad.append(i)
    return bad


def capture_symbols(iq_path: str, eps: float | None = None
                    ) -> tuple[np.ndarray, dict]:
    """Raw dechirped symbol values from a capture, aligned to the data start.

    Uses the decoder's preamble/CFO/timing alignment but **no FEC**: the
    returned integers are the per-symbol FFT argmax for the whole packet
    (header + payload).  Comparing them against
    :func:`liblora.mod.encode_symbols` puts the capture directly in the
    assertion path, with no error-correcting code to absorb a discrepancy.

    The alignment (fractional CFO, residual integer CFO, sample timing) is
    data-aided: the candidate that best matches the known symbol stream on a
    header-plus-first-block probe is chosen.  Only alignment is data-aided;
    the returned symbols are the raw capture values.  ``eps`` is the
    sample-clock offset (the decoder's ``sfo_eps``); long/high-SF packets
    accumulate a linear drift that must be removed before the symbols line up.
    """
    iq, meta = load_vector(iq_path)
    sf = int(meta["sf"])
    bw = float(meta["bw_khz"]) * 1000.0
    fs = float(meta["sample_rate_hz"])
    if eps:
        iq = _resample(iq, eps)
    decim = _decimation_factor(fs, bw)
    if decim > 1:
        iq = iq[::decim].copy()
        fs /= decim
    N = 1 << sf
    os_ = int(fs / bw)
    sps = N * os_

    runs, _ = _preamble_runs(iq, N, os_)
    if not runs:
        return np.empty(0, dtype=int), meta
    ft = frame_timing(iq, runs[0][0], sf, bw, fs)
    if ft.preamble_len == 0:
        return np.empty(0, dtype=int), meta
    ps = ft.preamble_start
    ds = int(round(ft.data_start))
    cfo_frac = ft.cfo
    ds_rel = ds - ps

    pl = int(meta["payload_len"])
    cr = int(meta["cr"])
    ldro = has_ldro(sf, bw)
    n_syms = total_symbol_count(sf, cr, pl, True, ldro=ldro)
    expected = encode_symbols(bytes.fromhex(meta["payload_hex"]),
                              sf, bw, cr=cr)
    probe_n = min(n_syms, 8 + cr + 4)

    pkt_end = min(ps + ds_rel + (n_syms + 4) * sps, len(iq))
    if pkt_end <= ds:
        return np.empty(0, dtype=int), meta
    t = np.arange(ps, pkt_end) / fs
    pkt = iq[ps:pkt_end].copy()
    pkt *= np.exp(-2j * np.pi * (cfo_frac * bw / N) * t).astype(np.complex64)

    best = None
    for cfo_res in _CFO_RESIDUALS:
        dc = np.conj(upchirp(N, symbol=cfo_res % N))
        for ds_off in range(-4 * os_, 4 * os_ + 1):
            start = ds_rel + ds_off
            if start < 0:
                continue
            avail = (len(pkt) - start) // sps
            if avail < 8:
                continue
            probe = extract_bins(pkt, start, min(probe_n, avail), sf, bw,
                                 fs, dc=dc)
            hdr = _decode_header(probe[:8].tolist(), sf)
            if not (hdr and hdr["payload_len"] == pl and hdr["cr"] == cr):
                continue
            mism = len(symbol_mismatch_indices(
                probe, expected[:len(probe)], sf, cr, ldro, N))
            score = _peak_mean(pkt, start, min(probe_n, avail), sps, N, os_, dc)
            cand = (mism, -score, cfo_res, ds_off)
            if best is None or cand < best:
                best = cand
    if best is None:
        return np.empty(0, dtype=int), meta
    _, _, cfo_res, ds_off = best
    dc = np.conj(upchirp(N, symbol=cfo_res % N))
    start = ds_rel + ds_off
    n = min(n_syms, (len(pkt) - start) // sps)
    return extract_bins(pkt, start, n, sf, bw, fs, dc=dc), meta


def decode_vector(iq_path: str) -> dict:
    """Decode one vector and compare its payload/CRC against the sidecar."""
    iq, meta = load_vector(iq_path)
    results = demodulate(
        iq, sf=meta["sf"], bw=meta["bw_khz"] * 1000,
        fs=meta["sample_rate_hz"], rf_hz=meta["freq_hz"],
    )
    expected = meta["payload_hex"].upper()
    if results:
        decoded = results[0]
        return {
            "path": iq_path,
            "decoded": True,
            "payload": decoded.payload.hex().upper(),
            "expected": expected,
            "crc_ok": bool(decoded.crc_ok),
            "match": decoded.payload.hex().upper() == expected,
        }
    return {
        "path": iq_path,
        "decoded": False,
        "payload": None,
        "expected": expected,
        "crc_ok": False,
        "match": False,
    }
