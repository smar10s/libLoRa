"""The collision locator measures where each of two overlapping packets sits.

The collision baseline (docs/performance.md#covered-preambles-characterization) bins every SX1262 and libLoRa
result by placement and level gap.  Both come from a locator that knows
each sender's payload.  If the locator is wrong, every table built on it
is wrong, so it is checked here against synthetic pairs of known
placement, gap and crystal offset.

A packet whose payload is buried under a louder one has no clean symbols
to match.  The locator must then say it cannot place it, not guess.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from collision_score import _head_symbols, locate_fine  # noqa: E402
from collision_summary import region  # noqa: E402

from liblora.impair import crystal_offset
from liblora.hw.interop import interop_payload
from liblora.mod import encode, encode_symbols, modulate

FS = 2_500_000
SF, BW = 7, 125e3
N = 1 << SF
OS = int(FS / BW)
SPS = N * OS


def _pair(place_sym, gap_db, ppm_s, ppm_w, seed, *, sf=SF, bw_khz=125,
          plen=8, preamble=8, sync_word=0x12, fs=FS):
    rng = np.random.default_rng(seed)
    N_ = 1 << sf
    bw = bw_khz * 1000.0
    sps = N_ * fs / bw
    ps, pw = interop_payload(plen, 0x5157), interop_payload(plen, 0x3EA1)
    kw = {"fs": fs, "preamble_len": preamble, "sync_word": sync_word}
    ws = crystal_offset(encode(ps, sf, bw, cr=1, **kw), ppm_s, 915e6, fs)
    ww = crystal_offset(encode(pw, sf, bw, cr=1, **kw), ppm_w, 915e6, fs)
    s0 = int((max(0.0, -place_sym) + 2) * sps) + int(rng.integers(0, sps))
    w0 = s0 + int(place_sym * sps)
    n = max(s0 + len(ws), w0 + len(ww)) + int(2 * sps)
    x = np.zeros(n, np.complex128)
    x[s0:s0 + len(ws)] += ws
    x[w0:w0 + len(ww)] += 10 ** (-gap_db / 20) * ww
    x += 0.02 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    syms = {r: encode_symbols(p, sf, bw, cr=1).astype(int)
            for r, p in (("s", ps), ("w", pw))}
    cfo = {"s": ppm_s * 915.0, "w": ppm_w * 915.0}
    return x.astype(np.complex64), syms, cfo, s0 / sps, w0 / sps


def _start(loc, sf=SF, preamble=8):
    N_ = 1 << sf
    return loc["data_chip"] / N_ - _head_symbols(sf, preamble) + 1 / N_


@pytest.mark.parametrize("place,gap,ppm_s,ppm_w", [
    (30.3, 10, 2.1, 2.3),     # strong tail over the weak preamble
    (-30.0, 6, 2.1, 2.3),     # strong preamble under the weak payload
    (33.0, 20, -25.0, 25.0),  # far crystals, a deep gap
    (-3.4, 0, 2.1, 2.3),      # equal levels, preambles overlapping
    (45.0, 3, 10.0, -10.0),   # clear
])
def test_locator_places_both_packets(place, gap, ppm_s, ppm_w):
    x, syms, cfo, s_true, w_true = _pair(place, gap, ppm_s, ppm_w, seed=3)
    ls = locate_fine(x, OS, syms["s"], N, cfo["s"], BW, ppm=ppm_s,
                     final_block=5)
    lw = locate_fine(x, OS, syms["w"], N, cfo["w"], BW, ppm=ppm_w,
                     final_block=5)
    assert ls["placed"] and lw["placed"]
    assert abs(_start(ls) - s_true) < 0.05
    assert abs(_start(lw) - w_true) < 0.05
    assert abs((ls["level_db"] - lw["level_db"]) - gap) < 1.5


@pytest.mark.parametrize("ppm_s,ppm_w", [(-25.0, 25.0), (25.0, -25.0)])
def test_sf12_locator_follows_the_sample_clock(ppm_s, ppm_w):
    """At SF12 a 25 ppm crystal gap drifts the packet by a chip over the
    payload.  The locator must undo the sender's sample clock, as it already
    undoes its carrier."""
    fs = 125_000  # one sample per chip
    x, syms, cfo, s_true, w_true = _pair(
        33.0, 20.0, ppm_s, ppm_w, seed=5, sf=12, fs=fs)
    os_ = int(round(fs / (125 * 1000.0)))
    ls = locate_fine(x, os_, syms["s"], 1 << 12, cfo["s"], 125_000.0,
                     ppm=ppm_s)
    lw = locate_fine(x, os_, syms["w"], 1 << 12, cfo["w"], 125_000.0,
                     ppm=ppm_w)
    assert ls["placed"] and lw["placed"]
    assert abs(_start(ls, sf=12) - s_true) < 0.05
    assert abs(_start(lw, sf=12) - w_true) < 0.05
    assert abs((ls["level_db"] - lw["level_db"]) - 20.0) < 1.5


def test_locator_ignores_the_final_block_filler():
    """The SX1262's final interleave block carries unknown filler (D5).

    The locator must match only the blocks whose symbols are a function of
    the payload; a few filler symbols otherwise dilute the score enough for
    a noise alignment to win at SF12.
    """
    rng = np.random.default_rng(7)
    ps = interop_payload(8, 0x5157)
    syms = encode_symbols(ps, SF, 125_000, cr=1).astype(int)
    filled = syms.copy()
    filled[-(1 + 4):] = (filled[-(1 + 4):] + 123) % N
    wave = modulate(filled, SF, 125_000.0, fs=125_000.0, preamble_len=8,
                    sync_word=0x12)
    x = crystal_offset(wave, 25.0, 915e6, 125_000.0)
    s0 = int(3 * N) + int(rng.integers(0, N))
    n = s0 + len(x) + 2 * N
    y = np.zeros(n, np.complex128)
    y[s0:s0 + len(x)] += x
    y += 0.02 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    r = locate_fine(y.astype(np.complex64), 1, syms, N, 25.0 * 915.0,
                    125_000.0, ppm=25.0, final_block=5)
    assert r["placed"]
    assert r["of"] == len(syms) - 8 - 5
    assert r["hits"] == r["of"]


def test_locator_refuses_a_buried_payload():
    # The weak payload lies wholly under a packet 20 dB louder.
    x, syms, cfo, _, _ = _pair(-3.0, 20, 2.1, 2.3, seed=4)
    lw = locate_fine(x, OS, syms["w"], N, cfo["w"], BW, ppm=2.3,
                     final_block=5)
    assert not lw["placed"]


def test_regions_follow_the_frame():
    P, H = 35.25, 12.25
    assert region(-40, P, H) == "clear-"
    assert region(-30, P, H) == "wtail"
    assert region(-20, P, H) == "A"
    assert region(0, P, H) == "near"
    assert region(15, P, H) == "B"
    assert region(25, P, H) == "C-sfd"
    assert region(30, P, H) == "C"
    assert region(36, P, H) == "clear+"
