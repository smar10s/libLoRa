"""The joint SFD solve must hold when another packet covers the preamble.

A louder packet's tail can lie over most of a weaker packet's preamble.
The weak packet's sync chirps and SFD are still clear. The carrier and
timing estimate must then come from the chirps that agree with that frame,
not from the covered preamble (D12).
"""

import numpy as np
import pytest

import liblora.acquire as acq
from liblora.common import SYNC_WORD, upchirp
from liblora.mod import encode

SF, BW_KHZ, CR = 7, 125, 1
OS = 8
FS = BW_KHZ * 1e3 * OS
N = 1 << SF
SPS = N * OS
# The SFD starts after eight preamble symbols and two sync chirps.
SFD = 10 * SPS
WEAK_CFO_BINS = 3.3


def _weak(sync_word: int = SYNC_WORD) -> np.ndarray:
    iq = encode(bytes(range(8)), SF, BW_KHZ * 1000.0, cr=CR, fs=FS, sync_word=sync_word)
    t = np.arange(len(iq))
    rot = np.exp(2j * np.pi * WEAK_CFO_BINS / N * t / OS)
    return (iq * rot).astype(np.complex64)


def _cover(iq: np.ndarray, clean_symbols: int, seed: int,
           level_db: float = 10.0) -> np.ndarray:
    """Lay a louder packet's random payload chirps over the preamble.

    The cover ends ``clean_symbols`` before the sync word. It sits off the
    weak packet's symbol grid, as an unrelated packet would.
    """
    rng = np.random.default_rng(seed)
    gain = 10 ** (level_db / 20)
    lag = int(0.37 * SPS)
    end = (8 - clean_symbols) * SPS
    out = iq.copy()
    cover = np.concatenate([upchirp(N, int(rng.integers(N)), OS)
                            for _ in range(10)])[lag:lag + end]
    rot = np.exp(2j * np.pi * rng.uniform(-20, 20) / N * np.arange(end) / OS)
    out[:end] += gain * cover * rot
    noise = rng.standard_normal(len(out)) + 1j * rng.standard_normal(len(out))
    return (out + 0.05 * noise).astype(np.complex64)


def _solve(iq: np.ndarray, **kw) -> tuple[float, float, float]:
    r = acq._solve_sfd_at(iq, SFD, N, OS, upchirp(N, 0, OS), **kw)
    assert r is not None
    return r


def _bin_error(a: float, b: float) -> float:
    return abs(((a - b + N / 2) % N) - N / 2)


@pytest.mark.parametrize("seed", range(20))
def test_solve_holds_with_one_clean_preamble_symbol(seed: int) -> None:
    clean = _solve(_weak())
    covered = _solve(_cover(_weak(), clean_symbols=1, seed=seed))
    assert abs(covered[0] - clean[0]) < 0.25 * OS
    assert _bin_error(covered[2], clean[2]) < 0.25


@pytest.mark.parametrize("seed", range(20))
def test_solve_holds_under_any_sync_word(seed: int) -> None:
    """Accepting every sync byte must not let a wrong byte steer the solve.

    With every byte accepted, the sync chirps fit a frame at every eighth
    bin.  Only the preamble can then pick the frame, so this needs two
    clean preamble symbols rather than one.
    """
    clean = _solve(_weak(0x2B), sync_words=tuple(range(256)))
    covered = _solve(_cover(_weak(0x2B), clean_symbols=2, seed=seed),
                     sync_words=tuple(range(256)))
    assert _bin_error(covered[2], clean[2]) < 0.25


def test_clean_solve_matches_the_preamble() -> None:
    """With nothing covered, the estimate is the packet's own carrier."""
    _s, d, u = _solve(_weak())
    assert _bin_error(0.5 * (u + d), WEAK_CFO_BINS) < 0.1
