"""The decoder finds a packet's frame head when its preamble is covered.

A louder packet's tail can cover most of a weaker packet's preamble. The
preamble then fails the detector's quorum, so the decoder cannot measure
the run's end from it. The weak packet's frame head is still clear: its
two sync chirps and its SFD. The decoder must find the frame head in the
window and take the run's end from it (D12).
"""

import numpy as np
import pytest

import liblora.acquire as acq
from liblora.common import SYNC_WORD, upchirp
from liblora.mod import encode, preamble_length

BW_KHZ, CR = 125, 1
OS = 8
FS = BW_KHZ * 1e3 * OS
RF_HZ = 915e6
PAYLOAD = bytes(range(8))
STRONG = bytes([0x51, 0x57, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5])
WEAK = bytes([0x3E, 0xA1, 0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5])
LEAD = 12  # symbols of the louder packet before the weak one starts
FS_HI = 2_500_000


def _scene(sf: int, clean: int, seed: int, sync_word: int = SYNC_WORD,
           level_db: float = 10.0) -> tuple[np.ndarray, int, int]:
    """A weak packet whose preamble lies under a louder packet's tail.

    Returns ``(iq, weak_start, sync1)`` in samples.  The louder packet's
    chirps end ``clean`` symbols before the weak sync word.  They sit off
    the weak packet's grid, at their own carrier.
    """
    rng = np.random.default_rng(seed)
    N = 1 << sf
    sps = N * OS
    pre = preamble_length(sf)
    weak = encode(PAYLOAD, sf, BW_KHZ * 1000.0, cr=CR, fs=FS, sync_word=sync_word)
    weak = weak * np.exp(2j * np.pi * 3.3 / N * np.arange(len(weak)) / OS)
    start = LEAD * sps
    iq = np.zeros(start + len(weak) + 4 * sps, np.complex64)
    iq[start:start + len(weak)] += weak
    end = start + (pre - clean) * sps
    lag = int(0.37 * sps)
    n_cover = end // sps + 2
    cover = np.concatenate([upchirp(N, int(rng.integers(N)), OS)
                            for _ in range(n_cover)])[lag:lag + end]
    cfo = rng.uniform(-20, 20)
    iq[:end] += (10 ** (level_db / 20) * cover
                 * np.exp(2j * np.pi * cfo / N * np.arange(end) / OS))
    noise = rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq))
    return (iq + 0.05 * noise).astype(np.complex64), start, start + pre * sps


def _outside_detection(iq: np.ndarray, sf: int, start: int, seed: int
                       ) -> acq.Detection:
    """A detection placed at random inside the first preamble symbol.

    An outside detector would place it so.
    """
    sps = (1 << sf) * OS
    coarse = start + int(np.random.default_rng(seed).uniform(0, 1) * sps)
    return acq.Detection(max(0, coarse - sps), len(iq), coarse, 0)


@pytest.mark.parametrize("sf", [5, 7, 10])
@pytest.mark.parametrize("clean", [1, 2, 4])
def test_covered_preamble_decodes_from_an_outside_detection(sf: int,
                                                            clean: int) -> None:
    iq, start, _ = _scene(sf, clean, seed=sf * 10 + clean)
    det = _outside_detection(iq, sf, start, seed=clean)
    pkt = acq.decode_window(iq, det, sf, BW_KHZ * 1e3, rf_hz=RF_HZ, fs=FS)
    assert pkt is not None, "no decode"
    assert bytes(pkt.payload) == PAYLOAD


@pytest.mark.parametrize("sf", [5, 7, 10])
@pytest.mark.parametrize("clean", [1, 8])
def test_locator_finds_the_sync_word(sf: int, clean: int) -> None:
    iq, start, sync1 = _scene(sf, min(clean, preamble_length(sf)), seed=sf)
    found = acq._frame_head(iq, start, 1 << sf, OS, (SYNC_WORD,))
    assert found is not None
    assert abs(found - sync1) <= OS


def test_locator_follows_the_accepted_sync_word() -> None:
    iq, start, sync1 = _scene(7, 1, seed=3, sync_word=0x2B)
    assert acq._frame_head(iq, start, 128, OS, (SYNC_WORD,)) is None
    found = acq._frame_head(iq, start, 128, OS, (0x2B,))
    assert found is not None and abs(found - sync1) <= OS


@pytest.mark.parametrize("sf", [5, 7])
def test_locator_finds_nothing_in_noise(sf: int) -> None:
    N = 1 << sf
    rng = np.random.default_rng(sf)
    misses = 0
    for _ in range(50):
        n = 40 * N * OS
        iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(
            np.complex64)
        misses += acq._frame_head(iq, N * OS, N, OS, (SYNC_WORD,)) is not None
    assert misses == 0


def _near_equal_scene(placement: float, gap_db: float, phase: float,
                      seed: int = 0) -> np.ndarray:
    """Two near-equal packets overlapping like the phase 6 hardware runs."""
    rng = np.random.default_rng(seed)
    sps = (1 << 7) * (FS_HI // (BW_KHZ * 1000))
    strong = encode(STRONG, 7, BW_KHZ * 1000.0, cr=CR, fs=FS_HI)
    weak = encode(WEAK, 7, BW_KHZ * 1000.0, cr=CR, fs=FS_HI)
    lead = 100 * sps + int(phase * sps)
    s0 = lead
    w0 = int(round(lead + placement * sps))
    n = max(s0 + len(strong), w0 + len(weak)) + 90 * sps
    iq = np.zeros(n, np.complex64)
    iq[s0:s0 + len(strong)] += strong
    a = 10 ** (-gap_db / 20)
    iq[w0:w0 + len(weak)] += a * weak
    sigma = a / 10 * np.sqrt(20 / 2)
    iq += ((rng.standard_normal(n) + 1j * rng.standard_normal(n))
           * (sigma / np.sqrt(2)))
    return iq.astype(np.complex64)


def _all_payloads(iq: np.ndarray) -> list[bytes]:
    got = []
    for det in acq.detect(iq, 7, BW_KHZ * 1e3, fs=FS_HI):
        pkt = acq.decode_window(iq, det, 7, BW_KHZ * 1e3, rf_hz=RF_HZ,
                                fs=FS_HI)
        if pkt is not None:
            got.append(bytes(pkt.payload))
    return got


@pytest.mark.parametrize("placement, gap_db, phase, expect", [
    (-5.28, 1.41, 0.33, (STRONG,)),
    (5.0, 1.7, 0.4, (STRONG,)),
    (22.87, 1.7, 0.0, (STRONG, WEAK)),
])
def test_near_equal_overlap_decodes(placement: float, gap_db: float,
                                    phase: float, expect: tuple[bytes, ...]
                                    ) -> None:
    """A tied sync peak and a mixed slot sequence still decode the packet."""
    got = _all_payloads(_near_equal_scene(placement, gap_db, phase))
    for want in expect:
        assert want in got
