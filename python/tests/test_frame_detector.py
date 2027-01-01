"""The batch detector emits a candidate from a confirmed frame head.

A louder packet's tail can cover most of a weaker packet's preamble. The
preamble then misses the quorum, but the frame head is clear: the sync
chirps and the SFD. The detector must emit a candidate there, once per
packet, and none in noise (D12).
"""

import numpy as np
import pytest

import liblora.acquire as acq
from liblora.common import SYNC_WORD
from liblora.impair import crystal_offset
from liblora.mod import encode

FS = 2_500_000.0
RF_HZ = 915e6
SF, BW_KHZ, CR = 7, 125, 1
N = 1 << SF
OS = int(FS / (BW_KHZ * 1e3))
SPS = N * OS
STRONG = bytes.fromhex("5157a0a1a2a3a4a5")
WEAK = bytes.fromhex("3ea1b0b1b2b3b4b5")


def _pair(covered: float, ppm_strong: float, ppm_weak: float, gap_db: float,
          seed: int, sync_word: int = SYNC_WORD) -> np.ndarray:
    """A strong packet whose tail covers ``covered`` weak preamble symbols.

    Each packet has its own crystal offset, which moves its carrier and
    its sample clock together.
    """
    rng = np.random.default_rng(seed)
    s = crystal_offset(encode(STRONG, SF, BW_KHZ * 1000.0, cr=CR, fs=FS, sync_word=sync_word),
                       ppm_strong, RF_HZ, FS)
    w = crystal_offset(encode(WEAK, SF, BW_KHZ * 1000.0, cr=CR, fs=FS, sync_word=sync_word),
                       ppm_weak, RF_HZ, FS)
    lead = 4 * SPS + int(rng.uniform(0, SPS))
    w_start = lead + len(s) - int(round(covered * SPS))
    n = w_start + len(w) + 4 * SPS
    iq = np.zeros(n, np.complex128)
    iq[lead:lead + len(s)] += s
    iq[w_start:w_start + len(w)] += 10 ** (-gap_db / 20) * w
    sigma = 10 ** (-gap_db / 20) / 10 ** (20 / 20) * np.sqrt(OS / 2)
    iq += sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return iq.astype(np.complex64)


def _decoded(iq: np.ndarray, sync_words=(SYNC_WORD,)) -> list[bytes]:
    out = []
    for det in acq.detect(iq, SF, BW_KHZ * 1e3, sync_words=sync_words, fs=FS):
        pkt = acq.decode_window(iq, det, SF, BW_KHZ * 1e3, rf_hz=RF_HZ,
                                sync_words=sync_words, fs=FS)
        if pkt is not None:
            out.append(bytes(pkt.payload))
    return out


@pytest.mark.parametrize("ppm", [(0.0, 0.0), (30.0, -30.0), (-30.0, 30.0),
                                 (25.0, 25.0)])
@pytest.mark.parametrize("covered", [3.5, 5.5, 7.2])
def test_case_c_decodes_both_packets(ppm: tuple[float, float],
                                     covered: float) -> None:
    iq = _pair(covered, *ppm, gap_db=6.0, seed=int(covered * 10))
    got = _decoded(iq)
    assert STRONG in got and WEAK in got
    assert len(got) == 2, "each packet must decode once"


@pytest.mark.parametrize("lead", [3.0, 5.4])
def test_frame_head_inside_a_preamble_run_adds_no_candidate(lead: float) -> None:
    """The weak packet starts first; both preambles share one bin.

    One preamble run then spans both, and its detection decodes the strong
    packet.  The strong packet's frame head lies inside that run, so it is
    the run's packet and must not decode a second time.
    """
    rng = np.random.default_rng(int(lead * 10))
    s = encode(STRONG, SF, BW_KHZ * 1000.0, cr=CR, fs=FS)
    w = encode(WEAK, SF, BW_KHZ * 1000.0, cr=CR, fs=FS)
    w_start = 4 * SPS + int(rng.uniform(0, SPS))
    s_start = w_start + int(round(lead * SPS))
    n = s_start + len(s) + 4 * SPS
    iq = np.zeros(n, np.complex128)
    iq[s_start:s_start + len(s)] += s
    iq[w_start:w_start + len(w)] += 10 ** (-6 / 20) * w
    sigma = 10 ** (-6 / 20) / 10 * np.sqrt(OS / 2)
    iq += sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    got = _decoded(iq.astype(np.complex64))
    assert got.count(STRONG) == 1


def test_case_c_follows_the_sync_word() -> None:
    iq = _pair(5.5, 0.0, 0.0, gap_db=6.0, seed=1, sync_word=0x2B)
    assert WEAK in _decoded(iq, sync_words=(0x2B,))


def test_frame_path_is_off_for_a_wide_sync_set() -> None:
    """Above four distinct sync chirp pairs the receiver is preamble-only.

    The frame path's cost grows with each distinct pair.  Private, LoRaWAN
    and Meshtastic need three.  A wider set keeps the detector as it was.
    """
    N_ = 1 << SF
    iq = _pair(5.5, 0.0, 0.0, gap_db=6.0, seed=1)
    x = iq[:len(iq) // OS * OS].reshape(-1, OS).mean(axis=1)
    assert acq._scan_heads(x, N_, (SYNC_WORD,))
    four = (0x12, 0x34, 0x2B, 0x56)
    assert acq._scan_heads(x, N_, four)
    assert acq._scan_heads(x, N_, four + (0x78,)) == []
    assert acq._scan_heads(x, N_, range(256)) == []


@pytest.mark.parametrize("sf", [5, 7])
def test_no_frame_heads_in_noise(sf: int) -> None:
    """The frame path must add no noise candidates: none in 200,000 slots."""
    n_sym = 1 << sf
    rng = np.random.default_rng(sf)
    found = 0
    for _ in range(10):
        n = 20_000 * n_sym
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(
            np.complex64)
        found += len(acq._scan_heads(x, n_sym, (SYNC_WORD,)))
    assert found == 0
