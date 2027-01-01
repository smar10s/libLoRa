"""The receiver must validate the two sync chirps.

Ignoring the sync word makes any eight-symbol preamble a candidate and pushes
the false-decode burden onto the header checksum and CRC.  These tests pin the
frame's own sync validation.

The sync byte is a network choice: 0x12 is private, 0x34 is LoRaWAN, 0x2B is
Meshtastic.  The transmitter sends one byte.  The receiver accepts a set and
reports the byte it matched; the set of all 256 bytes accepts any.
"""

import numpy as np
import pytest

import liblora.acquire as acq
from liblora.common import SYNC_WORD, sync_bins, upchirp
from liblora.mod import encode

FS = 2_500_000.0
SF, BW, CR = 7, 125, 1
RF_HZ = 915e6
SPS = (1 << SF) * int(FS / (BW * 1e3))
PAYLOAD = bytes(range(32))


def _packet(payload: bytes = PAYLOAD, sf: int = SF, bw_khz: int = BW,
            sync_word: int = SYNC_WORD) -> np.ndarray:
    return encode(payload, sf, bw_khz * 1000.0, cr=CR, fs=FS, sync_word=sync_word)


def _decode(iq: np.ndarray, sf: int = SF, bw_khz: int = BW,
            sync_words=(SYNC_WORD,)) -> list[dict]:
    return acq.demodulate(iq, sf, bw_khz * 1e3, rf_hz=RF_HZ, sync_words=sync_words, fs=FS)


def test_clean_sync_decodes() -> None:
    results = acq.demodulate(_packet(), SF, BW * 1e3, rf_hz=RF_HZ, fs=FS)
    assert results and results[0].crc_ok
    assert bytes(results[0].payload) == PAYLOAD
    assert results[0].sync_word == SYNC_WORD


def test_wrong_sync_word_is_rejected() -> None:
    """Two valid up-chirps that are not the sync word must not decode."""
    iq = _packet().copy()
    os_ = int(FS / (BW * 1e3))
    N = 1 << SF
    iq[8 * SPS:9 * SPS] = upchirp(N, 32, os_)
    iq[9 * SPS:10 * SPS] = upchirp(N, 64, os_)

    assert _decode(iq) == []


def test_sync_bins_place_each_nibble_eight_bins_apart() -> None:
    assert sync_bins(0x12, 128) == (8, 16)
    assert sync_bins(0x2B, 128) == (16, 88)
    # At SF5 the bin wraps: nibbles n and n + 4 share a bin.
    assert sync_bins(0x2B, 32) == (16, 24)
    assert sync_bins(0x6F, 32) == (16, 24)


@pytest.mark.parametrize("sync_word, N, bins", [
    # Read from SX1262 frames captured on the Pluto (docs/lora-phy.md#frame).
    (0x2B, 4096, (16, 4056)),
    (0xB2, 4096, (4056, 16)),
    (0x8F, 4096, (4032, 4088)),
    (0x7F, 512, (56, 504)),
    (0x9A, 256, (200, 208)),
    (0x34, 4096, (24, 32)),
])
def test_a_high_nibble_counts_down_from_zero(sync_word, N, bins) -> None:
    """Nibbles 8..F are negative: 8 sits 64 bins below zero, F sits 8 below."""
    assert sync_bins(sync_word, N) == bins


def test_encoder_places_the_sync_chirps() -> None:
    """The two chirps after the preamble carry the requested nibbles."""
    iq = _packet(sync_word=0x2B)
    os_ = int(FS / (BW * 1e3))
    N = 1 << SF
    for k, expect in enumerate(sync_bins(0x2B, N)):
        seg = iq[(8 + k) * SPS:(9 + k) * SPS]
        dc = np.conj(upchirp(N, 0, os_))
        spec = np.abs(np.fft.fft((seg * dc).reshape(N, os_).mean(axis=1)))
        assert int(np.argmax(spec)) == expect


@pytest.mark.parametrize("sf", [7, 12])
@pytest.mark.parametrize("sync_word", [0x12, 0x34, 0x2B, 0xF1])
def test_a_named_sync_word_decodes(sync_word: int, sf: int) -> None:
    results = _decode(_packet(sf=sf, sync_word=sync_word), sf=sf,
                      sync_words=[sync_word])
    assert results and results[0].crc_ok
    assert bytes(results[0].payload) == PAYLOAD
    assert results[0].sync_word == sync_word


def test_a_sync_word_outside_the_set_is_rejected() -> None:
    assert _decode(_packet(sync_word=0x2B), sync_words=[0x12, 0x34]) == []


def test_the_default_set_is_private_only() -> None:
    iq = _packet(sync_word=0x34)
    assert acq.demodulate(iq, SF, BW * 1e3, rf_hz=RF_HZ, fs=FS) == []


def test_the_result_names_the_matched_member() -> None:
    results = _decode(_packet(sync_word=0x34), sync_words=[0x12, 0x34, 0x2B])
    assert results and results[0].sync_word == 0x34


def test_every_byte_accepts_any_sync_word() -> None:
    results = _decode(_packet(sync_word=0xA7), sync_words=range(256))
    assert results and results[0].crc_ok
    assert results[0].sync_word == 0xA7


@pytest.mark.parametrize("sync_word", [0x00, 0x01, 0x10])
def test_a_zero_nibble_decodes(sync_word: int) -> None:
    """A zero nibble is a bin-0 chirp, the same as a preamble symbol.

    The preamble run then reaches into the sync.  The decoder must still
    place the SFD and report the preamble the transmitter sent.
    """
    results = _decode(_packet(sync_word=sync_word), sync_words=[sync_word])
    assert results and results[0].crc_ok
    assert bytes(results[0].payload) == PAYLOAD
    assert results[0].preamble_len == 8


def test_at_sf5_aliased_bytes_report_the_lowest_member() -> None:
    """At SF5 two bytes can send the same chirps.

    A set holding both cannot tell them apart.  The result names the lowest
    such byte, so the report is deterministic.
    """
    iq = _packet(sf=5, sync_word=0x6F)
    results = _decode(iq, sf=5, sync_words=[0x6F, 0x2B])
    assert results and results[0].crc_ok
    assert results[0].sync_word == 0x2B


@pytest.mark.parametrize("bad", [[], [256], [-1], [True], [1.5], ["18"]])
def test_an_invalid_set_is_an_error(bad) -> None:
    with pytest.raises(ValueError):
        _decode(_packet(), sync_words=bad)


def test_an_invalid_encoder_byte_is_an_error() -> None:
    with pytest.raises(ValueError):
        _packet(sync_word=0x100)


def _tie_spectrum(N: int, expected: int, ratio: float, top: int) -> np.ndarray:
    spec = np.zeros(N)
    spec[top] = 1.0
    spec[expected] = ratio
    spec[(expected - 1) % N] = 0.05
    spec[(expected + 1) % N] = 0.05
    return spec


def test_a_tied_sync_peak_still_matches() -> None:
    """An overlapping packet's stronger bin must not reject the frame's sync."""
    N = 128
    s0, s1 = sync_bins(0x12, N)
    specs = np.stack([
        _tie_spectrum(N, s0, 0.85, 16),
        _tie_spectrum(N, s1, 0.90, 4),
    ])
    assert acq._match_sync_spectra(specs, N, (0x12,)) == 0x12


def test_a_weak_sync_peak_does_not_match() -> None:
    N = 128
    s0, s1 = sync_bins(0x12, N)
    specs = np.stack([
        _tie_spectrum(N, s0, 0.50, 16),
        _tie_spectrum(N, s1, 0.90, 4),
    ])
    assert acq._match_sync_spectra(specs, N, (0x12,)) is None


def test_silent_spectra_do_not_match() -> None:
    N = 128
    specs = np.zeros((2, N))
    assert acq._match_sync_spectra(specs, N, (0x12,)) is None


def test_generator_sync_words_is_not_consumed_by_validation() -> None:
    """A one-shot iterable must survive validation and reach the decoder."""
    results = _decode(_packet(), sync_words=(w for w in (SYNC_WORD,)))
    assert results and results[0].crc_ok
    assert bytes(results[0].payload) == PAYLOAD
