"""LoRa CSS modulator — encode payload bytes to IQ.

Inverse of :mod:`liblora.demod`.  The chain is the measured one
(``PROVENANCE.md``): whiten, append the SX126x CRC, Hamming
encode, diagonally interleave, Gray map, and place on chirps.  The frame is a
preamble, two sync chirps, and a 2.25-symbol down-chirp SFD; SF5/6 add two
value-0 up-chirps.  The SFD's final quarter is one chip short, which is
where the SX1262 starts data (docs/lora-phy.md#frame-geometry).

Everything is parameterized over SF/BW/CR from the start.  The encoder is an
independent implementation: apart from the shared primitives in
:mod:`liblora.common` it does not call into the decoder.
"""

from __future__ import annotations

import numpy as np

from liblora.common import (
    OS_TOLERANCE,
    SYNC_WORD,
    WHITENING,
    bits_msb,
    check_sf_bw,
    gray_encode,
    hamming_encode,
    has_ldro,
    header_checksum,
    int_msb,
    payload_crc,
    sync_bins,
    upchirp,
)

__all__ = ["encode", "encode_symbols", "modulate", "preamble_length"]

PREAMBLE_LEN = 8
SF56_PREAMBLE_LEN = 12
HEADER_CR = 4

def preamble_length(sf: int) -> int:
    """Preamble symbols as the captures carry them: 8, or 12 at SF5/6.

    The datasheet recommends 12 at SF5/6 (SX1261/2 Rev 1.2, section 6.1.1.1).
    The radio library raises a shorter request to 12.  The silicon itself
    does not enforce it.
    """
    return SF56_PREAMBLE_LEN if sf <= 6 else PREAMBLE_LEN


def _header_nibbles(payload_len: int, cr: int, has_crc: bool) -> list[int]:
    """The five explicit-header nibbles before padding.

    Layout: payload length (two nibbles), CR+CRC flag, checksum high bit,
    checksum low nibble.
    """
    h = (payload_len << 4) | ((cr << 1) | int(has_crc))
    chk = header_checksum(h)
    return [payload_len >> 4, payload_len & 0xF, (cr << 1) | int(has_crc),
            (chk >> 4) & 0xF, chk & 0xF]


def _payload_nibbles(payload: bytes, has_crc: bool) -> list[int]:
    """Whiten the payload and append the four CRC nibbles.

    The CRC is the derived SX126x convention; its nibbles are not whitened.
    """
    nibbles: list[int] = []
    for i, byte in enumerate(payload):
        x = byte ^ WHITENING[i]
        nibbles += [x & 0xF, x >> 4]
    if has_crc:
        crc = payload_crc(payload)
        nibbles += [crc & 0xF, (crc >> 4) & 0xF,
                    (crc >> 8) & 0xF, (crc >> 12) & 0xF]
    return nibbles


def _interleave_block(codewords: list[int], data_bits: int, codeword_bits: int, sf: int,
                      add_parity: bool) -> list[int]:
    """One diagonal-interleaved symbol block.

    The measured rule is a fixed diagonal: symbol ``s`` takes bit ``s`` from
    codeword ``(s - j - 1) mod data_bits`` at data-field position ``j``.  At
    reduced rate (header, and every block under LDRO) the symbols carry
    ``data_bits = sf - 2`` data bits, an overall-parity bit follows, and the low
    two bits are a parity and a zero (discovery, "Interleaver" and "LDRO").
    """
    codeword_bit_lists = [bits_msb(c, codeword_bits) for c in codewords]
    out = []
    for s in range(codeword_bits):
        bits = [0] * sf
        for j in range(data_bits):
            bits[j] = codeword_bit_lists[(s - j - 1) % data_bits][s]
        if add_parity:
            bits[data_bits] = sum(bits[:data_bits]) % 2
        out.append(gray_encode(int_msb(bits)))
    return out


def encode_symbols(payload: bytes, sf: int, bw: float, *, cr: int,
                   has_crc: bool = True, ldro: bool | None = None) -> np.ndarray:
    """Encode ``payload`` to the transmitted chirp-value sequence.

    ``bw`` is the bandwidth in Hz.  Returns the eight header symbols followed
    by the payload symbols, as non-negative integers in ``0 .. 2**sf - 1``.
    Forced LDRO is a diagnostic supported at SF7-12; SF5/6 have no LDRO and
    raise ``ValueError``.
    """
    check_sf_bw(sf, bw)
    if not 1 <= cr <= 4:
        raise ValueError("cr must be in 1..4")
    if not 1 <= len(payload) <= 255:
        raise ValueError("payload length must be in 1..255")

    if ldro is None:
        ldro = has_ldro(sf, bw)
    if not isinstance(ldro, bool):
        raise ValueError(f"ldro must be a boolean, got {ldro!r}")
    if ldro and sf <= 6:
        raise ValueError(f"LDRO is supported at SF7-12 (not SF5/6), got SF{sf}")

    nibbles = _header_nibbles(len(payload), cr, has_crc) + _payload_nibbles(
        payload, has_crc)

    # The header block carries the five explicit-header nibbles plus the first
    # k = sf - 7 payload nibbles at SF7-12 (reduced rate), and k = sf - 5 at
    # SF5/6 (full rate).  Every header nibble is Hamming CR4 and interleaved
    # into eight symbols.  The rest are interleaved in data_bits-codeword blocks
    # at the payload CR (data_bits = sf, or sf - 2 under LDRO).
    header_bits = sf if sf <= 6 else sf - 2
    codewords = [hamming_encode(n, HEADER_CR if i < header_bits else cr)
                 for i, n in enumerate(nibbles)]

    symbols: list[int] = []
    i = 0
    first = True
    while i < len(codewords):
        data_bits = header_bits if first else (sf - 2 if ldro else sf)
        codeword_bits = 8 if first else cr + 4
        block = codewords[i:i + data_bits]
        block += [0] * (data_bits - len(block))
        symbols += _interleave_block(block, data_bits, codeword_bits, sf,
                                     add_parity=(first and sf > 6) or ldro)
        i += data_bits
        first = False
    return np.array(symbols, dtype=np.int64)


def modulate(symbols: np.ndarray, sf: int, bw: float, *, fs: float,
             preamble_len: int | None = None,
             sync_word: int = SYNC_WORD) -> np.ndarray:
    """Build the complex baseband waveform for a chirp-value sequence.

    ``bw`` and ``fs`` are in Hz.  Frame: ``preamble_len`` up-chirps, two sync
    chirps, a 2.25-symbol SFD, then one chirp per symbol.  SF5/6 insert two
    value-0 up-chirps between the SFD and the header (docs/lora-phy.md#frame).
    The SFD's final quarter is one chip short, the measured SX1262 data start
    (docs/lora-phy.md#frame-geometry).  ``fs / bw`` must be a whole number
    within the shared oversampling tolerance (D2).  ``sync_word`` is the
    network's sync byte; the default is the private 0x12.
    """
    check_sf_bw(sf, bw)
    if preamble_len is None:
        preamble_len = preamble_length(sf)
    if not isinstance(preamble_len, int) or preamble_len < 1:
        raise ValueError(f"preamble_len must be a positive integer, got {preamble_len!r}")
    N = 1 << sf
    ratio = fs / bw
    os = int(round(ratio))
    if os < 1 or abs(ratio - os) > OS_TOLERANCE * os:
        raise ValueError("fs/bw must be an integer")
    sps = N * os
    up = upchirp(N, 0, os)
    down = np.conj(up)
    sync = [upchirp(N, b, os) for b in sync_bins(sync_word, N)]

    parts = [np.tile(up, preamble_len), sync[0], sync[1],
             np.tile(down, 2), down[: sps // 4 - os]]
    if sf <= 6:
        parts += [up, up]
    parts += [upchirp(N, int(s), os) for s in symbols]
    return np.concatenate(parts).astype(np.complex64)


def encode(payload: bytes, sf: int, bw: float, *, cr: int,
           fs: float = 2_500_000.0, has_crc: bool = True,
           ldro: bool | None = None,
           sync_word: int = SYNC_WORD,
           preamble_len: int | None = None) -> np.ndarray:
    """Encode ``payload`` to a complex baseband waveform at ``fs`` (Hz)."""
    symbols = encode_symbols(payload, sf, bw, cr=cr, has_crc=has_crc,
                             ldro=ldro)
    return modulate(symbols, sf, bw, fs=fs,
                    preamble_len=preamble_len, sync_word=sync_word)
