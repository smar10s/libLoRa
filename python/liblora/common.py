"""Shared LoRa PHY primitives.

Every map here was solved from this project's captures.  The derivation
corpus and the solvers are recorded in ``PROVENANCE.md``, "Coding-layer
derivation".
"""

import math

import numpy as np

__all__ = [
    "WHITENING",
    "WHITENING_SEED",
    "WHITENING_TAPS",
    "whitening_sequence",
    "SYNC_WORD",
    "sync_bins",
    "CRC_POLY",
    "crc16",
    "payload_crc",
    "header_checksum",
    "hamming_generator",
    "hamming_encode",
    "upchirp",
    "bits_msb",
    "int_msb",
    "gray_decode",
    "gray_encode",
    "LDRO_CONFIGS",
    "has_ldro",
    "total_symbol_count",
    "check_sf_bw",
    "OS_TOLERANCE",
]

# The private-network sync byte.  The SX1262 and the goldens default to it.
SYNC_WORD = 0x12

# How far a declared sample rate may sit from a whole multiple of BW.
# A corrected radio clock reports a rate a few ppm off nominal.
OS_TOLERANCE = 1e-4

# The SX1262 enables low-data-rate optimization at these (SF, BW Hz) pairs.
LDRO_CONFIGS = frozenset({(11, 125_000), (12, 125_000), (12, 250_000)})


def has_ldro(sf: int, bw_hz: float) -> bool:
    """Whether the SX1262 rule enables low-data-rate optimization."""
    check_sf_bw(sf, bw_hz)
    return (int(sf), int(float(bw_hz))) in LDRO_CONFIGS


def total_symbol_count(
    sf: int, cr: int, payload_len: int, has_crc: bool, ldro: bool = False
) -> int:
    """Total explicit-header symbol count: the 8 header symbols plus payload.

    This is the SX1261/2 time-on-air formula (``8 + max(...)``).  For SF7-12 it
    equals the length of ``mod.encode_symbols`` for the same parameters.  SF5/6
    changes the numerator constant from 28 to 20 and has no LDRO branch.
    """
    if sf <= 6:
        num = 8 * payload_len - 4 * sf + 20 + 16 * int(has_crc)
        den = 4 * sf
    else:
        num = 8 * payload_len - 4 * sf + 28 + 16 * int(has_crc)
        den = 4 * (sf - 2 if ldro else sf)
    return 8 + max(math.ceil(num / den) * (cr + 4), 0)


def check_sf_bw(sf: int, bw: float) -> None:
    """Reject a spreading factor or bandwidth outside the PHY envelope.

    The bandwidth must be one of the three LoRa ones, in Hz.
    """
    if (not isinstance(sf, (int, np.integer)) or isinstance(sf, bool)
            or not 5 <= int(sf) <= 12):
        raise ValueError(f"sf must be an integer in 5..12, got {sf!r}")
    if (isinstance(bw, bool)
            or not isinstance(bw, (int, float, np.integer, np.floating))
            or float(bw) not in (125_000.0, 250_000.0, 500_000.0)):
        raise ValueError(f"bw must be 125000, 250000 or 500000 Hz, got {bw!r}")

# Whitening register, solved from a 255 B capture (docs/lora-phy.md#whitening).
# Each byte is the register state.  The next state shifts left by one and
# feeds back the parity of the tapped bits into bit 0.
WHITENING_SEED = 0xFF
WHITENING_TAPS = 0xB8


def whitening_sequence(n: int, seed: int = WHITENING_SEED,
                       taps: int = WHITENING_TAPS) -> bytes:
    """The first ``n`` whitening bytes, one per payload byte."""
    out = bytearray()
    state = seed
    for _ in range(n):
        out.append(state)
        state = ((state << 1) & 0xFF) | ((state & taps).bit_count() & 1)
    return bytes(out)


# One byte per possible payload byte.
WHITENING = whitening_sequence(255)

# CRC-16/CCITT.  Single-bit corpus probes read the polynomial taps directly:
# 0x1021, 0x2042, 0x4084, ... (discovery, "CRC-16").
CRC_POLY = 0x1021


def crc16(data: bytes) -> int:
    """CRC-16/CCITT (poly 0x1021, init 0x0000)."""
    crc = 0
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ CRC_POLY) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def payload_crc(payload: bytes) -> int:
    """SX126x payload CRC.

    The corpus fixes the convention: CCITT over all but the last two bytes,
    then XOR the last two, final byte in the low half and the one before it in
    the high half.  A payload shorter than two bytes contributes the bytes it
    has, so a one-byte payload is that byte.  One expression covers every
    length, so there is no length special-case (D3).
    """
    crc = crc16(payload[:-2])
    for byte, shift in zip(payload[-2:][::-1], (0, 8)):
        crc ^= byte << shift
    return crc


# Five GF(2) rows solved from 16 header captures.  Bit 11 is the payload-length
# MSB; bit 0 is the CRC flag.  Reproduces 16/16 (discovery, "Header checksum").
_HDR_CHECK_MASKS = (
    0b000100101111,
    0b001001010111,
    0b010010011010,
    0b100011100001,
    0b111100000000,
)


def header_checksum(h: int) -> int:
    """Explicit-header checksum over the 12 header bits (docs/lora-phy.md#header-checksum).

    ``h`` packs the 8-bit payload length in bits 11..4 and the CR(3)+CRC(1)
    nibble in bits 3..0.  Returns the 5-bit value the header carries.
    """
    return sum(((h & mask).bit_count() & 1) << bit
               for bit, mask in enumerate(_HDR_CHECK_MASKS))


# Measured Hamming generator.  Row b holds the codeword bit positions set by
# data bit b; bit 0 is the first transmitted.  CR4 carries all three parity
# bits, so CR2 and CR3 are its rows truncated.  CR1 appends one overall parity.
_CR4_GENERATOR = (
    (0, 4, 6, 7),
    (1, 4, 5, 6),
    (2, 4, 5, 7),
    (3, 5, 6, 7),
)
_CR1_GENERATOR = (
    (0, 4),
    (1, 4),
    (2, 4),
    (3, 4),
)


def hamming_generator(cr: int) -> tuple[tuple[int, ...], ...]:
    """Codeword bit positions for each of the four data bits."""
    if cr == 1:
        return _CR1_GENERATOR
    if cr in (2, 3, 4):
        return tuple(tuple(r for r in row if r < cr + 4)
                     for row in _CR4_GENERATOR)
    raise ValueError("cr must be in 1..4")


def hamming_encode(nibble: int, cr: int) -> int:
    """Encode a nibble as its codeword, first transmitted bit most significant."""
    code = 0
    for bit, row in enumerate(hamming_generator(cr)):
        if (nibble >> bit) & 1:
            for r in row:
                code ^= 1 << r
    return int_msb([(code >> r) & 1 for r in range(cr + 4)])


def upchirp(N: int, symbol: int = 0, os: int = 1) -> np.ndarray:
    """Upchirp of ``N * os`` complex samples for the given symbol value.

    ``os`` is the oversampling factor; the default of one is the
    chip-rate chirp.  Oversampled chirps keep sub-chip alignment precision.
    """
    sps = N * os
    n = np.arange(sps, dtype=np.float64)
    k = n / os
    n_fold = (N - symbol) * os
    phase = np.where(
        n < n_fold,
        2 * np.pi * (k * k / (2 * N) + (symbol / N - 0.5) * k),
        2 * np.pi * (k * k / (2 * N) + (symbol / N - 1.5) * k),
    )
    return np.exp(1j * phase).astype(np.complex64)


def sync_bins(sync_word: int, N: int) -> tuple[int, int]:
    """The two sync chirps' values for a sync byte.

    Each nibble steps eight bins, high nibble first (docs/lora-phy.md#frame).
    A nibble of 8 or more is negative: F sits eight bins below zero.  The
    value wraps at the symbol size, so at SF5 and SF6 two bytes can send the
    same chirps.
    """
    if not 0 <= sync_word <= 0xFF:
        raise ValueError("sync_word must be in 0..255")

    def nibble_bin(n: int) -> int:
        return ((n - 16 if n >= 8 else n) * 8) % N

    return nibble_bin(sync_word >> 4), nibble_bin(sync_word & 0xF)


def bits_msb(val: int, n: int) -> list[int]:
    """Extract n bits from val, MSB first."""
    return [(val >> (n - 1 - i)) & 1 for i in range(n)]


def int_msb(bits: list[int]) -> int:
    """Pack MSB-first bits into an integer."""
    r = 0
    for b in bits:
        r = (r << 1) | b
    return r


def gray_decode(x: int) -> int:
    """Binary-to-Gray map: ``x ^ (x >> 1)`` (the receiver's bin map)."""
    return x ^ (x >> 1)


def gray_encode(x: int) -> int:
    """Gray-to-binary map, the inverse of :func:`gray_decode`."""
    b = x
    mask = x >> 1
    while mask:
        b ^= mask
        mask >>= 1
    return b
