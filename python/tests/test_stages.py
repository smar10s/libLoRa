"""Unit tests for FEC stages: deinterleave, Hamming decode, dewhiten, header."""

import numpy as np
import pytest
from liblora.demod import (
    _deinterleave,
    _hamming_decode,
    _dewhiten,
    _decode_header,
    decode_symbol_bins,
)
from liblora.acquire import (
    _decimation_factor,
    _preamble_runs,
    demodulate,
    extract_bins,
)
from liblora.common import bits_msb, has_ldro, int_msb, total_symbol_count
from liblora.mod import encode, encode_symbols


# ---------------------------------------------------------------------------
# Hamming decode — comprehensive roundtrip
# ---------------------------------------------------------------------------

def _hamming_encode_msb(nibble: int, cr: int) -> int:
    """Encode a 4-bit nibble into a Hamming(cr+4,4) codeword.

    Uses the MSB-first wire format expected by _hamming_decode.
    """
    d = bits_msb(nibble, 4)  # [MSB, b2, b1, LSB]
    # Wire format: data bits at positions 3,2,1,0 of codeword (MSB-first)
    # So data bits (MSB-first): [codeword[3], codeword[2], codeword[1], codeword[0]]
    # Therefore codeword = [LSB, b1, b2, MSB, parity...]
    # where LSB=d[3], b1=d[2], b2=d[1], MSB=d[0]

    c0 = d[3]  # LSB
    c1 = d[2]  # b1
    c2 = d[1]  # b2
    c3 = d[0]  # MSB

    p0 = c0 ^ c1 ^ c2  # s0 parity: bits[0]^bits[1]^bits[2]
    p1 = c1 ^ c2 ^ c3  # s1 parity: bits[1]^bits[2]^bits[3]
    p2 = c0 ^ c1 ^ c3  # s2 parity: bits[0]^bits[1]^bits[3]

    if cr == 1:
        parity = [c0 ^ c1 ^ c2 ^ c3]
    elif cr == 2:
        parity = [p0, p1]
    elif cr == 3:
        parity = [p0, p1, p2]
    elif cr == 4:
        parity = [p0, p1, p2, c0 ^ c1 ^ c2 ^ c3 ^ p0 ^ p1 ^ p2]
    else:
        raise ValueError(f"Invalid CR: {cr}")

    return int_msb([c0, c1, c2, c3] + parity)


def test_hamming_roundtrip_clean():
    """No errors: decode(encode(nib)) == nib for all CR values."""
    for cr in [1, 2, 3, 4]:
        for nib in range(16):
            cw = _hamming_encode_msb(nib, cr)
            decoded = _hamming_decode(cw, cr)
            assert decoded == nib, f"CR{cr} nib={nib:04b}: got {decoded:04b}"


def test_hamming_cr3_single_error():
    """CR 4/7 corrects single-bit errors in any position."""
    for nib in range(16):
        cw = _hamming_encode_msb(nib, 3)
        cw_bits = bits_msb(cw, 7)
        for err_pos in range(7):
            flipped = cw_bits.copy()
            flipped[err_pos] ^= 1
            cw_err = int_msb(flipped)
            decoded = _hamming_decode(cw_err, 3)
            assert decoded == nib, f"CR3 nib={nib} bit {err_pos} flipped: expected {nib}, got {decoded}"


def test_hamming_cr4_double_error_detect():
    """A double-bit error touching a data bit is never silently corrected."""
    for nib in range(16):
        cw = _hamming_encode_msb(nib, 4)
        cw_bits = bits_msb(cw, 8)
        for a in range(8):
            for b in range(a + 1, 8):
                if a >= 4 and b >= 4:
                    continue
                flipped = cw_bits.copy()
                flipped[a] ^= 1
                flipped[b] ^= 1
                cw_err = int_msb(flipped)
                decoded = _hamming_decode(cw_err, 4)
                assert decoded != nib, (
                    f"CR4 corrected a double-bit error: nib={nib}, "
                    f"bits {a},{b}"
                )


# ---------------------------------------------------------------------------
# Deinterleave
# ---------------------------------------------------------------------------

def test_deinterleave_inverts_the_interleaver():
    """The deinterleaver is the exact inverse of the interleaver."""
    from liblora.common import gray_decode, hamming_encode
    from liblora.mod import _interleave_block

    for sf in (7, 8, 9, 12):
        for cr in (1, 2, 3, 4):
            for data_bits, parity in ((sf, False), (sf - 2, True)):
                codewords = [hamming_encode((i * 5 + cr) % 16, cr)
                             for i in range(data_bits)]
                symbols = _interleave_block(codewords, data_bits, cr + 4, sf,
                                            add_parity=parity)
                values = [gray_decode(int(s) // 4 if parity else int(s))
                          for s in symbols]
                got = _deinterleave(values, data_bits, cr)
                decoded = [_hamming_decode(cw, cr) for cw in got]
                want = [(i * 5 + cr) % 16 for i in range(data_bits)]
                assert decoded == want


# ---------------------------------------------------------------------------
# Dewhiten
# ---------------------------------------------------------------------------

def test_dewhiten_zero_nibbles_reproduces_the_whitening_sequence():
    """Zero nibbles dewhiten to the whitening stream itself."""
    from liblora.common import WHITENING
    nibbles = [0] * 20
    out = _dewhiten(nibbles, 10)
    assert bytes(out) == WHITENING[:10]


def test_dewhiten_roundtrip():
    """Encode then decode: dewhtening is its own inverse (XOR)."""
    from liblora.common import WHITENING
    payload = bytes(range(32))
    nibbles = []
    for i, b in enumerate(payload):
        lo = (b & 0x0F) ^ (WHITENING[i] & 0x0F)
        hi = ((b >> 4) & 0x0F) ^ ((WHITENING[i] >> 4) & 0x0F)
        nibbles.extend([lo, hi])
    out = _dewhiten(nibbles, 32)
    assert bytes(out) == payload


def test_dewhiten_long_payload_roundtrip():
    """Dewhitening must cover all payload bytes up to the 255-byte maximum.

    A 64-byte sequence once left bytes 64 and up un-whitened, so long
    payloads could never decode.
    """
    from liblora.common import WHITENING
    payload = bytes((i * 7 + 3) & 0xFF for i in range(200))
    nibbles = []
    for i, b in enumerate(payload):
        lo = (b & 0x0F) ^ (WHITENING[i] & 0x0F)
        hi = ((b >> 4) & 0x0F) ^ ((WHITENING[i] >> 4) & 0x0F)
        nibbles.extend([lo, hi])
    out = _dewhiten(nibbles, 200)
    assert bytes(out) == payload


# ---------------------------------------------------------------------------
# Total symbol count (8 header + payload)
# ---------------------------------------------------------------------------

def test_total_symbol_count_sf7():
    n = total_symbol_count(7, 1, 32, True)
    assert n == 58


def test_total_symbol_count_sf12():
    n = total_symbol_count(12, 4, 32, True)
    assert n == 56


def test_total_symbol_count_monotonic():
    """More payload → more symbols."""
    for sf in [7, 12]:
        for cr in [1, 4]:
            n_small = total_symbol_count(sf, cr, 16, True)
            n_large = total_symbol_count(sf, cr, 32, True)
            assert n_large > n_small


@pytest.mark.parametrize("sf,cr,plen,expected", [
    (5, 1, 32, 78),
    (5, 4, 255, 832),
    (6, 4, 255, 696),
    (6, 1, 1, 13),
])
def test_total_symbol_count_sf5_sf6(sf, cr, plen, expected):
    assert total_symbol_count(sf, cr, plen, True) == expected


# ---------------------------------------------------------------------------
# Decimation for capture rate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fs,bw,expected", [
    (4_000_000, 125_000, 4),   # 4 MSPS, os 8
    (2_500_000, 125_000, 2),   # 2.5 MSPS, os 10 (2.5/1.0 = 2.5, not exact)
    (2_500_000, 250_000, 1),   # 2.5 MSPS, os 10
    (2_500_000, 500_000, 1),   # 2.5 MSPS, os 5
    (3_500_000, 125_000, 2),   # os 14 (28/2), not 3 (28 % 3 != 0)
    (1_000_000, 125_000, 1),   # already at target
])
def test_decimation_factor_keeps_integer_os(fs, bw, expected):
    """Decimation must leave fs/bw an integer (the demod assumes integer os)."""
    d = _decimation_factor(fs, bw)
    assert d == expected
    assert (fs / d) % bw == 0
    assert (fs / d) / bw == int((fs / d) / bw)


# ---------------------------------------------------------------------------
# Symbol-value decode entry point
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sf,bw,cr,plen", [
    (7, 125, 1, 32),
    (8, 250, 4, 7),
    (10, 500, 2, 23),
    (11, 125, 3, 32),   # LDRO
    (12, 250, 4, 17),   # LDRO
])
def test_decode_symbol_bins_roundtrip(sf, bw, cr, plen):
    """A clean symbol stream decodes to the payload and CRC."""
    payload = bytes((i * 7 + 3) & 0xFF for i in range(plen))
    syms = list(encode_symbols(payload, sf, bw * 1000.0, cr=cr))
    ldro = has_ldro(sf, bw * 1000.0)
    result = decode_symbol_bins(syms, sf, ldro=ldro)
    assert result is not None
    assert result["payload"] == payload
    assert result["crc_ok"]
    assert result["ldro"] is ldro


def test_decode_symbol_bins_takes_cr_from_header():
    payload = bytes(range(32))
    syms = list(encode_symbols(payload, 7, 125_000, cr=3))
    result = decode_symbol_bins(syms, 7)
    assert result is not None
    assert result["cr"] == 3
    assert result["payload"] == payload


def test_decode_symbol_bins_too_short_returns_none():
    syms = list(encode_symbols(bytes(range(32)), 7, 125_000, cr=1))
    assert decode_symbol_bins(syms[:7], 7) is None
    assert decode_symbol_bins(syms[:-1], 7) is None


# ---------------------------------------------------------------------------
# Input robustness — a receiver returns "no packet", it never raises
# ---------------------------------------------------------------------------

def test_preamble_runs_shorter_than_one_symbol():
    """A capture shorter than one symbol has no slots to scan."""
    N, os_ = 1 << 7, 20
    sps = N * os_
    assert _preamble_runs(np.zeros(0, dtype=np.complex64), N, os_)[0] == []
    assert _preamble_runs(
        np.zeros(sps - 1, dtype=np.complex64), N, os_
    )[0] == []


@pytest.mark.parametrize("n_sym", [0, 1, 6, 7])
def test_demodulate_short_or_truncated_input_returns_empty(n_sym):
    """Truncated/too-short IQ must yield no packet, not an exception.

    A preamble run that reaches within eight symbols of the capture end cannot
    supply the alignment window, and a capture shorter than one symbol has no
    slots at all; both must decode to nothing rather than raise.
    """
    sf, bw, cr = 7, 125, 1
    iq = encode(bytes(range(32)), sf, bw * 1000.0, cr=cr)
    sps = (1 << sf) * int(2_500_000 / (bw * 1000))
    x = iq[: n_sym * sps].astype(np.complex64)
    assert demodulate(x, sf, bw * 1000.0, fs=2_500_000.0, rf_hz=915e6) == []


def test_extract_bins_rejects_negative_start():
    """A start before the capture is a caller error, not an empty read."""
    iq = np.ones(4096, dtype=np.complex64)
    with pytest.raises(ValueError, match="start"):
        extract_bins(iq, -1, 4, 7, 125_000, 2_500_000)


@pytest.mark.parametrize("bad", [4, 13, 7.0, True, "7"])
def test_decode_symbol_bins_validates_sf(bad):
    with pytest.raises(ValueError):
        decode_symbol_bins([0] * 16, bad)


def test_decode_symbol_bins_returns_plain_bool_crc_ok():
    payload = bytes(range(32))
    syms = [np.int64(s) for s in
            encode_symbols(payload, 7, 125_000, cr=1)]
    result = decode_symbol_bins(syms, 7)
    assert result is not None
    assert result["crc_ok"] is True


@pytest.mark.parametrize("bad", [1, 0, "true", None])
def test_decode_symbol_bins_validates_ldro_bool(bad):
    with pytest.raises(ValueError):
        decode_symbol_bins([0] * 16, 11, ldro=bad)
