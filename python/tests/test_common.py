"""Unit tests for LoRa PHY primitives."""

import numpy as np
import pytest

from liblora import common
from liblora.common import (
    WHITENING,
    crc16,
    payload_crc,
    upchirp,
    bits_msb,
    int_msb,
    gray_decode,
    gray_encode,
)


def test_gray_roundtrip():
    for x in range(256):
        assert gray_decode(gray_encode(x)) == x
        assert gray_encode(gray_decode(x)) == x


def test_gray_decode_known():
    assert gray_decode(0b000) == 0b000
    assert gray_decode(0b001) == 0b001
    assert gray_decode(0b011) == 0b010
    assert gray_decode(0b010) == 0b011


def test_bits_msb_int_msb_roundtrip():
    for x in range(256):
        assert int_msb(bits_msb(x, 8)) == x


def test_crc16_known():
    assert crc16(b"123456789") == 0x31C3  # CRC-16/XMODEM (poly 0x1021, init 0)


def test_payload_crc_one_byte_is_the_byte():
    """Hardware anchor: a real SX1262 1-byte capture carries CRC = the byte.

    A Pluto TX -> RAK RX probe accepts the lone payload byte and rejects
    ``crc16(payload)``; the len 1/2 golden captures are the same fact from the
    RX direction.  This is the branch that used to be a shared encoder/decoder
    guess and no vector spanned.
    """
    assert payload_crc(b"\x5a") == 0x005A
    assert payload_crc(b"\xc3") == 0x00C3
    assert payload_crc(b"\xc3") != crc16(b"\xc3")


def test_payload_crc_two_bytes_is_the_tail():
    # Second-to-last byte in the high half, last byte in the low half.
    assert payload_crc(b"\x01\x02") == 0x0102
    assert payload_crc(b"\xff\x00") == 0xFF00


def test_payload_crc_matches_tail_xor_for_long_payloads():
    payload = bytes(range(32))
    expected = crc16(payload[:-2]) ^ payload[-1] ^ (payload[-2] << 8)
    assert payload_crc(payload) == expected
    assert payload_crc(payload) != crc16(payload)


def test_upchirp_unity_amplitude():
    for sf in [7, 10, 12]:
        N = 1 << sf
        c = upchirp(N)
        amps = np.abs(c)
        assert np.allclose(amps, 1.0, atol=1e-6)


def test_upchirp_os_length():
    N, os_val = 128, 8
    c = upchirp(N, 0, os_val)
    assert len(c) == N * os_val


def test_upchirp_symbol_shift():
    N = 128
    c0 = upchirp(N, symbol=0)
    c1 = upchirp(N, symbol=1)
    dc = np.conj(c0)
    spec0 = np.abs(np.fft.fft(c0 * dc))
    spec1 = np.abs(np.fft.fft(c1 * dc))
    assert np.argmax(spec0) == 0
    assert np.argmax(spec1) == 1


def test_whitening_length():
    assert len(WHITENING) == 255


def test_whitening_regression_locks():
    """Spot-check a few bytes the sequence must keep.

    The sequence is solved from captures (``tests/test_derivation.py``).
    These bytes are stable regression locks.
    """
    assert WHITENING[0] == 0xFF
    assert WHITENING[63] == 0x9B
    assert WHITENING[67] == 0xB9
    assert WHITENING[254] == 0x7F


def test_has_ldro_matches_sx1262_configs():
    for sf, bw_hz in [(11, 125_000), (12, 125_000), (12, 250_000)]:
        assert common.has_ldro(sf, bw_hz)
    assert not common.has_ldro(11, 250_000)
    assert not common.has_ldro(12, 500_000)
    assert common.LDRO_CONFIGS == {
        (11, 125_000), (12, 125_000), (12, 250_000)
    }


def test_total_symbol_count_known_values():
    assert common.total_symbol_count(7, 1, 32, True) == 58
    assert common.total_symbol_count(12, 4, 32, True) == 56
    assert common.total_symbol_count(5, 1, 32, True) == 78


def test_has_ldro_requires_an_exact_bandwidth():
    for bad in (124_999, 125_001, 249_999, 250_100, 499_999):
        with pytest.raises(ValueError):
            common.has_ldro(12, bad)
    assert common.has_ldro(12, 125_000.0)


@pytest.mark.parametrize("sf,bw", [
    ("7", 125_000), (True, 125_000), (7, "125000"), (7, True),
])
def test_check_sf_bw_rejects_strings_and_booleans(sf, bw):
    with pytest.raises(ValueError):
        common.check_sf_bw(sf, bw)
