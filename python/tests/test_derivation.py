"""The shipped coding layer is what the solvers recover from captures.

Each solver reads the extracted symbol bins in ``docs/data`` and recovers one
map with no input from the library.  These tests compare each recovered map
with what the library uses.  The comparison is by behaviour where it can be:
the encoder's symbols must match what the solved maps predict.
"""

from __future__ import annotations

import random

import pytest

from liblora import common
from liblora.mod import _header_nibbles, _payload_nibbles, encode_symbols
from tools import (
    derive_block_code,
    derive_crc,
    derive_header_checksum,
    derive_ldro,
    derive_whitening,
)
from tools.derivation import VALUE_MAPS, encode_nibble, interleave_bit, load_bins


@pytest.fixture(scope="module")
def rows():
    return load_bins()


@pytest.fixture(scope="module")
def code(rows):
    return derive_block_code.solve(rows)


def test_value_map_is_unique_and_matches_gray(code):
    vm = code["value_map"]
    assert [n for n, m in vm["multi_bit_symbols"].items() if m == 0] == [vm["chosen"]]
    fn = VALUE_MAPS[vm["chosen"]]
    assert all(fn(x) == common.gray_decode(x) for x in range(1 << 12))


@pytest.mark.parametrize("cr", [1, 2, 3, 4])
def test_generator_matches(code, cr):
    assert [list(r) for r in common.hamming_generator(cr)] == code[f"cr{cr}"]["generator"]


def _predicted_block(nibbles, n, codeword_bits, generator, rule, shift=0,
                     parity=False):
    """Symbol values (before the Gray map) predicted from solved maps only."""
    values = [0] * codeword_bits
    for q, v in enumerate(nibbles):
        cw = encode_nibble(v, generator)
        for r in range(codeword_bits):
            if (cw >> r) & 1:
                values[r] |= 1 << (interleave_bit(rule, q, r, n) + shift)
    if parity:
        mask = ((1 << n) - 1) << shift
        values = [v | ((((v & mask).bit_count()) & 1) << 1) for v in values]
    return values


@pytest.mark.parametrize("sf", range(7, 13))
@pytest.mark.parametrize("cr", [1, 2, 3, 4])
def test_encoder_matches_solved_maps(code, rows, sf, cr):
    """Encoder symbols equal those built from the solved maps alone.

    The rule is solved at SF7 (and SF11/12 for LDRO).  Its form,
    ``(q - r) mod n``, is checked here at every SF the encoder produces.
    """
    header = derive_header_checksum.solve(rows, code)
    fn = VALUE_MAPS[code["value_map"]["chosen"]]
    rng = random.Random(sf * 10 + cr)
    payload = bytes(rng.randrange(256) for _ in range(40))
    symbols = [fn(int(s)) for s in encode_symbols(payload, sf, 500_000, cr=cr)]

    nibbles = _header_nibbles(len(payload), cr, True) + _payload_nibbles(payload, True)
    hn = sf - 2
    assert symbols[:8] == _predicted_block(
        nibbles[:hn], hn, 8, code["cr4"]["generator"],
        _scaled(header["interleaver"], hn), shift=2, parity=True)

    spec = code[f"cr{cr}"]
    rule = _scaled(spec["interleaver"], sf)
    width = spec["codeword_bits"]
    rest = nibbles[hn:]
    full_blocks = len(rest) // sf
    for blk in range(full_blocks):
        got = symbols[8 + blk * width: 8 + (blk + 1) * width]
        assert got == _predicted_block(rest[blk * sf:(blk + 1) * sf], sf, width,
                                       spec["generator"], rule)


def _scaled(rule, n):
    """The solved rule is ``(q - r) mod n``; restate it at another width."""
    assert (rule["a"], rule["c"]) == (1, 0)
    return {"a": 1, "b": n - 1, "c": 0}


def test_interleaver_form(code, rows):
    """Every solved width gives the same rule: symbol bit (q - r) mod n."""
    widths = [(code[f"cr{cr}"]["data_bits"], code[f"cr{cr}"]["interleaver"])
              for cr in (1, 2, 3, 4)]
    header = derive_header_checksum.solve(rows, code)
    widths.append((header["layout"]["data_bits"], header["interleaver"]))
    widths += [(c["data_bits"], c["interleaver"])
               for c in derive_ldro.solve(rows, code)["configs"]]
    for n, rule in widths:
        assert rule == {"a": 1, "b": n - 1, "c": 0}, (n, rule)


def test_header_checksum_matches(code, rows):
    spec = derive_header_checksum.solve(rows, code)
    assert spec["checksum_constant"] == [0] * 5
    masks = [int(m, 2) for m in spec["checksum_masks"]]
    for h in range(1 << 12):
        want = sum((((h & m).bit_count()) & 1) << b for b, m in enumerate(masks))
        assert common.header_checksum(h) == want


def test_crc_matches(code, rows):
    spec = derive_crc.solve(rows, code)
    assert spec["verified"] == spec["total"] and spec["total"] > 0
    assert int(spec["polynomial"], 16) == common.CRC_POLY
    rng = random.Random(3)
    for n in (1, 2, 3, 17, 255):
        data = bytes(rng.randrange(256) for _ in range(n))
        assert common.payload_crc(data) == derive_crc.crc_model(
            data, int(spec["polynomial"], 16), int(spec["init"], 16))


def test_ldro_matches(code, rows):
    for c in derive_ldro.solve(rows, code)["configs"]:
        native = common.has_ldro(c["sf"], c["bw_khz"] * 1000.0)
        assert c["reduced_layout"] is native
        assert c["data_bits"] == (c["sf"] - 2 if native else c["sf"])
        assert c["header_payload_nibbles"] == c["sf"] - 7


def test_whitening_matches(code, rows):
    crc = derive_crc.solve(rows, code)
    spec = derive_whitening.solve(rows, code, crc)
    assert spec["length"] == 255 and spec["regenerates"]
    assert not spec["prefixes_disagree"] and not spec["crc_unwhitened_mismatches"]
    assert int(spec["seed"], 16) == common.WHITENING_SEED
    assert int(spec["taps"], 16) == common.WHITENING_TAPS
    assert bytes.fromhex(spec["sequence_hex"]) == common.WHITENING
