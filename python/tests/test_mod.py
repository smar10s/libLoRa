"""Encoder tests.  The decoder is the oracle: every stage round-trips."""

from __future__ import annotations

import random

import numpy as np
import pytest

from liblora import acquire as acq
from liblora import demod
from liblora.acquire import demodulate
from liblora.mod import (
    _header_nibbles,
    _payload_nibbles,
    encode,
    encode_symbols,
    modulate,
)
from liblora.common import (
    crc16, gray_decode, hamming_encode, has_ldro, payload_crc,
    total_symbol_count,
)


ALL_NIBBLES = list(range(16))


@pytest.mark.parametrize("cr", [1, 2, 3, 4])
@pytest.mark.parametrize("nibble", ALL_NIBBLES)
def test_hamming_roundtrip(nibble: int, cr: int) -> None:
    assert demod._hamming_decode(hamming_encode(nibble, cr), cr) == nibble


def test_hamming_roundtrip_exhaustive_cr4():
    for nibble in ALL_NIBBLES:
        cw = hamming_encode(nibble, 4)
        # single-bit error correction
        for bit in range(8):
            assert demod._hamming_decode(cw ^ (1 << bit), 4) == nibble


def test_payload_nibbles_length():
    for n in (1, 2, 32, 255):
        payload = bytes(range(n)) if n < 256 else bytes(range(255))
        nibs = _payload_nibbles(payload, True)
        assert len(nibs) == 2 * len(payload) + 4


def test_payload_nibbles_dewhiten_roundtrip():
    payload = bytes(random.Random(1).randrange(256) for _ in range(40))
    nibs = _payload_nibbles(payload, True)
    assert bytes(demod._dewhiten(nibs, len(payload)))[: len(payload)] == payload


def test_crc_matches_lora_convention():
    payload = bytes(range(32))
    crc = crc16(payload[:-2]) ^ payload[-1] ^ (payload[-2] << 8)
    assert payload_crc(payload) == crc
    # A wrong, naive convention must not coincide.
    assert crc != crc16(payload)


@pytest.mark.parametrize("sf", range(7, 13))
@pytest.mark.parametrize("cr", [1, 2, 3, 4])
def test_header_block_carries_cr4_codewords(sf: int, cr: int) -> None:
    """The reduced-rate header block is the SX1262's exact construction.

    Its eight symbols deinterleave (at SF-2, CR4) to the five explicit-header
    nibbles followed by the first ``k = sf - 7`` payload nibbles, each Hamming
    CR4-encoded.  A GF(2) solver that only pinned the header nibbles (and used
    a full-rate predecessor model for the rest) reproduced our own decoder but
    not the SX1262's symbols; this asserts the true block-local structure.
    """
    rng = random.Random(sf * 100 + cr)
    payload = bytes(rng.randrange(256) for _ in range(23))
    header = encode_symbols(payload, sf, 125_000, cr=cr)[:8]
    header_bits = sf - 2
    values = [gray_decode((int(s) // 4) % (1 << header_bits)) for s in header]
    nibs = [demod._hamming_decode(cw, 4)
            for cw in demod._deinterleave(values, header_bits, 4)]
    expected = (_header_nibbles(23, cr, True)
                + _payload_nibbles(payload, True)[: max(sf - 7, 0)])
    assert nibs == expected


@pytest.mark.parametrize("sf", range(7, 13))
@pytest.mark.parametrize("cr", [1, 2, 3, 4])
def test_coding_chain_decodes(sf: int, cr: int):
    """Header + payload symbols decode to the payload via the decoder's chain."""
    rng = random.Random(sf * 10 + cr)
    payload = bytes(rng.randrange(256) for _ in range(23))
    header_syms, data_syms, ldro = _symbols(payload, sf, 125, cr)
    hdr = demod._decode_header(list(header_syms), sf)
    assert hdr == {"payload_len": 23, "cr": cr, "has_crc": True}
    result = demod._decode_data(
        list(data_syms), sf, cr, 23, True,
        header_bins=list(header_syms[:8]), ldro=ldro,
    )
    assert result is not None
    assert result["payload"] == payload
    assert result["crc_ok"]


@pytest.mark.parametrize(
    "sf,bw_khz,predicted_ldro",
    [
        (11, 125, True),
        (12, 125, True),
        (12, 250, True),
        (11, 250, False),
        (12, 500, False),
    ],
)
def test_decode_tries_the_predicted_ldro_model_first(
    monkeypatch, sf: int, bw_khz: int, predicted_ldro: bool
) -> None:
    """The deterministic LDRO model is the first CRC test on a clean packet.

    SX1262 LDRO is a function of (sf, bw) (docs/lora-phy.md#ldro), so trying the other model first
    spends a CRC test on every clean LDRO packet and can accept a wrong-model
    collision before the correct decode.  The other model stays as a fallback.
    """
    payload = bytes(range(32))
    iq = encode(payload, sf, bw_khz * 1000.0, cr=1, fs=2_500_000.0)
    seen: list[bool] = []
    real = demod._decode_data

    def counting(*args, **kwargs):
        seen.append(bool(kwargs["ldro"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(demod, "_decode_data", counting)
    results = demodulate(iq, sf, bw_khz * 1000.0, fs=2_500_000.0, rf_hz=915e6)

    assert results and bytes(results[0].payload) == payload
    assert seen[0] is predicted_ldro
    assert len(seen) == 1, f"clean packet used {len(seen)} CRC tests"


@pytest.mark.parametrize("sf,cr,plen", [
    (7, 1, 1), (8, 4, 2), (9, 1, 1), (11, 2, 1), (12, 3, 2),
])
def test_coding_chain_short_payloads(sf: int, cr: int, plen: int):
    """len 1 and 2 flow through the encoder/decoder chain and CRC-check.

    These lengths had no golden vector, so the decoder's sub-2-byte CRC branch
    was exercised only against the encoder it shared the guess with.  The
    hardware anchor is ``test_common.test_payload_crc_one_byte_is_the_byte``
    (and the len 1/2 interop run); this locks the round-trip.
    """
    payload = bytes(range(1, plen + 1))
    header_syms, data_syms, ldro = _symbols(payload, sf, 125, cr)
    hdr = demod._decode_header(list(header_syms), sf)
    assert hdr == {"payload_len": plen, "cr": cr, "has_crc": True}
    result = demod._decode_data(
        list(data_syms), sf, cr, plen, True,
        header_bins=list(header_syms[:8]), ldro=ldro,
    )
    assert result is not None
    assert result["payload"] == payload
    assert result["crc_ok"]


@pytest.mark.parametrize("sf,cr,plen", [
    (7, 1, 1), (8, 4, 2), (10, 3, 23), (11, 1, 32), (12, 4, 23), (12, 2, 64),
])
def test_symbol_count_matches_formula(sf: int, cr: int, plen: int) -> None:
    """Encoded symbol count equals the SX1262 time-on-air symbol count."""
    payload = bytes(range(plen))
    ldro = has_ldro(sf, 125_000)
    syms = encode_symbols(payload, sf, 125_000, cr=cr)
    assert len(syms) == total_symbol_count(sf, cr, plen, True, ldro=ldro)


def _symbols(payload, sf, bw_khz, cr):
    syms = encode_symbols(payload, sf, bw_khz * 1000.0, cr=cr)
    header_bits = sf - 2
    return syms[:8], syms[8:], has_ldro(sf, bw_khz * 1000.0)


@pytest.mark.parametrize("sf,bw,cr,plen", [
    (7, 125, 1, 17), (7, 125, 4, 40), (8, 125, 4, 23), (9, 250, 2, 17),
])
def test_waveform_roundtrip(sf: int, bw: int, cr: int, plen: int):
    """Encode -> demodulate with **no** trailing padding.

    The waveform must decode from its own samples.  A 300k-sample zero tail
    used to hide a decoder that read the 8 header symbols a second time
    (``total_symbol_count`` already counts header + payload), so this test
    deliberately appends nothing.
    """
    rng = random.Random(sf * 100 + cr)
    payload = bytes(rng.randrange(256) for _ in range(plen))
    iq = encode(payload, sf, bw * 1000.0, cr=cr)
    results = demodulate(iq, sf, bw * 1000.0, fs=2_500_000.0, rf_hz=915e6)
    assert any(r.payload == payload for r in results)


@pytest.mark.parametrize("pre", [8, 12, 16, 64])
def test_waveform_roundtrip_any_preamble(pre: int):
    """A preamble of any length decodes without the caller stating it (D11)."""
    payload = bytes(range(1, 33))
    syms = encode_symbols(payload, 12, 500_000, cr=4)
    iq = modulate(syms, 12, 500_000, fs=2_500_000, preamble_len=pre)
    results = demodulate(iq, 12, 500_000, fs=2_500_000, rf_hz=915e6)
    assert any(r.payload == payload for r in results)


@pytest.mark.parametrize("sf,bw,cr,plen", [(7, 125, 1, 17), (8, 125, 4, 23)])
def test_crc_off_is_opt_in(sf: int, bw: int, cr: int, plen: int) -> None:
    """A CRC-off frame is unverified, so it needs explicit caller consent.

    The header advertises CRC absence.  Accepting it by default would turn
    detector noise locks into false packets; the payload CRC is the final
    guard (D10).
    """
    payload = bytes((i * 7 + 3) & 0xFF for i in range(plen))
    iq = encode(payload, sf, bw * 1000.0, cr=cr, has_crc=False)

    assert demodulate(iq, sf, bw * 1000.0, fs=2_500_000.0, rf_hz=915e6) == []

    results = demodulate(iq, sf, bw * 1000.0, fs=2_500_000.0, rf_hz=915e6, allow_crc_off=True)
    top = next(r for r in results if r.payload == payload)
    assert top.has_crc is False
    assert top.crc_ok is None


@pytest.mark.parametrize("lead", [1, 3])
def test_preamble_alignment_survives_zero_prefix(lead: int):
    """A zero-padded waveform must not walk the preamble back to offset 0.

    Exact zeros dechirp to a degenerate constant argmax that used to satisfy
    the walk-back's symbol-agreement test (docs/lora-phy.md#frame-geometry), so a synthetic or C unit vector
    with leading zeros aligned the preamble to 0 and failed to decode.  Real
    captures always have noise here, which is why the trap was latent; the
    walk-back now also requires the preceding window to carry energy.
    """
    sf, bw, cr, plen = 7, 125, 1, 32
    payload = bytes(range(plen))
    iq = encode(payload, sf, bw * 1000.0, cr=cr)
    sps = (1 << sf) * int(2_500_000 / (bw * 1000))
    pad = np.zeros(lead * sps, dtype=np.complex64)
    results = demodulate(np.concatenate([pad, iq]), sf, bw * 1000.0, fs=2_500_000.0, rf_hz=915e6)
    assert any(r.payload == payload and r.crc_ok for r in results)


def test_modulate_frame_length():
    sf, bw_hz, fs = 7, 125_000.0, 2_500_000.0
    os_ = int(fs / bw_hz)
    sps = (1 << sf) * os_
    symbols = np.zeros(10, dtype=np.int64)
    iq = modulate(symbols, sf, bw_hz, fs=fs)
    # The SFD quarter is one chip short: the SX1262 data start
    # (docs/lora-phy.md#frame-geometry).
    assert len(iq) == (8 + 2 + 2) * sps + sps // 4 - os_ + 10 * sps


@pytest.mark.parametrize("pre", [8, 12, 16])
def test_modulate_preamble_places_sync(pre: int):
    """The sync chirps follow the configured preamble length."""
    sf, bw_hz, fs = 7, 125_000.0, 1_000_000.0
    os_ = int(fs / bw_hz)
    N = 1 << sf
    sps = N * os_
    symbols = encode_symbols(b"\x00", sf, 125_000, cr=1)
    iq = modulate(symbols, sf, bw_hz, fs=fs, preamble_len=pre)
    data_start = (pre + 2 + 2) * sps + sps // 4 - os_
    decoded = demodulate(iq, sf, bw_hz, fs=fs, rf_hz=915e6)
    assert decoded and decoded[0].payload == b"\x00"
    assert decoded[0].preamble_len == pre
    assert abs(decoded[0].data_start - data_start) <= 1


@pytest.mark.parametrize("sf,preamble_len", [(7, 8), (6, 12)])
def test_modulate_frame_length_with_preamble(sf, preamble_len):
    bw_hz, fs = 125_000.0, 1_000_000.0
    os_ = int(fs / bw_hz)
    sps = (1 << sf) * os_
    symbols = np.zeros(10, dtype=np.int64)
    iq = modulate(symbols, sf, bw_hz, fs=fs, preamble_len=preamble_len)
    extra = 2 * sps if sf <= 6 else 0
    assert len(iq) == ((preamble_len + 2 + 2) * sps
                       + sps // 4 - os_ + extra + 10 * sps)


def test_clean_packet_decodes_header_at_most_twice(monkeypatch):
    """A clean packet reads the header to size the payload, then once more
    inside the public symbol decode.  It must not grow beyond that."""
    payload = bytes(range(1, 33))
    sf, bw, cr = 7, 125_000.0, 1
    iq = encode(payload, sf, bw, cr=cr)
    calls = []
    demod_header = demod._decode_header
    acquire_header = acq._decode_header

    def count_demod(*args, **kwargs):
        calls.append("demod")
        return demod_header(*args, **kwargs)

    def count_acquire(*args, **kwargs):
        calls.append("acquire")
        return acquire_header(*args, **kwargs)

    monkeypatch.setattr(demod, "_decode_header", count_demod)
    monkeypatch.setattr(acq, "_decode_header", count_acquire)
    results = demodulate(iq, sf, bw, fs=2_500_000.0, rf_hz=915e6)
    assert results and results[0].payload == payload
    assert len(calls) == 2


def test_decode_candidate_decodes_through_decode_symbol_bins(monkeypatch):
    """The IQ decoder decodes the payload with the public symbol contract."""
    payload = bytes(range(1, 33))
    sf, bw, cr = 7, 125_000.0, 1
    iq = encode(payload, sf, bw, cr=cr)
    calls = []
    real = demod.decode_symbol_bins

    def counted(*args, **kwargs):
        result = real(*args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(acq, "decode_symbol_bins", counted)
    results = demodulate(iq, sf, bw, fs=2_500_000.0, rf_hz=915e6)
    assert results and results[0].payload == payload
    assert calls and calls[-1]["payload"] == payload


def test_encode_rejects_non_integer_sf():
    with pytest.raises(ValueError):
        encode_symbols(b"x" * 8, 7.0, 125_000, cr=1)
    with pytest.raises(ValueError):
        modulate(np.zeros(1, dtype=np.int64), 7.0, 125_000, fs=2_500_000)


def test_modulate_rejects_fractional_os():
    with pytest.raises(ValueError):
        modulate(np.zeros(1, dtype=np.int64), 7, 125_000.0, fs=2_100_000.0)


def test_encoder_modulator_take_keywords_after_bw():
    from inspect import Parameter, signature

    keyword_only = {
        encode_symbols: ("cr", "has_crc", "ldro"),
        encode: ("cr", "fs", "has_crc", "ldro", "sync_word", "preamble_len"),
        modulate: ("fs", "preamble_len", "sync_word"),
    }
    for fn, names in keyword_only.items():
        params = signature(fn).parameters
        for name in names:
            assert params[name].kind is Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError):
        encode_symbols(b"x", 7, 125_000, 1)
    with pytest.raises(TypeError):
        encode(b"x", 7, 125_000, 1)
    with pytest.raises(TypeError):
        modulate(np.zeros(1, dtype=np.int64), 7, 125_000, 2_500_000.0)


def test_encode_validates_params():
    with pytest.raises(ValueError):
        encode_symbols(b"x", 4, 125_000, cr=1)
    with pytest.raises(ValueError):
        encode_symbols(b"x", 7, 125_000, cr=5)
    with pytest.raises(ValueError):
        encode_symbols(b"", 7, 125_000, cr=1)
    with pytest.raises(ValueError):
        encode_symbols(b"x" * 256, 7, 125_000, cr=1)
    with pytest.raises(ValueError):
        encode_symbols(b"x", 7, 100_000, cr=1)


@pytest.mark.parametrize("bad", [1, 0, "true"])
def test_encode_symbols_validates_ldro_bool(bad):
    with pytest.raises(ValueError):
        encode_symbols(b"x", 7, 125_000, cr=1, ldro=bad)


def test_modulate_checks_preamble_len_up_front():
    with pytest.raises(ValueError):
        modulate(np.zeros(1, dtype=np.int64), 7, 125_000, fs=2_500_000,
                 preamble_len=0)
    with pytest.raises(ValueError):
        modulate(np.zeros(1, dtype=np.int64), 7, 125_000, fs=2_500_000,
                 preamble_len=-1)


@pytest.mark.parametrize("sf,bw", [
    (5, 125_000), (5, 500_000), (6, 125_000), (6, 250_000),
])
def test_forced_ldro_is_rejected_at_sf5_and_sf6(sf, bw):
    with pytest.raises(ValueError):
        encode_symbols(bytes(range(8)), sf, bw, cr=1, ldro=True)


@pytest.mark.parametrize("sf,bw", [
    (7, 125_000), (7, 500_000), (8, 125_000), (9, 250_000),
    (10, 250_000), (11, 125_000), (11, 250_000), (12, 125_000),
    (12, 250_000), (12, 500_000),
])
def test_forced_ldro_round_trips_at_sf7_to_sf12(sf, bw):
    payload = bytes(range(8))
    for ldro in (False, True):
        syms = encode_symbols(payload, sf, bw, cr=1, ldro=ldro)
        result = demod.decode_symbol_bins(list(syms), sf, ldro=ldro)
        assert result is not None
        assert result["payload"] == payload
        assert result["crc_ok"] is True
        assert result["ldro"] is ldro


def test_decode_symbol_bins_rejects_forced_ldro_at_sf5_and_sf6():
    for sf in (5, 6):
        with pytest.raises(ValueError):
            demod.decode_symbol_bins([0] * 8, sf, ldro=True)
