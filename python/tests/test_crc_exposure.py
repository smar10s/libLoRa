"""Empirical CRC-test count for the current acceptance path.

A clean packet costs one payload-CRC test.  A packet whose header validates
but whose payload is shredded costs two tests at SF < 11 and at most six at
SF >= 11: both LDRO models on the predicted-ratio attempt, both again on the
zero retry, and both once more in the tracked pass.  The tracker runs once,
on the zero attempt; it does not run per model or per alias.  Six tests
multiply the 1/65536 per-test collision rate to 9.2e-5, under the 1e-4
false-accept target (ARCHITECTURE §5.4).
"""

from __future__ import annotations

import numpy as np
import pytest

import liblora.acquire as acq
from liblora import demod
from liblora.impair import crystal_offset
from liblora.mod import encode_symbols, modulate

FS = 2_500_000.0
RF_HZ = 915e6
PPM = 30.0
SNR_DB = 20.0


def _packet(
    sf: int, bw_khz: int, cr: int, plen: int, *, shred: bool
) -> tuple[np.ndarray, bytes]:
    rng = np.random.default_rng(sf * 1000 + bw_khz * 10 + cr)
    payload = bytes(rng.integers(0, 256, size=plen, dtype=np.uint8))
    symbols = encode_symbols(payload, sf, bw_khz * 1000.0, cr=cr)
    if shred:
        # Keep the eight-symbol header block intact; randomize payload symbols.
        rs = np.random.default_rng(99 + sf * 10 + cr)
        symbols = symbols.copy()
        symbols[8:] = rs.integers(0, 1 << sf, size=len(symbols) - 8)

    x = modulate(symbols, sf, bw_khz * 1000, fs=FS)
    x = crystal_offset(x, PPM, RF_HZ, FS)

    os_ = int(FS / (bw_khz * 1000))
    p_sig = float(np.mean(np.abs(x) ** 2))
    pad = np.zeros(4 * (1 << sf) * os_, dtype=np.complex64)
    x = np.concatenate([pad, x, pad])
    sigma = np.sqrt(p_sig * os_ / 10 ** (SNR_DB / 10) / 2)
    noise = sigma * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    return (x + noise).astype(np.complex64), payload


def _decode_counting(monkeypatch, x: np.ndarray, sf: int, bw_khz: int):
    calls: list[bool] = []
    real = demod._decode_data

    def counting(*args, **kwargs):
        calls.append(bool(kwargs["ldro"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(demod, "_decode_data", counting)
    res = acq.demodulate(x, sf, bw_khz * 1000, fs=FS, rf_hz=RF_HZ)
    return res, calls


CLEAN_CONFIGS = [
    (7, 125, 1),
    (10, 250, 2),
    (11, 125, 2),
    (12, 125, 1),
    (12, 250, 3),
    (12, 500, 1),
]


@pytest.mark.parametrize("sf,bw_khz,cr", CLEAN_CONFIGS)
def test_clean_packet_costs_one_crc_test(monkeypatch, sf, bw_khz, cr):
    x, payload = _packet(sf, bw_khz, cr, 32, shred=False)
    res, calls = _decode_counting(monkeypatch, x, sf, bw_khz)
    assert res and bytes(res[0].payload) == payload
    assert len(calls) == 1, f"clean packet used {len(calls)} CRC tests"


SHREDDED_CONFIGS = [
    (7, 125, 1, 2),
    (10, 250, 2, 2),
    (12, 500, 1, 6),
    (11, 125, 2, 6),
    (12, 125, 1, 6),
    (12, 250, 3, 6),
]


@pytest.mark.parametrize("sf,bw_khz,cr,max_tests", SHREDDED_CONFIGS)
def test_shredded_header_valid_packet_cost_is_bounded(monkeypatch, sf, bw_khz, cr,
                                                      max_tests):
    x, _payload = _packet(sf, bw_khz, cr, 32, shred=True)
    res, calls = _decode_counting(monkeypatch, x, sf, bw_khz)
    assert not res, "shredded payload unexpectedly passed CRC"
    assert len(calls) <= max_tests, (
        f"shredded packet used {len(calls)} CRC tests (max {max_tests})"
    )
