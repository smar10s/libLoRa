"""Host synthetic gate for the raw Meshtastic-like PHY matrix.

Sync 0x2B, a 16-symbol preamble, CRC on, SF7-12 / BW 125/250/500 / CR 1-4,
payloads 16-239 B.  The default subset covers every SF, BW, and CR with all
three payload lengths; ``RAWPHY=all`` runs all 72 configurations.
"""

from __future__ import annotations

import pytest

from liblora.hw import interop
from liblora.acquire import demodulate
from liblora.mod import encode

RF_HZ = 915e6
_CASES = interop.raw_phy_cases()
_IDS = [f"sf{sf}_bw{bw}_cr{cr}_len{plen}" for sf, bw, cr, plen in _CASES]


@pytest.mark.parametrize("case", _CASES, ids=_IDS)
def test_raw_phy_host_roundtrip(case):
    sf, bw, cr, plen = case
    fs = bw * 8.0
    payload = interop.interop_payload(plen)
    iq = encode(payload, sf, bw, cr=cr, fs=fs,
                sync_word=interop.RAW_SYNC_WORD,
                preamble_len=interop.RAW_PREAMBLE)
    results = demodulate(iq, sf, bw, rf_hz=RF_HZ, sync_words=[interop.RAW_SYNC_WORD], fs=fs)
    assert results
    r = results[0]
    assert r.payload == payload
    assert r.crc_ok
    assert r.preamble_len == interop.RAW_PREAMBLE
    assert r.sync_word == interop.RAW_SYNC_WORD
