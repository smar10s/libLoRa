"""Integration tests: decode the golden vectors.

The file collects two jobs: the Phase-1 32-byte gate
(``test_decode_golden_vector``) and the tier-2 255-byte set
(``test_decode_long_vector``, marker ``long``).  Both must be green.  The long
job caps each vector so a non-converging search reports a timeout rather than
hanging the run; Python is the readable oracle with no speed target, so the cap
is a hang guard, not a perf gate.
"""

import pytest

from liblora.acquire import demodulate
from liblora.io import load_vector
from liblora.common import has_ldro
from liblora.mod import encode_symbols
from tests.vector_util import (
    capture_symbols,
    decode_vector,
    require_captures,
    symbol_mismatch_indices,
    vector_path,
)

# Raises if the capture directory is empty, rather than collecting zero tests
# and reporting a green run that gated nothing.
VECTORS = require_captures()
SHORT_VECTORS = [p for p in VECTORS if "len255" not in p]
LONG_VECTORS = [p for p in VECTORS if "len255" in p]

EXPECTED_SHORT = 108
EXPECTED_LONG = 96


def test_vector_set_counts():
    """A missing or extra capture must fail the gate, not shrink it.

    A short fetch has only the 108 short vectors.  The long set must then be
    empty; if any long vector is present, all 96 must be present.
    """
    assert len(SHORT_VECTORS) == EXPECTED_SHORT
    assert len(LONG_VECTORS) in (0, EXPECTED_LONG)


@pytest.mark.long
def test_long_vector_set_counts():
    assert len(LONG_VECTORS) == EXPECTED_LONG

# Per-vector wall-clock cap for the long set: a hang guard, not a perf gate.
# It is set well above the slowest vector (~255 s) with margin for -n auto
# contention.  A timeout is reported as a timeout, not a verified failure.
LONG_TIMEOUT_S = 600

# The symbol long job re-decodes each vector (to recover the SFO estimate) and
# then runs the capture-symbol pass, so it costs more than the decode job.  Its
# own hang guard, with margin for the extra pass; still not a perf gate.
LONG_SYMBOL_TIMEOUT_S = 900


def _ids(paths: list[str]) -> list[str]:
    return [p.split("/")[-1].replace(".iq", "") for p in paths]


def _assert_decodes(iq_path: str) -> None:
    result = decode_vector(iq_path)
    assert result["decoded"], f"{iq_path}: no decode"
    assert result["match"], (
        f"{iq_path}: payload mismatch\n"
        f"  decoded: {result['payload']}\n"
        f"  expected: {result['expected']}\n"
        f"  crc_ok: {result['crc_ok']}"
    )
    assert result["crc_ok"], f"{iq_path}: CRC check failed"


@pytest.mark.parametrize("iq_path", SHORT_VECTORS, ids=_ids(SHORT_VECTORS))
def test_decode_golden_vector(iq_path: str):
    _assert_decodes(iq_path)


def test_symbol_mismatch_indices_rejects_one_bin_difference():
    sf, cr, N = 7, 1, 128
    expected = [0] * 10
    bins = list(expected)
    bins[8] = 1
    assert symbol_mismatch_indices(bins, expected, sf, cr, False, N) == [8]


def _assert_encode_symbols_match(iq_path: str) -> None:
    """Encoder symbols vs capture, FEC out of the assertion path.

    Phase 1 asserts the decoder recovers the payload; this asserts the encoder
    reproduces the captured symbols directly, so a divergence the FEC chain
    would absorb is still caught.  The decoder is run once for the sample-clock
    estimate (``sfo_eps``); ``capture_symbols`` applies it and returns the raw
    capture symbols.  The final block is skipped: the SX1262 fills padding
    differently and a decoder never reads it.
    """
    iq, meta = load_vector(iq_path)
    results = demodulate(iq, sf=meta["sf"], bw=meta["bw_khz"] * 1000, fs=meta["sample_rate_hz"], rf_hz=meta["freq_hz"])
    assert results, f"{iq_path}: no decode"
    bins, meta = capture_symbols(iq_path, eps=results[0].sfo_eps)
    expected = encode_symbols(
        bytes.fromhex(meta["payload_hex"]),
        meta["sf"], meta["bw_khz"] * 1000.0, cr=meta["cr"],
    )
    sf, cr = meta["sf"], meta["cr"]
    ldro = has_ldro(sf, meta["bw_khz"] * 1000.0)
    bad = symbol_mismatch_indices(bins, expected, sf, cr, ldro, 1 << sf)
    final_start = len(expected) - (cr + 4)
    outside = [i for i in bad if i < final_start]
    assert not outside, (
        f"{iq_path}: symbol mismatches outside the final block: {outside} "
        f"(all: {bad}, final_start={final_start})"
    )


@pytest.mark.parametrize("iq_path", SHORT_VECTORS, ids=_ids(SHORT_VECTORS))
def test_encode_symbols_match_capture(iq_path: str):
    _assert_encode_symbols_match(iq_path)


# Representative CR/LDRO spread for the header-derived-CR path: a real receiver
# is not told the CR, but every golden gate passes it from the sidecar.
NO_CR_VECTORS = [
    vector_path("sf7_bw125_cr1"),
    vector_path("sf7_bw250_cr4"),
    vector_path("sf10_bw500_cr2"),
    vector_path("sf11_bw125_cr3"),   # LDRO
    vector_path("sf12_bw250_cr4"),   # LDRO
]


@pytest.mark.parametrize("iq_path", NO_CR_VECTORS, ids=_ids(NO_CR_VECTORS))
def test_decode_without_cr_hint(iq_path: str):
    """CR must come from the header when not supplied (a real receiver's path)."""
    iq, meta = load_vector(iq_path)
    results = demodulate(iq, sf=meta["sf"], bw=meta["bw_khz"] * 1000, fs=meta["sample_rate_hz"], rf_hz=meta["freq_hz"])
    assert results and results[0].crc_ok, f"{iq_path}: no decode without CR"
    assert results[0].payload.hex().upper() == meta["payload_hex"].upper()


@pytest.mark.long
@pytest.mark.timeout(LONG_TIMEOUT_S)
@pytest.mark.parametrize("iq_path", LONG_VECTORS, ids=_ids(LONG_VECTORS))
def test_decode_long_vector(iq_path: str):
    _assert_decodes(iq_path)


@pytest.mark.long
@pytest.mark.timeout(LONG_SYMBOL_TIMEOUT_S)
@pytest.mark.parametrize("iq_path", LONG_VECTORS, ids=_ids(LONG_VECTORS))
def test_encode_symbols_match_capture_long(iq_path: str):
    _assert_encode_symbols_match(iq_path)


@pytest.mark.long
@pytest.mark.timeout(LONG_TIMEOUT_S)
@pytest.mark.parametrize("cr", [1, 2, 3, 4])
def test_whitening_derived_from_capture(cr: int):
    """A 255 B golden yields the whole whitening sequence on its own.

    The bins come from the extractor, which calls no coding-layer function.
    The code is solved from the derivation bins.  The decoder is not used.
    """
    from liblora.common import WHITENING
    from tools import derive_block_code, derive_whitening
    from tools.derivation import load_bins
    from tools.extract_derivation_bins import extract

    row = extract(vector_path(f"sf7_bw125_cr{cr}_len255"))
    code = derive_block_code.solve(load_bins())
    derived = derive_whitening.sequence_prefixes({row["path"]: row}, code)
    assert list(derived.values()) == [WHITENING]
