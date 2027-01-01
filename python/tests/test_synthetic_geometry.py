"""D3 control: acquisition on synthetic frames whose geometry is known exactly.

The golden captures cannot exercise every acquisition path.  Every vector was
recorded at a positive ``lo_offset_hz``, so no capture carries a negative
carrier offset, and a sign error in the CFO estimate is invisible across all
204.  A frame built by :mod:`liblora.mod` has a spec-exact 12.25-symbol gap and
a carrier offset we choose, so it is the only place that coverage exists.

This is the control D3 requires: validate the frame-timing estimator against a
waveform whose true value is known by construction, not against a decode search
result.  Keep the frames small -- these are geometry tests, not a duty benchmark.
"""

import numpy as np
import pytest

import liblora.acquire as acq
from liblora.acquire import (
    _frame_timing,
    _preamble_runs,
    decode_window,
    detect,
)
from liblora.mod import encode_symbols, modulate

OS = 8
PAYLOAD = bytes(range(32))


def _coarse(iq, N, os_):
    return _preamble_runs(iq, N, os_)[0]


def _frame_start(iq, coarse, N, os_):
    ft = _frame_timing(iq, coarse, N, os_)
    return (ft.preamble_start if ft.preamble_len else -1,
            int(round(ft.data_start)), ft.cfo)


def _frame(sf: int, bw_hz: float, cr: int, cfo_hz: float,
           payload: bytes = PAYLOAD, lead: int = 0) -> tuple[np.ndarray, float]:
    """Synthetic packet at ``cfo_hz`` carrier offset, with trailing slack.

    ``lead`` prepends silence so the preamble does not start at sample zero;
    the estimator must not depend on where in the buffer the packet sits.
    """
    fs = bw_hz * OS
    syms = encode_symbols(payload, sf, bw_hz, cr=cr)
    iq = modulate(syms, sf, bw_hz, fs=fs)
    tail = np.zeros(20 * (1 << sf) * OS, dtype=np.complex64)
    iq = np.concatenate([np.zeros(lead, dtype=np.complex64), iq, tail])
    if cfo_hz:
        t = np.arange(len(iq)) / fs
        iq = iq * np.exp(2j * np.pi * cfo_hz * t)
    return iq.astype(np.complex64), fs


# ---------------------------------------------------------------------------
# The estimator's sign
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sf,bw_khz", [(7, 125), (9, 250), (12, 500)])
@pytest.mark.parametrize("bins", [-6, -4, -1, 0, 1, 4, 6])
def test_cfo_estimate_is_signed(sf, bw_khz, bins):
    """The CFO estimate is signed and tracks the true offset.

    An FFT bin index is unsigned, so a negative offset reads as a large positive
    bin unless it is folded.  The caller turns this value into a de-rotation
    frequency, so an unfolded estimate corrects the wrong way by nearly a full
    bandwidth.  No golden capture has a negative offset, so this is the only
    guard on that path.

    The offsets are whole bins on purpose.  A fractional offset is partly
    absorbed into the preamble sample offset instead -- timing and fractional
    CFO alias (D7) -- so only a whole-bin offset isolates the estimate's sign.
    The fractional cases are covered by the round-trip tests below.
    """
    bw_hz = bw_khz * 1000.0
    N = 1 << sf
    bin_hz = bw_hz / N
    iq, _fs = _frame(sf, bw_hz, 1, bins * bin_hz, lead=1000)
    coarse = _coarse(iq, N, OS)
    assert coarse, "synthetic frame must produce a coarse lock"
    _ps, _ds, cfo_frac = _frame_start(iq, coarse[0][0], N, OS)

    assert -N / 2 <= cfo_frac < N / 2, f"cfo_frac {cfo_frac} outside signed range"
    # The joint SFD estimator is full-rate (no os-fold), so it has no
    # group-delay bias.  Allow 0.5 bins tolerance for the timing/CFO alias.
    assert abs(cfo_frac - bins) <= 0.5 + 1e-6, (
        f"cfo_frac {cfo_frac:.4f} does not track {bins} bins"
    )


@pytest.mark.parametrize("sf,bw_khz", [(7, 125), (12, 500)])
@pytest.mark.parametrize("bins", [-4.5, -0.75, 0.75, 4.5])
def test_cfo_estimate_stays_signed_at_fractional_offsets(sf, bw_khz, bins):
    """A fractional offset still yields a signed estimate, however it aliases.

    The value may split between timing and frequency, so its magnitude is not
    predictable here; the sign convention still must hold.
    """
    bw_hz = bw_khz * 1000.0
    N = 1 << sf
    iq, _fs = _frame(sf, bw_hz, 1, bins * bw_hz / N, lead=1000)
    coarse = _coarse(iq, N, OS)
    assert coarse
    _ps, _ds, cfo_frac = _frame_start(iq, coarse[0][0], N, OS)
    assert -N / 2 <= cfo_frac < N / 2, f"cfo_frac {cfo_frac} outside signed range"


def test_cfo_estimate_is_near_zero_at_zero_offset():
    """At zero carrier offset the estimate reads near zero.

    The joint SFD estimator is full-rate, with no os-fold group delay.  It
    carries no ``(os-1)/(2*os)`` chip bias at zero CFO.
    """
    for os_ in (4, 8, 16):
        sf, bw_hz = 7, 125000.0
        N = 1 << sf
        fs = bw_hz * os_
        syms = encode_symbols(PAYLOAD, sf, bw_hz, cr=1)
        iq = modulate(syms, sf, bw_hz, fs=fs)
        tail = np.zeros(20 * N * os_, dtype=np.complex64)
        iq = np.concatenate([iq, tail])
        coarse = _coarse(iq, N, os_)
        assert coarse
        _ps, _ds, cfo_frac = _frame_start(iq, coarse[0][0], N, os_)
        assert abs(cfo_frac) <= 0.5, (
            f"os={os_}: cfo_frac {cfo_frac:.4f} should be near zero at zero offset"
        )


# ---------------------------------------------------------------------------
# Round-trip through the pinned data start
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sf,bw_khz,cr,cfo_hz",
    [
        (7, 125, 1, 0.0),
        (7, 125, 1, 3000.0),
        (7, 125, 1, -5000.0),
        (9, 250, 3, 8000.0),
        (9, 250, 3, -8000.0),
        (12, 500, 4, -20000.0),
    ],
)
def test_synthetic_roundtrip_under_cfo(sf, bw_khz, cr, cfo_hz):
    """A synthetic frame decodes at the pinned data start under signed CFO.

    The captures accept a wider pin band than a synthetic frame does, because a
    residual rotation consumes the margin.  Holding both frames green is what
    keeps the pin a single constant instead of a per-frame calibration.
    """
    bw_hz = bw_khz * 1000.0
    iq, fs = _frame(sf, bw_hz, cr, cfo_hz)
    dets = detect(iq, sf, bw_hz, fs=fs)
    assert dets, f"no detection (sf{sf} bw{bw_khz} cfo{cfo_hz:+.0f})"
    pkt = decode_window(iq, dets[0], sf, bw_hz, fs=fs, rf_hz=915e6)
    assert pkt is not None, f"no decode (sf{sf} bw{bw_khz} cfo{cfo_hz:+.0f})"
    assert pkt.crc_ok
    assert pkt.payload == PAYLOAD


@pytest.mark.parametrize("lead", [0, 1000, 3333])
def test_synthetic_roundtrip_is_buffer_position_independent(lead):
    """Silence before the preamble must not move the data start.

    A capture's packet never starts at sample zero, so an estimator that only
    works at the buffer origin would pass the goldens and fail in the field.
    """
    sf, bw_hz, cr = 7, 125000.0, 1
    iq, fs = _frame(sf, bw_hz, cr, -5000.0, lead=lead)
    dets = detect(iq, sf, bw_hz, fs=fs)
    assert dets, f"no detection at lead={lead}"
    pkt = decode_window(iq, dets[0], sf, bw_hz, fs=fs, rf_hz=915e6)
    assert pkt is not None and pkt.payload == PAYLOAD and pkt.crc_ok

