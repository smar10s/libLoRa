"""D3 control for the joint (timing, CFO) SFD frame-timing estimator (D7).

A frame built by :mod:`liblora.mod` has a spec-exact 12.25-symbol gap and a
carrier offset we choose, so it is a known-geometry waveform: the estimator's
output can be checked against a value known *by construction* rather than
against a decode search result (D3).  Keep the frames small -- these are
geometry tests, not a duty benchmark.
"""

import os

import numpy as np
import pytest

import liblora.acquire as acq
from liblora.acquire import (
    _frame_timing,
    _pin_chips,
    _preamble_runs,
    clock_prior,
)
from liblora.io import load_vector
from liblora.mod import encode, encode_symbols, modulate

OS = 8
PAYLOAD = bytes(range(32))


def _coarse(iq, N, os_):
    return _preamble_runs(iq, N, os_)[0][0][0]


def _frame_start(iq, coarse, N, os_):
    ft = _frame_timing(iq, coarse, N, os_)
    return (ft.preamble_start if ft.preamble_len else -1,
            int(round(ft.data_start)), ft.cfo)


def _frame(
    sf: int, bw_hz: float, cfo_hz: float = 0.0, lead: int = 0
) -> tuple[np.ndarray, float]:
    """Synthetic packet at ``cfo_hz`` carrier offset, with leading silence."""
    fs = bw_hz * OS
    syms = encode_symbols(PAYLOAD, sf, bw_hz, cr=1)
    iq = modulate(syms, sf, bw_hz, fs=fs)
    tail = np.zeros(20 * (1 << sf) * OS, dtype=np.complex64)
    iq = np.concatenate([np.zeros(lead, dtype=np.complex64), iq, tail])
    if cfo_hz:
        t = np.arange(len(iq)) / fs
        iq = iq * np.exp(2j * np.pi * cfo_hz * t)
    return iq.astype(np.complex64), fs


@pytest.mark.parametrize("sf,bw_khz", [(7, 125), (9, 250), (12, 500)])
@pytest.mark.parametrize("lead", [0, 137, 640])
def test_estimator_pins_data_start_on_known_geometry(sf, bw_khz, lead):
    """The joint estimate is sample-accurate on a frame of known geometry.

    The scan is full-rate; the decoder read pin carries the fold phase
    centre, so once the pin is removed the residual is the estimator's own
    error and must be well under a sample.  This is the D3 control that lets
    the pin be treated as a receiver convention, not an estimator correction.
    """
    iq, _fs = _frame(sf, bw_khz * 1000, lead=lead)
    N = 1 << sf
    sps = N * OS
    coarse = _coarse(iq, N, OS)
    _pre, data, _cfo = _frame_start(iq, coarse, N, OS)
    offset = int(round(_pin_chips(OS) * OS))
    true_data = lead + (49 * sps) // 4 - offset
    assert abs(data - true_data) <= 1, (
        f"sf{sf} bw{bw_khz} lead{lead}: data {data} vs true {true_data}"
    )


@pytest.mark.parametrize("sf,bw_khz", [(7, 125), (12, 500)])
@pytest.mark.parametrize("bins", [-6, -1, 0, 1, 6])
def test_estimator_cfo_is_signed(sf, bw_khz, bins):
    """The joint CFO estimate is signed and tracks a known whole-bin offset.

    The captures are all positive-offset, so the signed path has no golden
    coverage; this synthetic control is the only guard (D3).
    """
    bw = bw_khz * 1000.0
    N = 1 << sf
    iq, _fs = _frame(sf, bw, cfo_hz=bins * bw / N)
    coarse = _coarse(iq, N, OS)
    _pre, _data, cfo = _frame_start(iq, coarse, N, OS)
    assert -N / 2 <= cfo < N / 2
    assert abs(cfo - bins) <= 0.5, f"sf{sf} bins{bins}: estimated {cfo}"


def test_estimator_is_buffer_position_independent():
    """Leading silence must not move the data start (relative to the packet)."""
    sf, bw_khz = 7, 125
    N, sps = 1 << sf, (1 << sf) * OS
    base = []
    for lead in (0, 1000, 3333):
        iq, _fs = _frame(sf, bw_khz * 1000, lead=lead)
        coarse = _coarse(iq, N, OS)
        _pre, data, _cfo = _frame_start(iq, coarse, N, OS)
        base.append(data - lead)
    assert max(base) - min(base) <= 1


@pytest.mark.parametrize("preamble_len", [8, 12, 16, 64])
def test_estimator_pins_data_start_at_any_preamble_length(preamble_len):
    sf, bw_hz, os_ = 6, 125_000.0, 8
    fs = bw_hz * os_
    N = 1 << sf
    sps = N * os_
    syms = encode_symbols(PAYLOAD, sf, bw_hz, cr=1)
    iq = modulate(syms, sf, bw_hz, fs=fs, preamble_len=preamble_len)
    lead = 137
    iq = np.concatenate([np.zeros(lead, dtype=np.complex64), iq])
    coarse = _coarse(iq, N, os_)
    _pre, data, _cfo = _frame_start(iq, coarse, N, os_)
    offset = int(round(_pin_chips(os_) * os_))
    true_data = lead + ((preamble_len * 4 + 17) * sps) // 4 - offset
    assert abs(data - true_data) <= 1


def test_decode_candidate_uses_the_estimator(monkeypatch):
    """The decode path must call the joint estimator, not the coarse scan."""
    called = {"n": 0}
    orig = acq._frame_timing

    def spy(*a, **k):
        called["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(acq, "_frame_timing", spy)
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    iq, meta = load_vector(
        os.path.join(repo, "captures", "passing", "sf7_bw125_cr1.iq")
    )
    acq.demodulate(iq, int(meta["sf"]), float(meta["bw_khz"]) * 1000, fs=float(meta["sample_rate_hz"]), rf_hz=meta["freq_hz"])
    assert called["n"] > 0


@pytest.mark.parametrize("cfo_bins", [-1.4, 0.5, 1.5, 7.5])
def test_sfd_is_not_half_a_symbol_off_at_one_sample_per_chip(cfo_bins):
    """The SFD solve picks the right half-symbol at any lead and carrier.

    The joint solve reads the timing offset from two folded bins.  The fold
    covers half a symbol either way of the coarse scan's pick.  When the
    pick sits near a quarter symbol from the SFD, the fold can wrap.  The
    frame then lands half a symbol late, and the carrier half the bins off.
    A slot-aligned detection at one sample per chip, as a channelizer tile
    gives, reaches that edge.
    """
    sf, bw_hz, os_ = 7, 125_000.0, 1
    N = 1 << sf
    sps = N * os_
    syms = encode_symbols(PAYLOAD[:8], sf, bw_hz, cr=1)
    pkt = modulate(syms, sf, bw_hz, fs=bw_hz * os_)
    t = np.arange(4 * sps + len(pkt) + 40 * sps)
    bad = []
    for lead in range(0, sps, 4):
        iq = np.concatenate([np.zeros(lead + 2 * sps, np.complex64), pkt,
                             np.zeros(len(t) - lead - 2 * sps - len(pkt),
                                      np.complex64)])
        iq = (iq * np.exp(2j * np.pi * cfo_bins / N * t / os_)).astype(
            np.complex64)
        coarse = (lead // sps + 2) * sps
        _pre, data, cfo = _frame_start(iq, coarse, N, os_)
        true_data = lead + 2 * sps + (49 * sps) // 4 - _pin_chips(os_) * os_
        if abs(data - true_data) > 1 or abs(cfo - cfo_bins) > 0.5:
            bad.append((lead, data - true_data, round(cfo, 2)))
    assert not bad, f"cfo {cfo_bins}: (lead, data error, cfo) {bad}"


def test_clock_prior_uses_the_corrected_frame_on_the_alias_capture():
    """The clock prediction must use the header-resolved half-symbol alias.

    The alias capture ties the SFD sharpness aliases, so the uncorrected frame
    carries half a bin's worth of extra carrier offset.  Predicting the clock
    from that asks for a ~270 ppm resample; the corrected frame predicts ~1.4
    ppm.  The zero-offset retry hides the wrong prediction today.
    """
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    iq, meta = load_vector(
        os.path.join(repo, "captures", "one-sps",
                     "sf7_bw500_len8_pre8_alias_1.iq")
    )
    sf = int(meta["sf"])
    bw = float(meta["bw_khz"]) * 1000.0
    fs = float(meta["sample_rate_hz"])
    rf_hz = float(meta["freq_hz"])
    det = acq.detect(iq, sf, bw, fs=fs)[0]
    win = iq[det.window_start:det.window_end]
    det_iq, fs_dec, decim = acq.decimate(win, fs, bw)
    os_ = acq._oversampling(fs_dec, bw)
    N = 1 << sf
    coarse = (det.coarse - det.window_start) // decim
    ft = _frame_timing(det_iq, coarse, N, os_, acq._sfd_overhead(sf))
    assert ft.preamble_len > 0
    assert abs(ft.cfo) < 1.0, f"uncorrected carrier {ft.cfo} bins"
    eps = clock_prior(ft, sf, bw, rf_hz)
    assert abs(eps) < 1e-5, f"clock prediction {eps:+.2e} is wrong"


def test_low_snr_alias_is_resolved_from_the_header_block():
    """The header alias test must survive noise at the sensitivity edge.

    A noisy SF9/CR4/255 B frame at -10 dB: the SFD solve places the frame
    correctly, then the header block chooses the half-symbol alias.  A plain
    peak-to-mean score of the frequency-multiplied header is noise-dominated
    here and can pick a half-symbol-off alias, which moves the carrier by
    N/2 bins and fails decode.  Score the folded header dechirp instead.
    """
    sf, cr, plen = 9, 4, 255
    bw, fs = 125_000.0, 2_500_000.0
    snr_db, seed = -10.0, 94_259_054
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, size=plen, dtype=np.uint8))
    packet = encode(payload, sf, bw, cr=cr, fs=fs)
    N, os_ = 1 << sf, int(fs / bw)
    pad = 2 * N * os_
    buf = np.zeros(pad + len(packet) + pad, dtype=np.complex64)
    buf[pad:pad + len(packet)] = packet
    p_signal = float(np.mean(np.abs(packet.astype(np.complex128)) ** 2))
    p_noise = p_signal * os_ / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(p_noise / 2.0)
    noise = (rng.standard_normal(len(buf))
             + 1j * rng.standard_normal(len(buf))) * scale
    impaired = (buf.astype(np.complex128) + noise).astype(np.complex64)

    results = acq.demodulate(impaired, sf, bw, fs=fs, rf_hz=915e6)
    assert len(results) == 1
    assert results[0].crc_ok and results[0].payload == payload
    assert abs(results[0].sfo_eps) < 1e-5
