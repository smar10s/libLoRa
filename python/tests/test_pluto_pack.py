"""Tests for the shesha IQ capture adapter (liblora.hw.pluto).

Codec tests (pack/unpack) run without shesha.  Capture tests use a fake
client and are skipped when the optional shesha package is unavailable.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from liblora.hw.pluto import (
    unpack_iq,
    pack_iq,
    shesha_to_vectors,
    vectors_to_shesha,
    capture,
)

_REPO = Path(__file__).resolve().parents[2]
for _cand in (_REPO / "shesha" / "client",
              _REPO.parent / "shesha" / "client"):
    if _cand.is_dir():
        sys.path.insert(0, str(_cand))
try:
    from shesha.protocol import DaemonMode

    HAVE_SHESHA = True
except ImportError:  # pragma: no cover
    HAVE_SHESHA = False

needs_shesha = pytest.mark.skipif(not HAVE_SHESHA, reason="shesha not available")


# ---------------------------------------------------------------------------
# Wire-format codec
# ---------------------------------------------------------------------------

def test_pack12_layout_matches_shesha_doc():
    # I=0x123, Q=0x456 -> b0=0x23, b1=(0x1)|(0x6<<4)=0x61, b2=0x45
    data = pack_iq(np.array([0x123]), np.array([0x456]), bits=12)
    assert data == bytes([0x23, 0x61, 0x45])


@pytest.mark.parametrize("bits", [8, 12])
@pytest.mark.parametrize("vals", [(0, 0), (2047, -2048), (-2048, 2047), (100, -100)])
def test_pack_unpack_roundtrip(bits, vals):
    i = np.array([vals[0]])
    q = np.array([vals[1]])
    if bits == 8:
        i = (i >> 4) << 4
        q = (q >> 4) << 4
    ri, rq = unpack_iq(pack_iq(i, q, bits=bits), bits=bits)
    assert int(ri[0]) == int(i[0])
    assert int(rq[0]) == int(q[0])


def test_unpack_8bit_left_justifies_to_12bit_domain():
    ri, rq = unpack_iq(bytes([0xF0, 0x80]), bits=8)
    assert int(ri[0]) == 0xF00 - 0x1000 or int(ri[0]) == -0x100  # 0xF0<<4 signed
    assert int(rq[0]) == -0x800


def test_unpack_rejects_bad_bits():
    with pytest.raises(ValueError):
        unpack_iq(b"\x00\x00", bits=16)


def test_vectors_to_shesha_scales_to_full_scale():
    iq = np.array([1 + 1j, -1 - 1j], dtype=np.complex64)
    ri, rq = unpack_iq(vectors_to_shesha(iq, bits=12), bits=12)
    assert np.abs(ri).max() == 2047
    assert np.abs(rq).max() == 2047


def test_shesha_to_vectors_interleaves_i_and_q():
    frame = SimpleNamespace(
        samples=pack_iq(np.array([100, -200]), np.array([-300, 400]), bits=12),
        bits=12,
    )
    v = shesha_to_vectors(frame)
    assert v.dtype == np.int16
    assert list(v) == [100, -300, -200, 400]


# ---------------------------------------------------------------------------
# Capture (fake client)
# ---------------------------------------------------------------------------

class _Status:
    def __init__(self, mode, rate, bw, freq, gain):
        self.daemon_mode = mode
        self.sample_rate_hz = rate
        self.bw_hz = bw
        self.freq_hz = freq
        self.gain_db = gain


class _Frame:
    def __init__(self, samples, bits, rate, ts=0.0):
        self.samples = samples
        self.bits = bits
        self.n_samples = len(samples) * 8 // bits
        self.sample_rate_hz = rate
        self.timestamp = ts


class _FakeClient:
    """Minimal stand-in for shesha.client.DaemonClient."""

    def __init__(self, *, rate_readback, freq_readback=None,
                 prev_mode=0, prev_rate=20_000_000, prev_bw=20_000_000,
                 frames=(), fail=None):
        self._mode = prev_mode
        self._rate = prev_rate
        self._bw = prev_bw
        self._freq = 915_000_000
        self._gain = 0.0
        self.rate_readback = rate_readback
        self.freq_readback = freq_readback
        self.frames = list(frames)
        self.calls = []
        self.fail = fail

    def status(self):
        return (_Status(self._mode, self._rate, self._bw, self._freq,
                        self._gain), self._mode)

    def set_mode(self, mode):
        self.calls.append(("mode", int(mode)))
        self._mode = int(mode)
        return self.fail != "set_mode"

    def set_bw(self, hz):
        self.calls.append(("bw", hz))
        self._bw = hz
        return self.fail != "set_bw"

    def set_sample_rate(self, hz):
        self.calls.append(("sr", hz))
        self._rate = self.rate_readback
        return self.fail != "set_sample_rate"

    def set_iq_bits(self, bits):
        self.calls.append(("bits", bits))
        return self.fail != "set_iq_bits"

    def set_freq(self, hz):
        self.calls.append(("freq", hz))
        self._freq = self.freq_readback if self.freq_readback is not None else hz
        return self.fail != "set_freq"

    def set_agc(self, mode):
        self.calls.append(("agc", mode))
        return self.fail != "set_agc"

    def set_gain(self, db):
        self.calls.append(("gain", db))
        self._gain = db
        return self.fail != "set_gain"

    def subscribe(self, flag):
        self.calls.append(("subscribe", flag))
        return True

    def iq_rx(self, duration=0.0):
        yield from self.frames


def _tone_frame(fs, freq_hz, n, bits=12, amp=1000):
    t = np.arange(n)
    x = np.exp(2j * np.pi * freq_hz * t / fs)
    i = np.round(x.real * amp).astype(int)
    q = np.round(x.imag * amp).astype(int)
    return _Frame(pack_iq(i, q, bits), bits, fs)


def _capture_args(tmp_path, name="v"):
    return dict(
        sf=7, bw=125_000, cr=1, lo_offset_hz=250_000,
        freq_hz=915_000_000, gain_db=0.0, duration=0.0,
        fs=2_500_000, payload_hex="00" * 32,
    )


@needs_shesha
def test_capture_records_readback_rate_not_requested(tmp_path):
    fs = 2_500_000
    c = _FakeClient(rate_readback=2_499_000,
                    frames=[_tone_frame(fs, 0.0, 1000)])
    side = capture(str(tmp_path / "v"), client=c, **_capture_args(tmp_path))
    assert side["sample_rate_hz"] == 2_499_000
    assert side["requested_sample_rate_hz"] == 2_500_000


@needs_shesha
def test_capture_shifts_lo_offset_to_dc(tmp_path):
    fs, off, n = 2_500_000, 250_000, 25_000
    c = _FakeClient(rate_readback=fs,
                    frames=[_tone_frame(fs, -off, n)])
    capture(str(tmp_path / "v"), client=c, **_capture_args(tmp_path))
    raw = np.fromfile(str(tmp_path / "v.iq"), dtype=np.int16)
    y = raw[::2] + 1j * raw[1::2]
    inc = np.angle(y[1:] * np.conj(y[:-1]))
    assert abs(float(np.mean(inc))) < 0.05, "tone not centred at DC"


@needs_shesha
def test_capture_writes_valid_sidecar_and_iq(tmp_path):
    fs = 2_500_000
    c = _FakeClient(rate_readback=fs,
                    frames=[_tone_frame(fs, 0.0, 1000)])
    side = capture(str(tmp_path / "v"), client=c, **_capture_args(tmp_path))
    meta = json.loads((tmp_path / "v.json").read_text())
    for key in ("sf", "bw_khz", "cr", "sample_rate_hz", "freq_hz",
                "n_samples", "format", "lo_offset_hz", "rx_lo_hz",
                "rx_gain_db", "payload_hex"):
        assert key in meta, f"missing sidecar key {key}"
    assert meta["n_samples"] == 1000
    assert side["n_samples"] == 1000
    raw = np.fromfile(str(tmp_path / "v.iq"), dtype=np.int16)
    assert len(raw) == 2 * 1000


@needs_shesha
def test_capture_sets_rx_lo_to_freq_plus_offset(tmp_path):
    fs, off = 2_500_000, 250_000
    c = _FakeClient(rate_readback=fs, frames=[_tone_frame(fs, 0.0, 1000)])
    capture(str(tmp_path / "v"), client=c, **_capture_args(tmp_path))
    freq_calls = [v for k, v in c.calls if k == "freq"]
    assert freq_calls == [915_000_000 + off]


@needs_shesha
def test_capture_calls_on_ready_once_after_streaming_starts(tmp_path):
    fs = 2_500_000
    state = {"yielded": 0, "ready_at": None}

    class _CountingClient(_FakeClient):
        def iq_rx(self, duration=0.0):
            for f in self.frames:
                state["yielded"] += 1
                yield f

    c = _CountingClient(rate_readback=fs,
                        frames=[_tone_frame(fs, 0.0, 500),
                                _tone_frame(fs, 0.0, 500)])

    def ready():
        state["ready_at"] = state["yielded"]

    capture(str(tmp_path / "v"), client=c, on_ready=ready,
            **_capture_args(tmp_path))
    assert state["ready_at"] == 1, "on_ready must fire after streaming starts"


@needs_shesha
def test_capture_restores_previous_mode(tmp_path):
    fs = 2_500_000
    c = _FakeClient(rate_readback=fs, prev_mode=0,
                    frames=[_tone_frame(fs, 0.0, 1000)])
    capture(str(tmp_path / "v"), client=c, **_capture_args(tmp_path))
    modes = [v for k, v in c.calls if k == "mode"]
    assert modes[0] == int(DaemonMode.IQ)
    assert modes[-1] == 0


@needs_shesha
@pytest.mark.parametrize("prev_mode", [
    int(DaemonMode.WATERFALL),
    int(DaemonMode.WIFI),
    int(DaemonMode.FM),
    int(DaemonMode.IQ),
])
def test_capture_restores_mode_then_bw_then_sample_rate(tmp_path, prev_mode):
    class _ConstrainedClient(_FakeClient):
        def set_sample_rate(self, hz):
            if self._mode != int(DaemonMode.IQ) and hz != self._bw:
                self.calls.append(("sr-rejected", hz))
                return False
            return super().set_sample_rate(hz)

    fs = 2_500_000
    c = _ConstrainedClient(rate_readback=fs, prev_mode=prev_mode,
                           prev_rate=20_000_000, prev_bw=20_000_000,
                           frames=[_tone_frame(fs, 0.0, 100)])
    capture(str(tmp_path / "v"), client=c, **_capture_args(tmp_path))
    sub_idx = max(i for i, (k, v) in enumerate(c.calls)
                  if k == "subscribe" and v == 0)
    restore = c.calls[sub_idx + 1:]
    expected = []
    if prev_mode != int(DaemonMode.IQ):
        expected.append(("mode", prev_mode))
    expected += [("bw", 20_000_000), ("sr", 20_000_000)]
    assert restore == expected


@needs_shesha
def test_capture_unsubscribes_before_restoring_state(tmp_path):
    """A live IQ subscription starves the next request.

    The client's IQ stream subscribes but never unsubscribes.  Left running,
    the daemon floods the next request with IQ frames.  A following transmit
    then never finishes its config handshake, and the replay emits nothing.
    """
    fs = 2_500_000
    c = _FakeClient(rate_readback=fs, prev_mode=0,
                    frames=[_tone_frame(fs, 0.0, 1000)])
    capture(str(tmp_path / "v"), client=c, **_capture_args(tmp_path))
    names = [k for k, _v in c.calls]
    assert ("subscribe", 0) in c.calls
    assert names.index("subscribe") < len(names) - 1 - names[::-1].index("mode")


@needs_shesha
@pytest.mark.parametrize("setter", [
    "set_mode", "set_bw", "set_sample_rate", "set_iq_bits", "set_freq",
    "set_agc", "set_gain",
])
def test_capture_raises_when_a_daemon_setter_fails(tmp_path, setter):
    fs = 2_500_000
    c = _FakeClient(rate_readback=fs, fail=setter,
                    frames=[_tone_frame(fs, 0.0, 100)])
    with pytest.raises(RuntimeError, match=setter):
        capture(str(tmp_path / "v"), client=c, **_capture_args(tmp_path))


@needs_shesha
def test_capture_raises_on_restore_failure_when_no_original_error(tmp_path):
    class _RestoreFail(_FakeClient):
        def set_bw(self, hz):
            super().set_bw(hz)
            return hz != 20_000_000

    fs = 2_500_000
    c = _RestoreFail(rate_readback=fs,
                     frames=[_tone_frame(fs, 0.0, 100)])
    with pytest.raises(RuntimeError, match="restore"):
        capture(str(tmp_path / "v"), client=c, **_capture_args(tmp_path))


@needs_shesha
def test_capture_preserves_original_error_when_restore_also_fails(
    tmp_path, caplog
):
    class _BothFail(_FakeClient):
        def set_mode(self, mode):
            super().set_mode(mode)
            return int(mode) != 0

    fs = 2_500_000
    c = _BothFail(rate_readback=fs, fail="set_freq",
                  frames=[_tone_frame(fs, 0.0, 100)])
    with caplog.at_level("WARNING"):
        with pytest.raises(RuntimeError, match="set_freq failed"):
            capture(str(tmp_path / "v"), client=c,
                    **_capture_args(tmp_path))
    assert any("restore" in rec.message.lower() for rec in caplog.records)
