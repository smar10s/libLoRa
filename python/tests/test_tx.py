"""Tests for the shesha IQ transmit path (liblora.hw.tx)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from liblora.hw.tx import transmit

_REPO = Path(__file__).resolve().parents[2]
for _cand in (_REPO / "shesha" / "client",
              _REPO.parent / "shesha" / "client"):
    if _cand.is_dir():
        sys.path.insert(0, str(_cand))
try:
    from shesha.client import PushResult
    from shesha.protocol import DaemonMode

    HAVE_SHESHA = True
except ImportError:  # pragma: no cover
    HAVE_SHESHA = False

needs_shesha = pytest.mark.skipif(not HAVE_SHESHA, reason="shesha not available")


class _Stats:
    def __init__(self, tx_active=False, iq_active=False):
        self.tx_active = tx_active
        self.iq_active = iq_active


class _FakeClient:
    def __init__(self, retries=0, stats=None, fail=None,
                 retry_forever=False):
        self.retries = retries
        self.calls = []
        self.chunks = []
        self.stats = list(stats or [])
        self.fail = fail
        self.retry_forever = retry_forever
        self.stopped = 0

    def set_mode(self, m):
        self.calls.append(("mode", int(m)))
        return self.fail != "set_mode"

    def set_iq_bits(self, b):
        self.calls.append(("bits", b))
        return self.fail != "set_iq_bits"

    def set_sample_rate(self, r):
        self.calls.append(("sr", r))
        return self.fail != "set_sample_rate"

    def set_bw(self, b):
        self.calls.append(("bw", b))
        return self.fail != "set_bw"

    def set_freq(self, f):
        self.calls.append(("freq", f))
        return self.fail != "set_freq"

    def set_tx_atten(self, a):
        self.calls.append(("att", a))
        return self.fail != "set_tx_atten"

    def iq_tx_stream_data(self, data):
        if self.retry_forever or self.retries > 0:
            if self.retries > 0:
                self.retries -= 1
            return PushResult.RETRY
        self.chunks.append(data)
        return PushResult.OK

    def iq_tx_stream_end(self):
        self.calls.append(("end",))
        return self.fail != "iq_tx_stream_end"

    def tx_stop(self):
        self.stopped += 1
        self.calls.append(("stop",))
        return True

    def tx_stats(self):
        self.calls.append(("stats",))
        return self.stats.pop(0) if self.stats else _Stats()


@needs_shesha
def test_transmit_configures_and_streams():
    c = _FakeClient()
    iq = np.ones(8192, dtype=np.complex64)
    n = transmit(c, iq, fs=2_500_000, freq_hz=915_000_000, bw_hz=200_000,
                 atten_db=-20.0)
    assert n == len(iq)
    assert ("mode", int(DaemonMode.IQ)) in c.calls
    assert ("sr", 2_500_000) in c.calls
    assert ("freq", 915_000_000) in c.calls
    assert ("att", -20.0) in c.calls
    assert ("end",) in c.calls
    assert len(c.chunks) == 2


@needs_shesha
def test_transmit_waits_for_drain(monkeypatch):
    import liblora.hw.tx as tx

    monkeypatch.setattr(tx.time, "sleep", lambda s: None)
    c = _FakeClient(stats=[_Stats(True, True), _Stats(True, False),
                           _Stats(False, False)])
    iq = np.ones(4096, dtype=np.complex64)
    transmit(c, iq, fs=2_500_000, freq_hz=915_000_000, bw_hz=200_000,
             atten_db=-20.0)
    end = c.calls.index(("end",))
    stats = [i for i, call in enumerate(c.calls) if call == ("stats",)]
    assert stats, "transmit returned without draining the TX stream"
    assert all(i > end for i in stats)
    assert len(stats) == 3


@needs_shesha
def test_transmit_retries_same_chunk(monkeypatch):
    import liblora.hw.tx as tx

    monkeypatch.setattr(tx.time, "sleep", lambda s: None)
    c = _FakeClient(retries=1)
    iq = np.ones(4096, dtype=np.complex64)
    n = transmit(c, iq, fs=2_500_000, freq_hz=915_000_000, bw_hz=200_000,
                 atten_db=-20.0)
    assert n == 4096
    assert len(c.chunks) == 1


@needs_shesha
def test_transmit_scales_once_across_chunks():
    from liblora.hw.pluto import unpack_iq

    iq = np.array([1 + 0j] * 4096 + [0.1 + 0j] * 4096, dtype=np.complex64)
    c = _FakeClient()
    transmit(c, iq, fs=2_500_000, freq_hz=915_000_000, bw_hz=200_000,
             atten_db=0.0, chunk=4096)
    ri0, _ = unpack_iq(c.chunks[0], 12)
    ri1, _ = unpack_iq(c.chunks[1], 12)
    assert abs(int(ri0[0])) == 2047
    assert abs(int(ri1[0])) < 300


@needs_shesha
@pytest.mark.parametrize("setter", [
    "set_mode", "set_iq_bits", "set_sample_rate", "set_bw", "set_freq",
    "set_tx_atten",
])
def test_transmit_raises_when_a_daemon_setter_fails(setter):
    c = _FakeClient(fail=setter)
    iq = np.ones(1024, dtype=np.complex64)
    with pytest.raises(RuntimeError, match=setter):
        transmit(c, iq, fs=2_500_000, freq_hz=915_000_000, bw_hz=200_000,
                 atten_db=0.0)
    assert not c.chunks


@needs_shesha
def test_transmit_times_out_retry_loop_and_stops_tx(monkeypatch):
    import liblora.hw.tx as tx

    monkeypatch.setattr(tx.time, "sleep", lambda _s: None)
    times = iter([0.0, 100.0])
    monkeypatch.setattr(tx.time, "monotonic", lambda: next(times, 100.0))
    c = _FakeClient(retry_forever=True)
    iq = np.ones(1024, dtype=np.complex64)
    with pytest.raises(RuntimeError, match="timed out"):
        transmit(c, iq, fs=2_500_000, freq_hz=915_000_000, bw_hz=200_000,
                 atten_db=0.0)
    assert c.stopped == 1
    assert ("stop",) in c.calls
