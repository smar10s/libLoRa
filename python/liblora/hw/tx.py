"""shesha IQ transmit path for encoder interop and vector revalidation.

Streams a complex waveform to the Pluto DAC at ``freq_hz``.  The waveform is
scaled to the full 12-bit range once (not per chunk) so chunk boundaries stay
continuous.  shesha is an optional dependency, imported lazily.
"""

from __future__ import annotations

import time

import numpy as np

from liblora.hw.pluto import pack_iq

__all__ = ["transmit"]


def _to_int12(iq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    iq = np.asarray(iq, dtype=np.complex64)
    peak = max(
        float(np.abs(iq.real).max()) if iq.size else 0.0,
        float(np.abs(iq.imag).max()) if iq.size else 0.0,
        1e-9,
    )
    scale = 2047.0 / peak
    i = np.clip(np.round(iq.real * scale), -2048, 2047).astype(np.int32)
    q = np.clip(np.round(iq.imag * scale), -2048, 2047).astype(np.int32)
    return i, q


def _wait_for_drain(client, n_samples: int, fs: float) -> None:
    """Wait until the daemon has emitted the queued IQ stream.

    The stream commands only acknowledge acceptance; the daemon emits
    asynchronously from a bounded ring.  Stopping TX or disconnecting before
    it drains truncates the packet tail, worst for the shortest waveforms.
    """
    deadline = time.monotonic() + (n_samples / fs if fs else 0.0) + 5.0
    while True:
        stats = client.tx_stats()
        if stats is None:
            raise RuntimeError("tx stats request failed")
        if not stats.tx_active and not stats.iq_active:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("timed out waiting for TX to drain")
        time.sleep(0.02)


def transmit(
    client,
    iq: np.ndarray,
    *,
    fs: float,
    freq_hz: float,
    bw_hz: float,
    atten_db: float,
    bits: int = 12,
    chunk: int = 4096,
) -> int:
    """Stream ``iq`` to the Pluto.  Returns the number of samples pushed.

    Retries a chunk on ``PushResult.RETRY`` (the daemon ring is bounded; a
    client ahead of realtime is normal), then waits for the daemon to emit
    the queued stream before returning.
    """
    from shesha.client import PushResult
    from shesha.protocol import DaemonMode

    if not client.set_mode(DaemonMode.IQ):
        raise RuntimeError("set_mode failed")
    if not client.set_iq_bits(bits):
        raise RuntimeError("set_iq_bits failed")
    if not client.set_sample_rate(int(fs)):
        raise RuntimeError("set_sample_rate failed")
    if not client.set_bw(int(bw_hz)):
        raise RuntimeError("set_bw failed")
    if not client.set_freq(int(freq_hz)):
        raise RuntimeError("set_freq failed")
    if not client.set_tx_atten(atten_db):
        raise RuntimeError("set_tx_atten failed")

    i, q = _to_int12(iq)
    n = len(i)
    pushed = 0
    deadline = time.monotonic() + max(5.0, (n / fs if fs else 0.0) + 5.0)
    try:
        for start in range(0, n, chunk):
            data = pack_iq(i[start:start + chunk], q[start:start + chunk], bits)
            while True:
                r = client.iq_tx_stream_data(data)
                if r == PushResult.OK:
                    break
                if r == PushResult.RETRY:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("timed out waiting to stream TX data")
                    time.sleep(0.005)
                    continue
                raise RuntimeError("iq tx stream error")
            pushed += min(chunk, n - start)
        if not client.iq_tx_stream_end():
            raise RuntimeError("iq_tx_stream_end failed")
        _wait_for_drain(client, n, fs)
    except Exception:
        try:
            client.tx_stop()
        except Exception:
            pass
        raise
    return pushed
