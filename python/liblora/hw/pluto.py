"""shesha / StyxSDR IQ capture adapter for liblora golden vectors.

Converts between shesha's packed int12/int8 wire format and liblora's
int16 interleaved ``.iq`` vectors, and drives the daemon to capture.

The shesha package is an optional dependency; it is imported lazily so the
codec functions can be used (and tested) without it.

Wire format (``iq_pack.h`` in the shesha firmware):
    12-bit: 3 bytes/sample  b0=I[7:0], b1=I[11:8]|Q[3:0]<<4, b2=Q[11:4]
    8-bit:  2 bytes/sample  b0=I[11:4], b1=Q[11:4]
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

__all__ = [
    "unpack_iq",
    "pack_iq",
    "shesha_to_vectors",
    "vectors_to_shesha",
    "capture",
]

_SIGNED_12_MAX = 2047
_SIGNED_12_MIN = -2048

logger = logging.getLogger(__name__)


def _sign12(v: np.ndarray) -> np.ndarray:
    """Interpret the low 12 bits of v as a signed 12-bit integer."""
    v = np.asarray(v).astype(np.int32) & 0xFFF
    return ((v ^ 0x800) - 0x800).astype(np.int16)


def unpack_iq(data: bytes, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack shesha wire bytes to signed 12-bit-domain I and Q (int16)."""
    s = np.frombuffer(data, dtype=np.uint8)
    if bits == 12:
        s = s[: len(s) // 3 * 3].reshape(-1, 3).astype(np.int32)
        i = s[:, 0] | ((s[:, 1] & 0x0F) << 8)
        q = (s[:, 2] << 4) | (s[:, 1] >> 4)
    elif bits == 8:
        s = s[: len(s) // 2 * 2].reshape(-1, 2).astype(np.int32)
        i = s[:, 0] << 4
        q = s[:, 1] << 4
    else:
        raise ValueError(f"unsupported bits: {bits}")
    return _sign12(i), _sign12(q)


def pack_iq(i: np.ndarray, q: np.ndarray, bits: int) -> bytes:
    """Pack signed I and Q into shesha wire bytes."""
    i = np.asarray(i).astype(np.int32) & 0xFFF
    q = np.asarray(q).astype(np.int32) & 0xFFF
    if bits == 12:
        b = np.empty((len(i), 3), dtype=np.uint8)
        b[:, 0] = i & 0xFF
        b[:, 1] = ((i >> 8) & 0x0F) | ((q & 0x0F) << 4)
        b[:, 2] = (q >> 4) & 0xFF
        return b.tobytes()
    if bits == 8:
        b = np.empty((len(i), 2), dtype=np.uint8)
        b[:, 0] = (i >> 4) & 0xFF
        b[:, 1] = (q >> 4) & 0xFF
        return b.tobytes()
    raise ValueError(f"unsupported bits: {bits}")


def shesha_to_vectors(frame) -> np.ndarray:
    """Convert an IQ frame to int16 interleaved I/Q in the 12-bit domain.

    Callers writing legacy ``.iq`` files should left-justify (``<< 4``).
    """
    i, q = unpack_iq(frame.samples, frame.bits)
    out = np.empty(2 * len(i), dtype=np.int16)
    out[0::2] = i
    out[1::2] = q
    return out


def vectors_to_shesha(iq: np.ndarray, bits: int = 12) -> bytes:
    """Scale complex IQ to full 12-bit range and pack to wire bytes."""
    iq = np.asarray(iq, dtype=np.complex64)
    peak = max(
        float(np.abs(iq.real).max()) if iq.size else 0.0,
        float(np.abs(iq.imag).max()) if iq.size else 0.0,
        1e-9,
    )
    scale = _SIGNED_12_MAX / peak
    i = np.clip(np.round(iq.real * scale), _SIGNED_12_MIN, _SIGNED_12_MAX)
    q = np.clip(np.round(iq.imag * scale), _SIGNED_12_MIN, _SIGNED_12_MAX)
    return pack_iq(i.astype(np.int32), q.astype(np.int32), bits=bits)


def capture(
    path: str,
    *,
    sf: int,
    bw: float,
    cr: int,
    lo_offset_hz: float,
    freq_hz: float,
    gain_db: float,
    duration: float,
    bits: int = 12,
    fs: float = 2_500_000,
    bw_hz: int | None = None,
    payload_hex: str | None = None,
    client=None,
    on_ready=None,
    source: str = "shesha iq-rx (liblora.hw.pluto)",
) -> dict:
    """Capture IQ from the Pluto via shesha and write ``path.iq`` + ``path.json``.

    ``bw``, ``fs``, ``freq_hz`` and ``lo_offset_hz`` are in Hz.  The RX LO is
    set ``lo_offset_hz`` above ``freq_hz`` (to keep the AD9363 DC spur off the
    signal) and the offset is removed digitally, so the saved vector is
    DC-centred.  The sidecar records the hardware readback rate, not the
    requested one; its ``bw_khz`` field stays in kHz for the capture format.

    Returns the sidecar dict.
    """
    from shesha.protocol import DaemonMode

    own = client is None
    if own:
        from shesha.client import DaemonClient

        client = DaemonClient()
        client.connect()

    prev_mode = prev_rate = prev_bw = None
    try:
        st = client.status()
        if st:
            prev_mode, prev_rate, prev_bw = (
                st[0].daemon_mode, st[0].sample_rate_hz, st[0].bw_hz,
            )

        if bw_hz is None:
            bw_hz = max(int(bw), 200_000)

        if not client.set_mode(DaemonMode.IQ):
            raise RuntimeError("set_mode failed")
        if not client.set_bw(bw_hz):
            raise RuntimeError("set_bw failed")
        if not client.set_sample_rate(int(fs)):
            raise RuntimeError("set_sample_rate failed")
        if not client.set_iq_bits(bits):
            raise RuntimeError("set_iq_bits failed")
        if not client.set_freq(int(freq_hz + lo_offset_hz)):
            raise RuntimeError("set_freq failed")
        if not client.set_agc(0):
            raise RuntimeError("set_agc failed")
        if not client.set_gain(gain_db):
            raise RuntimeError("set_gain failed")
        # A set_freq write makes the radio's DC tracker re-converge. The
        # sender starts on the first frame, so a short packet would land
        # inside that transient. Wait for the tracker to settle first.
        time.sleep(0.15)

        st = client.status()
        actual_rate = st[0].sample_rate_hz if st else int(fs)
        actual_freq = st[0].freq_hz if st else int(freq_hz + lo_offset_hz)
        actual_gain = st[0].gain_db if st else gain_db

        data = bytearray()
        ready = on_ready
        for frame in client.iq_rx(duration=duration):
            if ready is not None:
                ready()
                ready = None
            data += frame.samples

        i, q = unpack_iq(bytes(data), bits)
        n = len(i)
        x = i.astype(np.float64) + 1j * q.astype(np.float64)
        if lo_offset_hz:
            t = np.arange(n)
            x *= np.exp(2j * np.pi * lo_offset_hz * t / actual_rate)

        out = np.empty(2 * n, dtype=np.int16)
        out[0::2] = np.clip(np.round(x.real * 16), -32768, 32767)
        out[1::2] = np.clip(np.round(x.imag * 16), -32768, 32767)
        Path(path + ".iq").write_bytes(out.tobytes())

        side = {
            "source": source,
            "sf": int(sf),
            "bw_khz": bw / 1000.0,
            "cr": int(cr),
            "payload_hex": payload_hex,
            "payload_len": len(bytes.fromhex(payload_hex)) if payload_hex else None,
            "sample_rate_hz": int(actual_rate),
            "requested_sample_rate_hz": int(fs),
            "freq_hz": int(freq_hz),
            "rx_lo_hz": int(actual_freq),
            "lo_offset_hz": int(lo_offset_hz),
            "rx_gain_db": actual_gain,
            "n_samples": n,
            "bits": int(bits),
            "format": "int16_interleaved_le",
            "capture_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_ms": round(n / actual_rate * 1000) if actual_rate else 0,
        }
        Path(path + ".json").write_text(json.dumps(side, indent=2) + "\n")
        return side
    finally:
        # iq_rx() subscribes to the IQ stream but never unsubscribes.  If we
        # leave the subscription active, the daemon keeps streaming IQ frames
        # into the next client request; a subsequent transmit() then cannot
        # complete its TX config handshake (observed: 15 s capture followed by
        # a replay that emits nothing).  Unsubscribe before restoring state.
        pending = sys.exc_info()[0] is not None
        failures: list[str] = []

        def restore(name: str, fn, *args) -> None:
            try:
                if not fn(*args):
                    failures.append(name)
            except Exception as exc:
                failures.append(f"{name} ({type(exc).__name__}: {exc})")

        try:
            try:
                client.subscribe(0)
            except Exception:
                pass
            if prev_mode is not None and prev_mode != int(DaemonMode.IQ):
                restore("set_mode", client.set_mode, DaemonMode(prev_mode))
            if prev_bw:
                restore("set_bw", client.set_bw, int(prev_bw))
            if prev_rate:
                restore("set_sample_rate", client.set_sample_rate,
                        int(prev_rate))
        finally:
            if own:
                try:
                    client.disconnect()
                except Exception as exc:
                    failures.append(
                        f"disconnect ({type(exc).__name__}: {exc})"
                    )
        if failures:
            msg = (f"failed to restore Pluto daemon state: "
                   f"{', '.join(failures)}")
            if pending:
                logger.warning(msg)
            else:
                raise RuntimeError(msg)
