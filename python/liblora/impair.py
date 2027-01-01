"""Tier-4 software impairment injector.

Deterministic, composable impairments applied to golden IQ vectors so the
decoder can be characterized against a *known* payload without the hardware
loop.  Impairments are applied in any order and compose by chaining::

    x = tone_offset(iq, bins=0.3, N=N, bw=bw, fs=fs)
    x = time_shift(x, samples=3)
    x = sample_clock_offset(x, eps=-1e-5)
    x = awgn(x, snr_db=18.0, rng=np.random.default_rng(0))

These mirror the real-world error sources: residual carrier offset (CFO),
symbol-timing offset, TX/RX sample-clock drift (SFO), and thermal noise.  All
functions return ``complex64`` and preserve length.
"""

from __future__ import annotations

import numpy as np

from liblora.acquire import _resample


def awgn(
    iq: np.ndarray, snr_db: float, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Add complex white Gaussian noise at a target signal-to-noise ratio.

    SNR is defined over the whole capture as
    ``10*log10(mean|x|^2 / mean|n|^2)`` -- note this is *out-of-band inclusive*,
    so a capture with a low duty cycle of signal will need a higher nominal
    ``snr_db`` than the packet's in-symbol SNR.
    """
    if rng is None:
        rng = np.random.default_rng()
    x = np.asarray(iq, dtype=np.complex128)
    signal_power = float(np.mean(np.abs(x) ** 2))
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(noise_power / 2.0)
    noise = (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))) * scale
    return (x + noise).astype(np.complex64)


def tone_offset(iq: np.ndarray, bins: float, N: int, bw: float, fs: float) -> np.ndarray:
    """Apply a fractional carrier offset of ``bins`` bins of ``bw/N``.

    ``bins`` is in CFO-bin units: ``0.3`` is a sub-bin offset and ``2.0`` is a
    full-bin offset the header itself must absorb.
    """
    if bins == 0.0:
        return np.asarray(iq, dtype=np.complex64)
    freq = bins * bw / N
    n = np.arange(len(iq), dtype=np.float64)
    ramp = np.exp(2j * np.pi * freq * n / fs)
    return (np.asarray(iq, dtype=np.complex128) * ramp).astype(np.complex64)


def linear_frequency_drift(
    iq: np.ndarray, total_hz: float, fs: float,
    start: int = 0, stop: int | None = None,
) -> np.ndarray:
    """Ramp the carrier linearly by ``total_hz`` over ``[start, stop)``.

    The offset is zero before ``start``, rises linearly to ``total_hz`` at
    ``stop``, and holds after it.  Phase stays continuous, so only the
    frequency slope changes at the boundaries.  This models the total drift
    a packet sees over its own duration, not a per-sample rate.
    """
    if total_hz == 0.0:
        return np.asarray(iq, dtype=np.complex64)
    n = len(iq)
    if stop is None:
        stop = n
    if stop <= start:
        return np.asarray(iq, dtype=np.complex64).copy()
    t = (np.arange(n, dtype=np.float64) - start) / fs
    duration = (stop - start) / fs
    cycles = np.zeros(n, dtype=np.float64)
    mid = (t > 0.0) & (t < duration)
    cycles[mid] = 0.5 * total_hz * t[mid] ** 2 / duration
    tail = t >= duration
    cycles[tail] = total_hz * (t[tail] - 0.5 * duration)
    ramp = np.exp(2j * np.pi * cycles)
    return (np.asarray(iq, dtype=np.complex128) * ramp).astype(np.complex64)


def time_shift(iq: np.ndarray, samples: float) -> np.ndarray:
    """Delay the capture by a fractional number of samples (linear interp).

    Positive ``samples`` shifts the signal later in time.  Samples whose
    source time falls outside the capture are zero-filled, matching
    ``acquire._resample``'s convention.
    """
    if samples == 0.0:
        return np.asarray(iq, dtype=np.complex64)
    n = len(iq)
    idx = np.arange(n, dtype=np.float64)
    src = idx - samples
    valid = (src >= 0.0) & (src <= n - 1)
    out = np.zeros(n, dtype=np.complex64)
    x = np.asarray(iq)
    out.real[valid] = np.interp(src[valid], idx, x.real)
    out.imag[valid] = np.interp(src[valid], idx, x.imag)
    return out


def sample_clock_offset(iq: np.ndarray, eps: float) -> np.ndarray:
    """Stretch/compress the sample clock by ``(1 + eps)`` (SFO).

    Delegates to the decoder's ``_resample`` so the injector and the
    correction share one definition of the drift model.
    """
    return np.asarray(_resample(iq, eps), dtype=np.complex64)


def crystal_offset(iq: np.ndarray, ppm: float, fc: float, fs: float) -> np.ndarray:
    """Model a transmitter whose crystal runs ``ppm`` fast relative to the receiver.

    One crystal drives both the carrier and the sample clock, so a real
    offset moves both by the same fraction.  Testing either one alone
    misses that coupling.  The carrier moves by ``ppm * fc`` and the
    waveform is compressed by ``(1 + ppm)``.  ``fc`` is the RF carrier,
    not the baseband rate.

    Sign: a positive ``ppm`` raises the carrier and shortens the packet.
    The goldens sit near ``+17.5`` on this scale.
    """
    if ppm == 0.0:
        return np.asarray(iq, dtype=np.complex64)
    frac = ppm * 1e-6
    x = _resample(iq, frac)
    n = np.arange(len(x), dtype=np.float64)
    ramp = np.exp(2j * np.pi * frac * fc * n / fs)
    return (np.asarray(x, dtype=np.complex128) * ramp).astype(np.complex64)
