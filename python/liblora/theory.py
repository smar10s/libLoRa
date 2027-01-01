"""Theoretical AWGN performance bounds for non-coherent LoRa.

Closed-form symbol error rate from the non-coherent orthogonal modulation
model (Elshabrawy & Robert 2018, Afisiadis et al. 2020).  No dependency on
the decoder or encoder — pure PHY theory.

The core formula is evaluated via Gaussian quadrature on the integral
representation, not the inclusion-exclusion alternating sum.  The alternating
sum is catastrophically unstable for large N (SF >= 10) because individual
terms exceed 10^{1000} before cancelling.

The quadrature integrates the error probability directly.  Computing it as
one minus the success probability loses all precision in the tail, which is
exactly where the long-payload operating points sit.
"""

from __future__ import annotations

import numpy as np

from liblora.common import has_ldro, total_symbol_count

__all__ = ["ser_awgn", "per_awgn", "snr_sensitivity",
           "ser_inband", "per_inband", "inband_sensitivity"]

# Pre-compute quadrature nodes and weights once.
# Laguerre: 96 points for low-to-moderate SNR.
# Hermite: 96 points for high SNR (mode shifted away from 0).
_NQUAD = 96
_LAG_NODES, _LAG_WEIGHTS = np.polynomial.laguerre.laggauss(_NQUAD)
_HERM_NODES, _HERM_WEIGHTS = np.polynomial.hermite.hermgauss(_NQUAD)


# ---------------------------------------------------------------------------
# SER: non-coherent orthogonal detection over N = 2^SF tones
# ---------------------------------------------------------------------------

def _log_i0(z: np.ndarray) -> np.ndarray:
    """Log of modified Bessel function I0, stable for all z >= 0."""
    out = np.empty_like(z)
    small = z <= 50.0
    if np.any(small):
        out[small] = np.log(np.maximum(np.i0(z[small]), 1e-300))
    if np.any(~small):
        # Asymptotic: I0(z) ~ exp(z) / sqrt(2*pi*z)
        out[~small] = z[~small] - 0.5 * np.log(2.0 * np.pi * z[~small])
    return out


def _log_tail(N: int, y: np.ndarray) -> np.ndarray:
    """Log-probability that at least one of N-1 noise bins exceeds ``y``.

    Computed directly rather than as ``1 - P(all below)``.  The complement
    form loses all precision once the survival probability approaches one,
    which put a floor near 6e-4 on the symbol error rate and even made it
    non-monotonic in SNR.  Going through ``log1p``/``expm1`` keeps every
    intermediate away from the cancellation.
    """
    # u = (N-1) * log(1 - exp(-y)), the log-probability that all noise bins
    # fall below y.  u <= 0 always, and u -> 0 as y grows.
    u = (N - 1) * np.log1p(-np.exp(-y))
    # 1 - exp(u), evaluated without cancellation.
    tail = -np.expm1(u)
    return np.log(np.maximum(tail, 1e-300))


def _ser_quad(N: int, gamma_s: float) -> float:
    """Symbol error probability for non-coherent detection over N tones.

    After dechirp and DFT the signal bin is complex Gaussian with non-zero
    mean, so its squared magnitude is non-central chi-square with 2 degrees
    of freedom.  The other N-1 bins have squared magnitude Exp(1).  A symbol
    errs when any noise bin outranks the signal bin::

        SER = integral_0^inf f(y) * P(max noise bin > y) dy

    Gauss-Laguerre quadrature covers low and moderate SNR.  At high SNR the
    integrand's mass moves far from the origin, beyond the reach of the
    Laguerre nodes, so the integral switches to Gauss-Hermite centred on the
    distribution's mean.
    """
    if gamma_s < 1e-12:
        return 1.0 - 1.0 / N
    if gamma_s < 20.0:
        return _ser_laguerre(N, gamma_s)
    return _ser_hermite(N, gamma_s)


def _ser_laguerre(N: int, gamma_s: float) -> float:
    """Laguerre quadrature; the exp(-y) weight is the kernel."""
    y = _LAG_NODES
    log_integrand = _log_i0(2.0 * np.sqrt(gamma_s * y)) - gamma_s + _log_tail(N, y)
    return min(max(float(np.dot(_LAG_WEIGHTS, np.exp(log_integrand))), 0.0), 1.0)


def _ser_hermite(N: int, gamma_s: float) -> float:
    """Hermite quadrature centred on the non-central chi-square mean."""
    mu = 1.0 + gamma_s
    scale = np.sqrt(2.0) * np.sqrt(1.0 + 2.0 * gamma_s)
    y = mu + scale * _HERM_NODES

    # The density is zero below the origin, so drop those nodes.
    valid = y > 0
    if not np.any(valid):
        return 0.0
    y_v = y[valid]

    # The Hermite kernel supplies exp(-t^2); the integrand must undo it.
    t_sq = _HERM_NODES[valid] ** 2
    log_integrand = (
        -(y_v + gamma_s)
        + _log_i0(2.0 * np.sqrt(gamma_s * y_v))
        + _log_tail(N, y_v)
        + np.log(scale)
        + t_sq
    )
    result = float(np.dot(_HERM_WEIGHTS[valid], np.exp(log_integrand)))
    return min(max(result, 0.0), 1.0)


def ser_awgn(sf: int, snr_db: float) -> float:
    """Uncoded symbol error rate for non-coherent LoRa under AWGN.

    Parameters
    ----------
    sf : int
        Spreading factor (5--12).
    snr_db : float
        Per-symbol SNR in dB.  This is E_s / N_0, which equals the in-band
        SNR (signal power / noise power in BW) plus the processing gain:
        ``snr_symbol_dB = snr_bw_dB + 10*log10(2**sf)``.

    Returns
    -------
    float
        Symbol error probability in [0, 1].
    """
    if not 5 <= sf <= 12:
        raise ValueError(f"sf must be 5..12, got {sf}")
    N = 1 << sf
    gamma_s = 10.0 ** (snr_db / 10.0)
    return float(np.clip(_ser_quad(N, gamma_s), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Coded PER
# ---------------------------------------------------------------------------

def per_awgn(sf: int, cr: int, payload_len: int, snr_db: float, *,
             bw: float = 125_000, has_crc: bool = True) -> float:
    """Packet error rate for coded LoRa under AWGN.

    Parameters
    ----------
    sf : int
        Spreading factor (5--12).
    cr : int
        Coding rate index (1--4, meaning 4/5 through 4/8).
    payload_len : int
        Payload length in bytes (1--255).
    snr_db : float
        Per-symbol SNR in dB (same convention as ``ser_awgn``).
    bw : float
        Bandwidth in Hz (125000, 250000, or 500000).  Affects LDRO selection.
    has_crc : bool
        Whether the payload CRC is present.

    Returns
    -------
    float
        Packet error probability in [0, 1].

    Notes
    -----
    For CR 1 (4/5) and CR 2 (4/6) the Hamming code detects but cannot
    correct bit errors, so any symbol error is fatal.

    For CR 3 (4/7) and CR 4 (4/8) the code corrects one bit per codeword.
    Gray coding maps a single-bin symbol error to exactly one bit error.
    The diagonal interleaver spreads each symbol error across separate
    codewords, so isolated symbol errors are corrected.  A block fails
    only when two or more symbol errors hit it.

    The header (8 symbols, always CR 4/8) is modelled separately.
    """
    ldro = has_ldro(sf, bw)
    n_sym = total_symbol_count(sf, cr, payload_len, has_crc, ldro)
    ser = ser_awgn(sf, snr_db)

    # Header block: 8 symbols, CR 4/8, corrects single errors.
    p_header_ok = _block_survival(ser, 8, correctable=True)

    # Payload blocks.
    n_payload_sym = n_sym - 8
    block_len = cr + 4
    n_blocks = n_payload_sym // block_len if block_len > 0 else 0

    p_block_ok = _block_survival(ser, block_len, correctable=(cr >= 3))

    p_packet_ok = p_header_ok * (p_block_ok ** n_blocks)
    return float(np.clip(1.0 - p_packet_ok, 0.0, 1.0))


def _block_survival(ser: float, block_len: int, *, correctable: bool) -> float:
    """Probability that one interleaver block decodes correctly.

    Without FEC correction: survives only with zero symbol errors.
    With correction (CR >= 3): survives with zero or one symbol error.
    """
    p0 = (1.0 - ser) ** block_len
    if not correctable:
        return p0
    p1 = block_len * ser * (1.0 - ser) ** max(0, block_len - 1)
    return p0 + p1


# ---------------------------------------------------------------------------
# Sensitivity finder
# ---------------------------------------------------------------------------

def snr_sensitivity(sf: int, cr: int, payload_len: int, *,
                    target_per: float = 0.1,
                    bw: float = 125_000,
                    has_crc: bool = True) -> float:
    """Per-symbol SNR (dB) at which PER crosses the target.

    Uses bisection.  Accurate to 0.01 dB.

    Parameters
    ----------
    sf : int
        Spreading factor (5--12).
    cr : int
        Coding rate index (1--4).
    payload_len : int
        Payload length in bytes.
    target_per : float
        Target packet error rate (default 0.1 = 10 %).
    bw : float
        Bandwidth in Hz.
    has_crc : bool
        Whether the payload CRC is present.

    Returns
    -------
    float
        Per-symbol SNR in dB at which ``per_awgn == target_per``.
    """
    if not 0.0 < target_per < 1.0:
        raise ValueError(f"target_per must be in (0, 1), got {target_per}")

    lo, hi = -20.0, 40.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if per_awgn(sf, cr, payload_len, mid, bw=bw,
                    has_crc=has_crc) > target_per:
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.005:
            break
    return round((lo + hi) / 2.0, 2)


# ---------------------------------------------------------------------------
# In-band SNR wrappers (signal power / noise power in BW)
# ---------------------------------------------------------------------------

def _inband_to_symbol(sf: int, snr_inband_db: float) -> float:
    """Convert in-band SNR (dB) to per-symbol SNR (dB).

    Processing gain = N = 2^SF.
    """
    return snr_inband_db + 10.0 * np.log10(1 << sf)


def ser_inband(sf: int, snr_inband_db: float) -> float:
    """Uncoded SER at a given in-band SNR.

    In-band SNR = signal power / (noise power in BW).  This is the
    natural measurement convention: what a spectrum analyzer reads.
    """
    return ser_awgn(sf, _inband_to_symbol(sf, snr_inband_db))


def per_inband(sf: int, cr: int, payload_len: int, snr_inband_db: float, *,
               bw: float = 125_000, has_crc: bool = True) -> float:
    """Coded PER at a given in-band SNR; ``bw`` is in Hz."""
    return per_awgn(sf, cr, payload_len,
                    _inband_to_symbol(sf, snr_inband_db),
                    bw=bw, has_crc=has_crc)


def inband_sensitivity(sf: int, cr: int, payload_len: int, *,
                       target_per: float = 0.1,
                       bw: float = 125_000,
                       has_crc: bool = True) -> float:
    """In-band SNR (dB) at which PER crosses the target.

    ``bw`` is in Hz.  This is the number to compare with SX1262 datasheet
    sensitivity.
    """
    sym_snr = snr_sensitivity(sf, cr, payload_len,
                              target_per=target_per, bw=bw,
                              has_crc=has_crc)
    return round(sym_snr - 10.0 * np.log10(1 << sf), 2)


# ---------------------------------------------------------------------------
# Self-test: print reference values for spot-checking
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Uncoded SER vs per-symbol SNR (dB) ===")
    header = f"{'SF':>4}"
    for s in (-10, 0, 5, 10, 15, 20):
        header += f" {s:>11d} dB"
    print(header)
    for sf in range(5, 13):
        vals = [ser_awgn(sf, s) for s in (-10, 0, 5, 10, 15, 20)]
        print(f"{sf:4d} " + " ".join(f"{v:14.4e}" for v in vals))

    print()
    print("=== PER (32 B, CR 1) vs per-symbol SNR (dB) ===")
    header = f"{'SF':>4}"
    for s in (-5, 0, 5, 10, 15):
        header += f" {s:>11d} dB"
    print(header)
    for sf in range(5, 13):
        vals = [per_awgn(sf, 1, 32, s) for s in (-5, 0, 5, 10, 15)]
        print(f"{sf:4d} " + " ".join(f"{v:14.4e}" for v in vals))

    print()
    print("=== Sensitivity (per-symbol SNR dB) at 10 % PER, 32 B ===")
    print(f"{'SF':>4} {'CR1':>8} {'CR2':>8} {'CR3':>8} {'CR4':>8}")
    for sf in range(5, 13):
        vals = [snr_sensitivity(sf, cr, 32) for cr in range(1, 5)]
        print(f"{sf:4d} " + " ".join(f"{v:8.2f}" for v in vals))

    print()
    print("=== In-band sensitivity (dB) at 10 % PER, 32 B ===")
    print("    (This is the number to compare with SX1262 datasheet)")
    print(f"{'SF':>4} {'CR1':>8} {'CR2':>8} {'CR3':>8} {'CR4':>8}")
    for sf in range(5, 13):
        vals = [inband_sensitivity(sf, cr, 32) for cr in range(1, 5)]
        print(f"{sf:4d} " + " ".join(f"{v:8.2f}" for v in vals))

    print()
    print("=== PER (32 B, CR 1) vs in-band SNR (dB) ===")
    inband_snrs = [-7, -9, -11, -13, -15, -17, -19, -21]
    header = f"{'SF':>4}"
    for s in inband_snrs:
        header += f" {s:>8d} dB"
    print(header)
    for sf in range(5, 13):
        vals = [per_inband(sf, 1, 32, s) for s in inband_snrs]
        print(f"{sf:4d} " + " ".join(f"{v:11.4e}" for v in vals))

    print()
    print("=== Symbol counts (32 B, CRC, BW 125) ===")
    for sf in range(5, 13):
        for cr in (1, 4):
            ldro = has_ldro(sf, 125_000)
            n = total_symbol_count(sf, cr, 32, True, ldro)
            print(f"  SF={sf} CR={cr} LDRO={ldro!s:5s}  → {n} symbols")
