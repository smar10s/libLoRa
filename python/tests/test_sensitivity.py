"""Sensitivity regression lock.

Locks a few key points on the AWGN PER curve to prevent decoder regressions.
Each test verifies that the decoder sustains <= 10% PER at a specific in-band
SNR, using 50 trials with deterministic seeds.  The locked levels are
conservatively above the measured 10% PER cliff (by ~1-2 dB), so normal
statistical variation does not cause flaky failures.

The tests use synthetic waveforms with per-symbol AWGN — no golden vectors,
no hardware.  They verify decoder sensitivity, not capture fidelity.
"""

import numpy as np
import pytest

from liblora.acquire import demodulate
from liblora.mod import encode as lora_encode

BW_KHZ = 125
FS = 2_500_000.0
TRIALS = 50
MAX_PER = 0.10  # 10% packet error rate threshold


def _run_trials(sf: int, cr: int, plen: int, snr_db: float,
                trials: int = TRIALS) -> float:
    """Run trials and return packet error rate."""
    # In-band AWGN: noise calibrated to the in-band SNR (signal power /
    # noise power in BW).  The per-sample noise variance accounts for the
    # oversampling ratio os = fs / BW.
    errors = 0
    N = 1 << sf
    os = int(FS / (BW_KHZ * 1000.0))
    pad = 2 * N * os

    for t in range(trials):
        rng = np.random.default_rng(42_000_000 + sf * 100_000 + cr * 10_000 + plen * 100 + t)
        payload = bytes(rng.integers(0, 256, size=plen, dtype=np.uint8))

        # Encode.
        packet = lora_encode(payload, sf, BW_KHZ * 1000.0, cr=cr, fs=FS)

        # Pad with silence.
        buf = np.zeros(pad + len(packet) + pad, dtype=np.complex64)
        buf[pad:pad + len(packet)] = packet

        # Inject in-band AWGN.
        p_signal = float(np.mean(np.abs(packet.astype(np.complex128)) ** 2))
        p_noise = p_signal * os / (10.0 ** (snr_db / 10.0))
        scale = np.sqrt(p_noise / 2.0)
        noise = (rng.standard_normal(len(buf)) + 1j * rng.standard_normal(len(buf))) * scale
        impaired = (buf.astype(np.complex128) + noise).astype(np.complex64)

        results = demodulate(impaired, sf, BW_KHZ * 1000.0, rf_hz=915e6, fs=FS)
        if not results or not results[0].crc_ok:
            errors += 1
            continue
        if bytes(results[0].payload) != payload:
            errors += 1

    return errors / trials


# --- 32 B payload, CR 1 ---
# Locked ~2 dB above the measured 10% PER cliff (in-band SNR).

@pytest.mark.parametrize("sf,snr_db", [
    (5,   1.0),
    (6,  -2.0),
    (7,  -1.0),
    (8,  -4.0),
    (9,  -7.0),
    (10, -10.0),
    (11, -13.0),
    (12, -15.0),
])
def test_sensitivity_32b_cr1(sf, snr_db):
    per = _run_trials(sf, 1, 32, snr_db)
    assert per <= MAX_PER, (
        f"SF{sf} CR1 32B at {snr_db} dB: PER={per:.2f} exceeds {MAX_PER}"
    )


# --- 32 B payload, CR 4 ---

@pytest.mark.parametrize("sf,snr_db", [
    (5,   1.0),
    (6,  -2.0),
    (7,  -1.0),
    (9,  -7.0),
    (12, -15.0),
])
def test_sensitivity_32b_cr4(sf, snr_db):
    per = _run_trials(sf, 4, 32, snr_db)
    assert per <= MAX_PER, (
        f"SF{sf} CR4 32B at {snr_db} dB: PER={per:.2f} exceeds {MAX_PER}"
    )


# --- 255 B payload, CR 1 ---

@pytest.mark.parametrize("sf,snr_db", [
    (5,   2.0),
    (6,  -1.0),
    (7,  -1.0),
    (9,  -7.0),
    (12, -15.0),
])
def test_sensitivity_255b_cr1(sf, snr_db):
    per = _run_trials(sf, 1, 255, snr_db)
    assert per <= MAX_PER, (
        f"SF{sf} CR1 255B at {snr_db} dB: PER={per:.2f} exceeds {MAX_PER}"
    )
