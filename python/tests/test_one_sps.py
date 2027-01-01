"""Over-the-air packets received at one sample per chip.

An SX1262 sent each packet; the payload in each sidecar is what it was told
to send.  The receiver sampled at the bandwidth rate, so one sample spans a
whole chip.  At that rate, rounding the frame timing to a sample costs up to
half a chip (D7).  Half the set uses a 16-symbol preamble, so the decoder
must also find the SFD from the preamble it sees, not from a fixed count
(D11).

Each packet must decode from the first detection.  A later detection, a
few slots into a long preamble, must not rescue a packet the first one
should have found.  A sidecar with ``detection_coarse`` names an external
detection instead: there an outside detector placed the packet four noise
slots ahead of its preamble.

The ``half`` captures once decoded at only about half of their sample
shifts.  There the SFD solve placed the frame half a symbol late.  The
``far`` captures once missed at some shifts too.  There the SFD scan picked
a point far from the SFD, and the solve from there was most of a chip out.
Each must decode at every shift within a symbol's chip grid.
"""

import glob
import os

import numpy as np
import pytest

from liblora.acquire import Detection, decode_window, detect
from liblora.io import load_vector

CAPTURES = os.path.join(os.path.dirname(__file__), "..", "..", "captures",
                        "one-sps")
VECTORS = sorted(glob.glob(os.path.join(CAPTURES, "*.iq")))


def _ids(paths):
    return [os.path.basename(p)[:-3] for p in paths]


def test_the_set_is_present():
    assert len(VECTORS) == 17


@pytest.mark.parametrize("iq_path", VECTORS, ids=_ids(VECTORS))
def test_decodes_from_the_first_detection(iq_path):
    iq, meta = load_vector(iq_path)
    sf, bw, fs = meta["sf"], meta["bw_khz"] * 1000, meta["sample_rate_hz"]
    assert fs == bw
    if "detection_coarse" in meta:
        first = Detection(0, len(iq), meta["detection_coarse"], 0)
    else:
        detections = detect(iq, sf, bw, fs=fs)
        assert detections, "no detection"
        first = detections[0]
    r = decode_window(iq, first, sf, bw, rf_hz=meta["freq_hz"], fs=fs)
    assert r is not None, "no decode from the first detection"
    assert r.crc_ok
    assert r.payload.hex() == meta["payload_hex"]
    # The preamble the radio sent, measured rather than assumed.
    assert r.preamble_len == meta["preamble_len"]
    # The packet ends where the energy does, within a symbol.
    assert abs(r.end - _energy_end(iq, sf)) <= 1 << sf


HALF = [p for p in VECTORS if "_half_" in p]
FAR = [p for p in VECTORS if "_far_" in p]
# The BW125 sender makes the SFD solve's two half-symbol aliases equally
# sharp, so it kept the wrong one.  The decoder must retry the other alias.
ALIAS = [p for p in VECTORS if "_alias_" in p]


@pytest.mark.parametrize("iq_path", HALF + FAR + ALIAS,
                         ids=_ids(HALF + FAR + ALIAS))
def test_decodes_at_every_sample_shift(iq_path):
    iq, meta = load_vector(iq_path)
    sf, bw, fs = meta["sf"], meta["bw_khz"] * 1000, meta["sample_rate_hz"]
    coarse = meta["detection_coarse"]
    missed = []
    for shift in range(16):
        x = iq[shift:]
        r = decode_window(x, Detection(0, len(x), coarse, 0), sf, bw,
                          rf_hz=meta["freq_hz"], fs=fs)
        if not (r is not None and r.crc_ok
                and r.payload.hex() == meta["payload_hex"]):
            missed.append(shift)
    assert not missed, f"missed at shifts {missed}"


def test_the_half_set_is_present():
    assert len(HALF) == 2


def test_the_far_set_is_present():
    assert len(FAR) == 2


def test_the_alias_set_is_present():
    assert len(ALIAS) == 1


def _energy_end(iq, sf):
    """First sample of the first two-symbol quiet stretch after the packet."""
    n = 1 << sf
    k = max(n // 8, 1)
    pw = np.convolve(np.abs(iq) ** 2, np.ones(k) / k, "same")
    # The floor is the quietest symbol.  A capture can end inside the
    # next packet, so its tail is not always noise.
    floor = np.convolve(pw, np.ones(n) / n, "valid").min()
    loud = pw > 10 * floor
    start = int(np.argmax(loud))
    quiet = np.convolve(~loud[start:], np.ones(2 * n), "valid")
    return start + int(np.argmax(quiet >= 2 * n))


def test_covered_preamble_sf5_decodes_at_every_phase():
    """SF5 sync chirps read on the frame's fractional grid at one sample/chip.

    The preamble is replaced by unrelated chirps, so the carrier comes from
    the two sync chirps alone.  Read on the integer sample grid, their
    wrapped peak is up to 0.7 bins off at SF5 and the decode fails on the
    middle phases (11/20 decoded).
    """
    from liblora.common import upchirp
    from liblora.mod import encode_symbols, modulate

    sf, bw_khz, payload = 5, 125, bytes(range(8))
    fs_hi = 2_500_000.0
    os_hi = int(fs_hi / (bw_khz * 1000.0))
    n = 1 << sf
    syms = encode_symbols(payload, sf, bw_khz * 1000.0, cr=1)
    x = modulate(syms, sf, bw_khz * 1000.0, fs=fs_hi, preamble_len=12)
    for k, v in enumerate([3, 7, 11, 15, 19, 23, 27, 31, 5, 9, 13, 17]):
        x[k * n * os_hi:(k + 1) * n * os_hi] = upchirp(n, v, os_hi)

    missed = []
    for q in range(os_hi):
        y = np.concatenate([np.zeros(40, np.complex64),
                            x[q::os_hi].astype(np.complex64),
                            np.zeros(100, np.complex64)])
        got = []
        for det in detect(y, sf, bw_khz * 1000.0, fs=bw_khz * 1000.0):
            r = decode_window(y, det, sf, bw_khz * 1000.0, rf_hz=915e6,
                              fs=bw_khz * 1000.0)
            if r is not None and r.payload == payload and r.crc_ok:
                got.append(r)
        if not got:
            missed.append(q)
    assert not missed, f"missed sample phases {missed}"
