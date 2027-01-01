"""Hardware interop trials: Pluto TX -> RAK RX and RAK TX -> Pluto RX.

Orchestration shared by the ``hardware`` pytest gate
(``tests/test_interop_hw.py``) and the standalone ``python/tools/interop_*.py``
scripts.  ``client`` is a shesha ``DaemonClient`` and ``rak`` a
:class:`liblora.hw.rak.Rak`; both are duck-typed, so the trials are unit-tested
with fakes and do not themselves require hardware.
"""

from __future__ import annotations

import os
import random
import shutil
import tempfile
import time

import numpy as np

from liblora.acquire import demodulate
from liblora.io import load_vector
from liblora.common import SYNC_WORD
from liblora.hw.pluto import capture
from liblora.hw.rak import (
    DEFAULT_PLEN,
    GAIN_DB,
    TX_ATTEN_DB,
    configs,
    lo_offset,
    packet_seconds,
    parse_rx,
)
from liblora.hw.tx import transmit
from liblora.mod import encode

__all__ = [
    "sweep_cases",
    "raw_phy_cases",
    "interop_payload",
    "pluto_to_rak",
    "rak_to_pluto",
]

FS = 2_500_000
FREQ_HZ = 915_000_000
INTEROP_SEED = 0xC0FFEE

# A representative subset that spans the axes that matter: SF/BW/CR extremes,
# all three LDRO configs, and a mid config.  It mirrors the encoder gate's
# default specs plus low-SF/BW500 coverage.
REPRESENTATIVE = [
    (5, 125_000, 1),
    (6, 500_000, 4),
    (7, 125_000, 1),
    (7, 500_000, 4),
    (9, 250_000, 1),
    (10, 125_000, 3),
    (11, 125_000, 1),   # LDRO
    (11, 250_000, 2),
    (12, 125_000, 2),   # LDRO
    (12, 250_000, 3),   # LDRO
    (12, 500_000, 4),
]

# Max-payload cases are pinned to SF7, where 255 B is still cheap on air
# (~0.4-0.6 s at BW125, ~0.1 s at BW500) -- unlike SF12/BW125/CR4 at 14.1 s.
MAX_PAYLOAD = [(7, 125_000, 4), (7, 500_000, 1)]


def sweep_cases(full: bool | None = None) -> list[tuple[int, int, int, int]]:
    """Configs to run, as ``(sf, bw_hz, cr, payload_len)`` cases.

    Default is the representative subset at ``HWPLEN`` bytes (32) plus the
    SF7 max-payload cases.  ``full=True`` (or ``HWSWEEP=all``) sweeps all 96
    SF/BW/CR configs at ``HWPLEN``.
    """
    if full is None:
        full = os.environ.get("HWSWEEP", "").lower() == "all"
    plen = int(os.environ.get("HWPLEN", str(DEFAULT_PLEN)))
    cfgs = configs() if full else list(REPRESENTATIVE)
    cases = [(sf, bw, cr, plen) for sf, bw, cr in cfgs]
    cases += [(sf, bw, cr, 255) for sf, bw, cr in MAX_PAYLOAD]
    return cases


# Raw Meshtastic-like PHY: the network's sync byte, a 16-symbol preamble,
# CRC on, SF7-12 / BW 125/250/500 kHz / CR 1-4, payloads 16-239 B.
RAW_SYNC_WORD = 0x2B
RAW_PREAMBLE = 16
RAW_PAYLOAD_LENGTHS = (16, 127, 239)

_RAW_DEFAULT_CFGS = [
    (7, 125_000, 1), (8, 250_000, 2), (9, 500_000, 3), (10, 125_000, 4),
    (11, 250_000, 1), (12, 500_000, 2), (7, 500_000, 4), (8, 125_000, 3),
    (9, 250_000, 4), (10, 500_000, 2), (11, 125_000, 3), (12, 250_000, 1),
]


def raw_phy_cases(full: bool | None = None) -> list[tuple[int, int, int, int]]:
    """Raw Meshtastic-like configs as ``(sf, bw_hz, cr, payload_len)``.

    The default covers every SF, BW, and CR in the raw matrix with payload
    lengths cycling across 16, 127, and 239 B.  ``full=True`` (or
    ``RAWPHY=all``) sweeps all 72 SF/BW/CR configurations.
    """
    if full is None:
        full = os.environ.get("RAWPHY", "").lower() == "all"
    cfgs = ([(sf, bw, cr) for sf in range(7, 13)
             for bw in (125_000, 250_000, 500_000) for cr in range(1, 5)]
            if full else list(_RAW_DEFAULT_CFGS))
    return [(sf, bw, cr, RAW_PAYLOAD_LENGTHS[i % len(RAW_PAYLOAD_LENGTHS)])
            for i, (sf, bw, cr) in enumerate(cfgs)]


def interop_payload(plen: int, seed: int = INTEROP_SEED) -> bytes:
    """A deterministic, discriminative random payload of ``plen`` bytes.

    Random (not sequential) so the reduced-rate header block's carried nibbles
    are exercised, unlike the golden vectors' ``00 01 ...`` payloads.
    """
    rng = random.Random(seed)
    return bytes(rng.randrange(256) for _ in range(plen))


def pluto_to_rak(client, rak, sf: int, bw: int, cr: int, payload: bytes,
                 *, fs: float = FS, freq_hz: float = FREQ_HZ,
                 atten_db: float = TX_ATTEN_DB, retries: int = 4,
                 copies: int = 3, sync_word: int = SYNC_WORD,
                 preamble: int | None = None):
    """Encode ``payload``, transmit via the Pluto, require RAK decode.

    ``bw`` is in Hz.  The frame and the RAK both use ``sync_word``.
    ``preamble`` overrides the default preamble length on both sides.
    """
    cfg_kw = {"sync_word": sync_word}
    if preamble is not None:
        cfg_kw["preamble"] = preamble
    rak.configure(sf, bw, cr, payload.hex(), **cfg_kw)
    enc_kw = {"sync_word": sync_word}
    if preamble is not None:
        enc_kw["preamble_len"] = preamble
    read_t = max(6.0, 3.2 * packet_seconds(sf, bw, cr, len(payload), preamble)
                 + 5.0)
    for attempt in range(1, retries + 1):
        iq = np.tile(encode(payload, sf, bw, cr=cr, **enc_kw), copies)
        rak.s.reset_input_buffer()
        transmit(client, iq, fs=fs, freq_hz=freq_hz,
                 bw_hz=max(3 * bw, 1_000_000), atten_db=atten_db)
        client.tx_stop()
        time.sleep(0.2)
        got = parse_rx(rak.rx(read_t))
        if got is not None:
            rlen, rssi, snr, _t_us, hexstr = got
            if rlen == len(payload) and hexstr == payload.hex().upper():
                return attempt, rssi, snr
        time.sleep(0.3)
    return None


def rak_to_pluto(client, rak, sf: int, bw: int, cr: int, payload: bytes,
                 *, fs: float = FS, freq_hz: float = FREQ_HZ,
                 gain_db: float = GAIN_DB, lo_offset_hz: float | None = None,
                 tmpdir: str | None = None, retries: int = 2,
                 sync_word: int = SYNC_WORD, preamble: int | None = None):
    """Have the RAK transmit ``payload``, capture on the Pluto, decode it.

    ``bw`` is in Hz.  The RAK sends ``sync_word`` (and ``preamble`` when
    given) and the decoder accepts only that byte.

    Returns the decoded :class:`liblora.acquire.Packet` when the payload and
    CRC match, else ``None``.  Retries ``retries`` times: a first capture is
    sometimes shredded by the daemon's TX/RX startup gap.
    """
    if lo_offset_hz is None:
        lo_offset_hz = lo_offset(bw)
    dur = packet_seconds(sf, bw, cr, len(payload), preamble) + 1.0
    own = tmpdir is None
    d = tmpdir or tempfile.mkdtemp(prefix="liblora-interop-")
    path = os.path.join(d, "capture")
    try:
        cfg_kw = {"sync_word": sync_word}
        if preamble is not None:
            cfg_kw["preamble"] = preamble
        for _ in range(retries):
            rak.configure(sf, bw, cr, payload.hex(), **cfg_kw)
            capture(path, sf=sf, bw=bw, cr=cr,
                    lo_offset_hz=lo_offset_hz, freq_hz=freq_hz,
                    gain_db=gain_db, duration=dur, fs=fs,
                    bw_hz=max(2 * bw, 200_000),
                    payload_hex=payload.hex(), client=client,
                    on_ready=lambda: rak.tx_async())
            iq, meta = load_vector(path + ".iq")
            results = demodulate(iq, sf, bw, fs=meta["sample_rate_hz"], rf_hz=freq_hz, sync_words=[sync_word])
            if (results and results[0].crc_ok
                    and results[0].payload == payload):
                return results[0]
        return None
    finally:
        if own:
            shutil.rmtree(d, ignore_errors=True)
