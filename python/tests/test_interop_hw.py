"""Hardware interop gate: Pluto <-> RAK, both directions.

Two directions per config:

* ``pluto_to_rak`` — ``liblora.mod.encode`` streamed from the Pluto DAC, must be
  decoded by the RAK's SX1262 (validates the encoder against silicon).
* ``rak_to_pluto`` — the RAK transmits, the Pluto captures, and
  ``liblora.acquire.demodulate`` must recover the payload (validates the
  decoder against silicon).

The trial functions are unit-tested here with fakes (no hardware, no shesha).
The ``hardware``-marked tests run the sweep on real hardware and **fail
loudly** when shesha, a RAK, or the Pluto daemon is unavailable: a PHY change
that cannot reach hardware is unverified, and a gate that silently skips is
worse than no gate.  ``--no-hardware`` is the explicit opt-out, for working
offline only.

These tests cannot run under pytest-xdist (the one-``DaemonClient``-per-process
rule), and the guard *fails* rather than skips, so do not pass ``-n``.

Run the sweep::

    PYTHONPATH=python python -m pytest python/tests/test_interop_hw.py -m hardware

    HWSWEEP=all ...     # all 96 SF/BW/CR instead of the representative subset
    HWPLEN=255  ...     # use 255 B for the whole sweep
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from liblora.hw import interop
from liblora.mod import encode

_REPO = Path(__file__).resolve().parents[2]
for _cand in (_REPO / "shesha" / "client", _REPO.parent / "shesha" / "client"):
    if _cand.is_dir():
        sys.path.insert(0, str(_cand))


# ---------------------------------------------------------------------------
# Sweep pattern (no hardware)
# ---------------------------------------------------------------------------

def test_sweep_default_is_representative_plus_max_payload():
    cases = interop.sweep_cases(full=False)
    assert len(cases) == len(set(cases))  # no duplicates
    # All three LDRO SF/BW pairs are covered.
    pairs = {(sf, bw) for sf, bw, _cr, _plen in cases}
    assert {(11, 125_000), (12, 125_000), (12, 250_000)} <= pairs
    # At least one max-payload case, and only at low SF (cheap on air).
    max_cases = [c for c in cases if c[3] == 255]
    assert max_cases and all(sf == 7 for sf, _, _, _ in max_cases)


def test_sweep_full_covers_all_96_configs():
    cases = interop.sweep_cases(full=True)
    cfgs = {(sf, bw, cr) for sf, bw, cr, plen in cases if plen == interop.DEFAULT_PLEN}
    assert len(cfgs) == 96
    assert any(plen == 255 for *_, plen in cases)


def test_raw_phy_cases_default_covers_the_matrix():
    cases = interop.raw_phy_cases(full=False)
    assert {sf for sf, _, _, _ in cases} == set(range(7, 13))
    assert {bw for _, bw, _, _ in cases} == {125_000, 250_000, 500_000}
    assert {cr for _, _, cr, _ in cases} == {1, 2, 3, 4}
    assert {plen for *_, plen in cases} == set(interop.RAW_PAYLOAD_LENGTHS)
    assert len(cases) == len(set(cases))


def test_raw_phy_cases_full_is_all_72_configs():
    cases = interop.raw_phy_cases(full=True)
    cfgs = {(sf, bw, cr) for sf, bw, cr, _ in cases}
    assert len(cfgs) == 72
    assert len(cases) == 72
    assert {plen for *_, plen in cases} == set(interop.RAW_PAYLOAD_LENGTHS)


def test_interop_payload_deterministic_and_sized():
    p = interop.interop_payload(32)
    assert len(p) == 32
    assert p == interop.interop_payload(32)
    assert len(interop.interop_payload(255)) == 255
    assert len(set(p)) > 1, "payload must exercise the header block, not be constant"


# ---------------------------------------------------------------------------
# Trial logic (fakes: no hardware, no shesha)
# ---------------------------------------------------------------------------

class _FakeSerial:
    def reset_input_buffer(self):
        pass


class _FakeRak:
    def __init__(self, reply: bytes = b""):
        self.reply = reply
        self.s = _FakeSerial()
        self.cfg = None

    def configure(self, sf, bw, cr, payload, **kw):
        self.cfg = (sf, bw, cr, payload)
        self.kw = kw
        self.sync_word = kw.get("sync_word", 0x12)
        self.preamble = kw.get("preamble")

    def tx_async(self):
        pass

    def rx(self, timeout=5.0):
        return self.reply


class _FakeClient:
    def __init__(self):
        self.stopped = 0

    def tx_stop(self):
        self.stopped += 1


def test_pluto_to_rak_accepts_matching_payload(monkeypatch):
    payload = bytes(range(32))
    reply = f"RX 32 -41 12 1234567 {payload.hex().upper()}\r\n".encode()
    rak = _FakeRak(reply)
    sent = {}

    def fake_transmit(client, iq, **kw):
        sent["n"] = len(iq)
        return len(iq)

    monkeypatch.setattr(interop, "transmit", fake_transmit)
    out = interop.pluto_to_rak(_FakeClient(), rak, 7, 125_000, 1, payload, retries=1)
    assert out == (1, -41, 12)
    assert rak.cfg == (7, 125_000, 1, payload.hex())
    assert sent["n"] > 0


def test_pluto_to_rak_rejects_wrong_payload(monkeypatch):
    payload = bytes(range(32))
    reply = f"RX 32 -41 12 1234567 {'00' * 32}\r\n".encode()
    monkeypatch.setattr(interop, "transmit", lambda *a, **k: 0)
    monkeypatch.setattr(interop.time, "sleep", lambda _s: None)
    out = interop.pluto_to_rak(_FakeClient(), _FakeRak(reply), 7, 125_000, 1,
                               payload, retries=1)
    assert out is None


def _write_capture(path: str, payload: bytes, *, sf: int, bw: float,
                   cr: int, fs: float, sync_word: int = 0x12) -> dict:
    iq = encode(payload, sf, bw, cr=cr, sync_word=sync_word)
    out = np.empty(2 * len(iq), dtype=np.int16)
    out[0::2] = np.round(iq.real * 1000)
    out[1::2] = np.round(iq.imag * 1000)
    Path(path + ".iq").write_bytes(out.tobytes())
    Path(path + ".json").write_text(json.dumps({
        "sf": sf, "bw_khz": bw / 1000.0, "cr": cr, "sample_rate_hz": fs,
        "payload_hex": payload.hex(),
    }))
    return {"rx_gain_db": 12.0}


def test_rak_to_pluto_decodes_captured_waveform(monkeypatch, tmp_path):
    payload = bytes(range(32))

    def fake_capture(path, **kw):
        return _write_capture(path, payload, sf=kw["sf"], bw=kw["bw"],
                              cr=kw["cr"], fs=kw["fs"])

    monkeypatch.setattr(interop, "capture", fake_capture)
    rak = _FakeRak()
    res = interop.rak_to_pluto(_FakeClient(), rak, 7, 125_000, 1, payload,
                               tmpdir=str(tmp_path), lo_offset_hz=0.0)
    assert res is not None
    assert res.payload == payload
    assert res.crc_ok
    assert rak.cfg == (7, 125_000, 1, payload.hex())


def test_rak_to_pluto_reports_mismatch(monkeypatch, tmp_path):
    payload = bytes(range(32))
    other = bytes(b ^ 0xFF for b in payload)

    def fake_capture(path, **kw):
        return _write_capture(path, other, sf=kw["sf"], bw=kw["bw"],
                              cr=kw["cr"], fs=kw["fs"])

    monkeypatch.setattr(interop, "capture", fake_capture)
    res = interop.rak_to_pluto(_FakeClient(), _FakeRak(), 7, 125_000, 1, payload,
                               tmpdir=str(tmp_path), lo_offset_hz=0.0, retries=1)
    assert res is None


def test_pluto_to_rak_sends_the_sync_word(monkeypatch):
    """The Pluto waveform and the RAK carry the same sync byte."""
    payload = bytes(range(32))
    reply = f"RX 32 -41 12 1234567 {payload.hex().upper()}\r\n".encode()
    rak = _FakeRak(reply)
    sent = {}

    def fake_encode(*a, **kw):
        sent["sync_word"] = kw.get("sync_word")
        return encode(*a, **kw)

    monkeypatch.setattr(interop, "encode", fake_encode)
    monkeypatch.setattr(interop, "transmit", lambda *a, **k: 0)
    out = interop.pluto_to_rak(_FakeClient(), rak, 7, 125_000, 1, payload,
                               retries=1, sync_word=0x2B)
    assert out is not None
    assert sent["sync_word"] == 0x2B
    assert rak.sync_word == 0x2B


def test_pluto_to_rak_sends_the_preamble(monkeypatch):
    payload = bytes(range(32))
    reply = f"RX 32 -41 12 1234567 {payload.hex().upper()}\r\n".encode()
    rak = _FakeRak(reply)
    sent = {}

    def fake_encode(*a, **kw):
        sent["preamble_len"] = kw.get("preamble_len")
        return encode(*a, **kw)

    monkeypatch.setattr(interop, "encode", fake_encode)
    monkeypatch.setattr(interop, "transmit", lambda *a, **k: 0)
    out = interop.pluto_to_rak(_FakeClient(), rak, 7, 125_000, 1, payload,
                               retries=1, preamble=12)
    assert out is not None
    assert sent["preamble_len"] == 12


def test_rak_to_pluto_sends_the_preamble(monkeypatch, tmp_path):
    """The RAK transmit and capture duration both use the requested preamble."""
    payload = bytes(range(32))

    def fake_capture(path, **kw):
        return _write_capture(path, payload, sf=kw["sf"], bw=kw["bw"],
                              cr=kw["cr"], fs=kw["fs"])

    monkeypatch.setattr(interop, "capture", fake_capture)
    rak = _FakeRak()
    res = interop.rak_to_pluto(_FakeClient(), rak, 7, 125_000, 1, payload,
                               tmpdir=str(tmp_path), lo_offset_hz=0.0,
                               preamble=16)
    assert res is not None
    assert rak.preamble == 16


def test_rak_to_pluto_decodes_a_named_sync_word(monkeypatch, tmp_path):
    payload = bytes(range(32))

    def fake_capture(path, **kw):
        return _write_capture(path, payload, sf=kw["sf"], bw=kw["bw"],
                              cr=kw["cr"], fs=kw["fs"], sync_word=0x2B)

    monkeypatch.setattr(interop, "capture", fake_capture)
    rak = _FakeRak()
    res = interop.rak_to_pluto(_FakeClient(), rak, 7, 125_000, 1, payload,
                               tmpdir=str(tmp_path), lo_offset_hz=0.0,
                               sync_word=0x2B)
    assert res is not None and res.sync_word == 0x2B
    assert rak.sync_word == 0x2B


def test_rak_to_pluto_retries_transient_miss(monkeypatch, tmp_path):
    """A single missed capture (RAK/Pluto startup gap) must be retried."""
    payload = bytes(range(32))
    other = bytes(b ^ 0xFF for b in payload)
    calls = {"n": 0}

    def fake_capture(path, **kw):
        calls["n"] += 1
        p = payload if calls["n"] >= 2 else other
        return _write_capture(path, p, sf=kw["sf"], bw=kw["bw"],
                              cr=kw["cr"], fs=kw["fs"])

    monkeypatch.setattr(interop, "capture", fake_capture)
    res = interop.rak_to_pluto(_FakeClient(), _FakeRak(), 7, 125_000, 1, payload,
                               tmpdir=str(tmp_path), lo_offset_hz=0.0, retries=2)
    assert res is not None
    assert res.payload == payload
    assert calls["n"] == 2


# ---------------------------------------------------------------------------
# Hardware sweep (real RAK + Pluto; skipped when unavailable)
# ---------------------------------------------------------------------------

def _hardware_preflight(request) -> str | None:
    """Return a skip reason for --no-hardware, or fail loudly, or None."""
    if request.config.getoption("--no-hardware"):
        return "hardware tests disabled (--no-hardware)"

    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.fail(
            "Hardware tests require single-process mode.  "
            "Run without -n, or use: pytest -m hardware -n0"
        )

    try:
        import shesha.client  # noqa: F401
        import shesha.protocol  # noqa: F401
    except ImportError:
        pytest.fail(
            "shesha.client not installed.  "
            "Install: pip install -e '.[pluto]' (from python/), "
            "or pip install -e ../shesha/client for a local checkout"
        )

    from liblora.hw.rak import find_rak_port

    if find_rak_port() is None:
        pytest.fail(
            "No RAK selected — is one plugged in?  "
            "Set RAK_SERIAL or RAK_PORT to choose among several boards."
        )

    return None


@pytest.fixture(scope="module")
def hw(request):
    reason = _hardware_preflight(request)
    if reason is not None:
        pytest.skip(reason)

    from shesha.client import DaemonClient
    from shesha.protocol import DaemonMode
    from liblora.hw.rak import Rak, find_rak_port

    client = DaemonClient("192.168.2.1", 5555, timeout=10.0)
    try:
        client.connect()
    except Exception as exc:
        pytest.fail(
            f"Pluto daemon unreachable at 192.168.2.1:5555 — is the daemon running?\n"
            f"  Deploy: cd ../shesha && make deploy && make run\n"
            f"  Error: {exc}"
        )

    rak = Rak(find_rak_port())

    if rak.firmware != "INTEROP2":
        rak.close()
        client.disconnect()
        pytest.fail(
            f"RAK has '{rak.firmware}' firmware — interop tests require INTEROP2.\n"
            f"  Flash: cd firmware && make flash SKETCH=Interop"
        )

    try:
        yield client, rak
    finally:
        try:
            client.set_mode(DaemonMode(0))
        finally:
            client.disconnect()
            rak.close()


_HW_CASES = interop.sweep_cases()
_HW_CASE_IDS = [f"sf{sf}_bw{bw}_cr{cr}_len{plen}" for sf, bw, cr, plen in _HW_CASES]


@pytest.mark.hardware
@pytest.mark.parametrize("case", _HW_CASES, ids=_HW_CASE_IDS)
def test_pluto_tx_rak_rx(hw, case):
    """Pluto TX (our encoder) -> RAK RX must decode the exact payload."""
    client, rak = hw
    sf, bw, cr, plen = case
    payload = interop.interop_payload(plen)
    out = interop.pluto_to_rak(client, rak, sf, bw, cr, payload)
    assert out is not None, f"RAK did not decode {sf}/{bw}/{cr} len={plen}"


# Sync bytes beyond the private default: LoRaWAN, Meshtastic, one whose
# nibbles are both negative bins (8..F), and two with a zero nibble, whose
# sync chirp sits on the preamble's bin.  SF5 wraps LoRaWAN's nibble 4 to
# bin 0 as well.
_SYNC_WORDS = [0x34, 0x2B, 0x8F, 0x10, 0x01]
_SYNC_CFGS = [(7, 125_000, 1), (5, 125_000, 1), (12, 500_000, 4)]
_SYNC_CASES = [(sf, bw, cr, w) for sf, bw, cr in _SYNC_CFGS for w in _SYNC_WORDS]
_SYNC_IDS = [f"sf{sf}_bw{bw}_cr{cr}_sync{w:02x}" for sf, bw, cr, w in _SYNC_CASES]


def _sx1262_receives(sf: int, sync_word: int) -> bool:
    """False where the SX1262 itself misses the frame.

    With a zero nibble at SF7 and SF12, one RAK did not receive another
    (0/3 each); at SF5 it did (3/3).  Our encoder cannot be judged there.
    """
    zero_nibble = (sync_word >> 4) == 0 or (sync_word & 0xF) == 0
    return sf <= 6 or not zero_nibble


_SYNC_TX_CASES = [c for c in _SYNC_CASES if _sx1262_receives(c[0], c[3])]
_SYNC_TX_IDS = [f"sf{sf}_bw{bw}_cr{cr}_sync{w:02x}"
                for sf, bw, cr, w in _SYNC_TX_CASES]


@pytest.mark.hardware
@pytest.mark.parametrize("case", _SYNC_TX_CASES, ids=_SYNC_TX_IDS)
def test_sync_word_pluto_tx_rak_rx(hw, case):
    """The RAK, set to the same sync byte, decodes our encoder's frame."""
    client, rak = hw
    sf, bw, cr, sync_word = case
    payload = interop.interop_payload(interop.DEFAULT_PLEN)
    out = interop.pluto_to_rak(client, rak, sf, bw, cr, payload,
                               sync_word=sync_word)
    assert out is not None, f"RAK did not decode sync 0x{sync_word:02X}"


# A zero-nibble sync chirp matches the preamble's bin 0.  The SX1262 misses
# those frames at the default 8-symbol preamble, but receives them when the
# on-air preamble is 12 symbols (docs/lora-phy.md#frame).
_ZERO_SYNC_PRE12 = [
    (7, 125_000, 1, 0x10),
    (7, 125_000, 1, 0x01),
    (12, 500_000, 4, 0x10),
    (12, 500_000, 4, 0x01),
]
_ZERO_SYNC_PRE12_IDS = [
    f"sf{sf}_bw{bw}_cr{cr}_sync{w:02x}_pre12" for sf, bw, cr, w in _ZERO_SYNC_PRE12
]


@pytest.mark.hardware
@pytest.mark.parametrize("case", _ZERO_SYNC_PRE12, ids=_ZERO_SYNC_PRE12_IDS)
def test_sync_word_zero_nibble_with_12_symbol_preamble(hw, case):
    """Our encoder's zero-nibble frames reach the SX1262 at preamble 12."""
    client, rak = hw
    sf, bw, cr, sync_word = case
    payload = interop.interop_payload(interop.DEFAULT_PLEN)
    out = interop.pluto_to_rak(client, rak, sf, bw, cr, payload,
                               sync_word=sync_word, preamble=12)
    assert out is not None, (
        f"RAK did not decode sync 0x{sync_word:02X} with preamble 12")


@pytest.mark.hardware
@pytest.mark.parametrize("case", _SYNC_CASES, ids=_SYNC_IDS)
def test_sync_word_rak_tx_pluto_rx(hw, case):
    """Our decoder recovers a RAK frame sent with this sync byte."""
    client, rak = hw
    sf, bw, cr, sync_word = case
    payload = interop.interop_payload(interop.DEFAULT_PLEN)
    res = interop.rak_to_pluto(client, rak, sf, bw, cr, payload,
                               sync_word=sync_word)
    assert res is not None, f"decoder missed sync 0x{sync_word:02X}"
    assert res.sync_word == sync_word


@pytest.mark.hardware
@pytest.mark.parametrize("case", _HW_CASES, ids=_HW_CASE_IDS)
def test_rak_tx_pluto_rx(hw, case):
    """RAK TX -> Pluto RX -> our decoder must recover the exact payload."""
    client, rak = hw
    sf, bw, cr, plen = case
    payload = interop.interop_payload(plen)
    res = interop.rak_to_pluto(client, rak, sf, bw, cr, payload)
    assert res is not None, f"decoder missed {sf}/{bw}/{cr} len={plen}"
    assert res.payload == payload
    assert res.crc_ok


# Raw Meshtastic-like PHY matrix: sync 0x2B, preamble 16, CRC on, SF7-12,
# BW 125/250/500, CR 1-4, payloads 16-239 B.  RAWPHY=all sweeps all 72 configs.
_RAW_CASES = interop.raw_phy_cases()
_RAW_IDS = [f"sf{sf}_bw{bw}_cr{cr}_len{plen}" for sf, bw, cr, plen in _RAW_CASES]


@pytest.mark.hardware
@pytest.mark.parametrize("case", _RAW_CASES, ids=_RAW_IDS)
def test_raw_phy_pluto_tx_rak_rx(hw, case):
    """Pluto TX (raw PHY) -> RAK RX must decode the exact payload."""
    client, rak = hw
    sf, bw, cr, plen = case
    payload = interop.interop_payload(plen)
    out = interop.pluto_to_rak(
        client, rak, sf, bw, cr, payload,
        sync_word=interop.RAW_SYNC_WORD, preamble=interop.RAW_PREAMBLE)
    assert out is not None, f"RAK missed raw PHY {sf}/{bw}/{cr} len={plen}"


@pytest.mark.hardware
@pytest.mark.parametrize("case", _RAW_CASES, ids=_RAW_IDS)
def test_raw_phy_rak_tx_pluto_rx(hw, case):
    """RAK TX (raw PHY) -> Pluto RX -> our decoder must recover the payload."""
    client, rak = hw
    sf, bw, cr, plen = case
    payload = interop.interop_payload(plen)
    res = interop.rak_to_pluto(
        client, rak, sf, bw, cr, payload,
        sync_word=interop.RAW_SYNC_WORD, preamble=interop.RAW_PREAMBLE)
    assert res is not None, f"decoder missed raw PHY {sf}/{bw}/{cr} len={plen}"
    assert res.payload == payload
    assert res.crc_ok
    assert res.sync_word == interop.RAW_SYNC_WORD
    assert res.preamble_len == interop.RAW_PREAMBLE
