"""RAK11300 (SX1262) serial plumbing for capture and hardware interop.

Drives the ``firmware/sketches/Interop`` serial command protocol over USB.
The pure helpers (payload, naming, timing) import without ``pyserial``; only
:class:`Rak` requires it, and it is imported lazily in ``Rak.__init__`` so this
module stays importable on a machine with no hardware.
"""

from __future__ import annotations

import os
import re
import threading
import time

import numpy as np

from liblora.common import has_ldro, total_symbol_count
from liblora.mod import preamble_length

__all__ = [
    "Rak",
    "parse_rx",
    "rak_ports",
    "select_rak_port",
    "find_rak_port",
    "BW_IDX",
    "RAK_SERIAL",
    "FS",
    "GAIN_DB",
    "PWR_DBM",
    "TX_ATTEN_DB",
    "DEFAULT_PLEN",
    "DEFAULT_PREAMBLE",
    "DEFAULT_SYNC_WORD",
    "SF_CODEC",
    "SF_ALL",
    "BW_VALUES",
    "CR_VALUES",
    "configs",
    "parse_sf_list",
    "default_payload",
    "name_of",
    "lo_offset",
    "effective_preamble",
    "packet_seconds",
    "receiver_timeout_s",
    "trim_to_packet",
]

RAK_SERIAL = "518460E6227C0B53"
FS = 2_500_000
GAIN_DB = 12.0
PWR_DBM = 22
TX_ATTEN_DB = -20.0
DEFAULT_PLEN = 32
DEFAULT_PREAMBLE = 8
DEFAULT_SYNC_WORD = 0x12
BW_IDX = {125_000: 0, 250_000: 1, 500_000: 2}


def rak_ports() -> list[tuple[str, str]]:
    """Attached RAK11300 boards as ``(USB serial, device node)``."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    return sorted(
        (p.serial_number or "", p.device)
        for p in list_ports.comports()
        if "RAK11300" in (p.product or "")
    )


def select_rak_port(ports: list[tuple[str, str]],
                    want: str | None = None) -> str | None:
    """Pick one board from ``(serial, device)`` pairs.

    ``want`` matches an exact serial or a suffix.  Without it, prefer the
    golden-set board, then accept a sole attached RAK.  More than one
    matching board is ambiguous and returns ``None``.
    """
    if want:
        target = want.upper()
        hits = [dev for serial, dev in ports
                if serial.upper() == target or serial.upper().endswith(target)]
        return hits[0] if len(hits) == 1 else None
    hits = [dev for serial, dev in ports
            if serial.upper().endswith(RAK_SERIAL.upper())]
    if len(hits) == 1:
        return hits[0]
    if len(ports) == 1:
        return ports[0][1]
    return None


def find_rak_port(serial: str | None = None) -> str | None:
    """An existing RAK serial device, preferring ``$RAK_PORT``.

    Without an explicit port, select by USB serial: the argument, then
    ``$RAK_SERIAL``, then the golden-set board.  A sole attached RAK is also
    accepted.  Returns ``None`` when no board matches or the choice is
    ambiguous, so callers do not silently use the wrong board.
    """
    port = os.environ.get("RAK_PORT")
    if port and os.path.exists(port):
        return port
    want = serial if serial is not None else os.environ.get("RAK_SERIAL")
    return select_rak_port(rak_ports(), want)


SF_CODEC = range(5, 13)  # declared envelope: SF5-12
SF_ALL = range(5, 13)
BW_VALUES = (125_000, 250_000, 500_000)
CR_VALUES = range(1, 5)


def configs(sfs=SF_CODEC) -> list[tuple[int, int, int]]:
    return [(sf, bw, cr)
            for sf in sfs
            for bw in BW_VALUES
            for cr in CR_VALUES]


def parse_sf_list(text: str) -> tuple[int, ...]:
    """Parse an SF list, rejecting duplicates and values outside SF5-SF12."""
    sfs = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    if not sfs or any(sf not in SF_ALL for sf in sfs):
        raise ValueError(f"SF list must be in {SF_ALL}, got {text!r}")
    if len(set(sfs)) != len(sfs):
        raise ValueError(f"SF list has duplicates: {text!r}")
    return sfs


def default_payload(plen: int) -> str:
    """Sequential ``00 01 ... (plen-1)`` payload as lowercase hex."""
    if not 1 <= plen <= 255:
        raise ValueError(f"payload length out of range: {plen}")
    return bytes(range(plen)).hex()


def name_of(sf: int, bw: int, cr: int, plen: int = DEFAULT_PLEN) -> str:
    base = f"sf{sf}_bw{int(round(bw / 1000))}_cr{cr}"
    return base if plen == DEFAULT_PLEN else f"{base}_len{plen}"


def lo_offset(bw: int) -> int:
    return max(200_000, int(bw * 0.6))


def effective_preamble(sf: int, requested: int) -> int:
    """Preamble symbols the SX126x uses for a requested length.

    The driver raises anything shorter than twelve at SF5/6, where the
    datasheet requires a longer preamble.  Longer requests pass through.
    """
    if requested < 1:
        raise ValueError(f"preamble must be positive, got {requested}")
    return max(requested, 12) if sf <= 6 else requested


def packet_seconds(sf: int, bw: int, cr: int, plen: int = DEFAULT_PLEN,
                   preamble_len: int | None = None) -> float:
    """Time on air, per the SX1261/2 datasheet (Rev 1.2, section 6.1.4).

    ``bw`` is in Hz.  The datasheet's 4.25 or 6.25 symbols cover the two sync
    symbols and the SFD.  At SF5/6 they also cover the two extra symbols after
    it.  A ``preamble_len`` overrides the default programmed length.
    """
    pre = (preamble_length(sf) if preamble_len is None
           else effective_preamble(sf, preamble_len))
    n = total_symbol_count(sf, cr, plen, True, ldro=has_ldro(sf, bw))
    overhead = 6.25 if sf <= 6 else 4.25
    return (pre + overhead + n) * (1 << sf) / bw


def receiver_timeout_s(sf: int, bw: int, cr: int, plen: int = DEFAULT_PLEN,
                       decode_allowance_s: float = 30.0, *,
                       preamble_len: int | None = None) -> float:
    """Wall-clock bound for one on-device receive attempt.

    ``bw`` is in Hz.  Covers SSH startup, radio settle, noise calibration,
    packet time on air, and a measured decode allowance.  A miss should cost
    this bound, not minutes.
    """
    calibration = 80.0 * (1 << sf) / bw
    return (20.0 + calibration
            + packet_seconds(sf, bw, cr, plen, preamble_len)
            + decode_allowance_s)


def trim_to_packet(iq: np.ndarray, blk: int = 2048) -> np.ndarray:
    n = len(iq) // blk
    if n == 0:
        return iq
    rms = np.array([np.sqrt(np.mean(np.abs(iq[k * blk:(k + 1) * blk]) ** 2))
                    for k in range(n)])
    idx = np.where(rms > np.median(rms) * 3)[0]
    if len(idx) == 0:
        return iq
    lo = max(0, idx[0] * blk - blk * 4)
    hi = min(len(iq), (idx[-1] + 1) * blk + blk * 4)
    return iq[lo:hi]


class Rak:
    def __init__(self, port: str | None = None):
        import serial

        if port is None:
            port = find_rak_port()
            if port is None:
                raise RuntimeError("no RAK serial port found (set RAK_PORT or RAK_SERIAL)")
        self.port = port
        self.s = serial.Serial(port, 115200, timeout=1.0)
        time.sleep(0.3)
        self.firmware = self._read_firmware()

    def _read_firmware(self) -> str | None:
        """Read firmware identity from boot banner or IDENT command."""
        buf = self.s.read(self.s.in_waiting or 0)
        m = re.search(rb"READY (\S+)", buf)
        if m:
            return m.group(1).decode()
        self.s.write(b"IDENT\n")
        self.s.flush()
        t0 = time.time()
        while time.time() - t0 < 2.0:
            buf += self.s.read(self.s.in_waiting or 1)
            m = re.search(rb"IDENT (\S+)", buf)
            if m:
                return m.group(1).decode()
            time.sleep(0.02)
        return None

    def _command(self, cmd: str, timeout: float = 2.0) -> None:
        """Send one ``KEY=value`` command and require its own OK reply.

        The reply must name the command, as ``OK KEY``.  A late reply to an
        earlier command is skipped, so replies cannot shift by one.  Other
        asynchronous output is ignored.  An ERR reply or a missing reply
        raises, so a rejected configuration cannot pass silently.
        """
        key = cmd.split("=", 1)[0].strip()
        self.s.write(cmd.encode())
        self.s.flush()
        deadline = time.monotonic() + timeout
        buf = b""
        while True:
            chunk = self.s.read(self.s.in_waiting or 1)
            if chunk:
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    text = line.decode(errors="replace").strip()
                    if text.startswith(f"OK {key}"):
                        return
                    if text.startswith("ERR"):
                        raise RuntimeError(
                            f"RAK rejected {cmd.strip()}: {text}"
                        )
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"RAK did not answer {cmd.strip()} within {timeout:g}s"
                )
            time.sleep(0.01)

    def configure(self, sf: int, bw: int, cr: int, payload: str,
                  *, crc: bool = True, ldro_force: bool | None = None,
                  preamble: int = DEFAULT_PREAMBLE,
                  sync_word: int = DEFAULT_SYNC_WORD) -> None:
        """Apply a full TX/RX configuration.

        ``bw`` is in Hz.  ``preamble`` is the requested symbol count; the
        SX126x raises it to twelve at SF5/6.  ``sync_word`` is the LoRa sync
        byte (0x12 private, 0x2B Meshtastic).  Both are always sent, so a
        configuration is complete and does not inherit a previous experiment.
        Every command's reply is checked and an error raises.

        ``ldro_force=True`` is a diagnostic that turns LDRO on where the
        SX1262 rule leaves it off, at SF7-12.  SF5/6 have no LDRO and are
        rejected.  ``False`` returns to the rule default.  ``None`` explicitly
        resets any previous forced LDRO to the rule default.
        """
        if (not isinstance(sf, (int, np.integer)) or isinstance(sf, bool)
                or not 5 <= int(sf) <= 12):
            raise ValueError(f"sf must be an integer in 5..12, got {sf!r}")
        if (isinstance(bw, bool) or not isinstance(bw, (int, np.integer))
                or int(bw) not in BW_IDX):
            raise ValueError(f"bw must be one of {sorted(BW_IDX)} Hz, got {bw!r}")
        if (not isinstance(cr, (int, np.integer)) or isinstance(cr, bool)
                or not 1 <= int(cr) <= 4):
            raise ValueError(f"cr must be an integer in 1..4, got {cr!r}")
        if (not isinstance(payload, str) or len(payload) < 2
                or len(payload) % 2 or len(payload) > 510
                or not re.fullmatch(r"[0-9A-Fa-f]+", payload)):
            raise ValueError(f"payload must be 1..255 hex bytes, got {payload!r}")
        if (not isinstance(preamble, (int, np.integer))
                or isinstance(preamble, bool)
                or not 1 <= int(preamble) <= 65535):
            raise ValueError(
                f"preamble must be an integer in 1..65535, got {preamble!r}"
            )
        if (not isinstance(sync_word, (int, np.integer))
                or isinstance(sync_word, bool)
                or not 0 <= int(sync_word) <= 0xFF):
            raise ValueError(f"sync_word must be in 0..255, got {sync_word!r}")
        if ldro_force is not None and not isinstance(ldro_force, bool):
            raise ValueError(f"ldro_force must be a bool or None, got {ldro_force!r}")
        if ldro_force and sf <= 6:
            raise ValueError(
                f"forced LDRO is supported at SF7-12 (not SF5/6), got SF{sf}"
            )
        cmds = [f"SF={sf}\n", f"BW={BW_IDX[int(bw)]}\n", f"CR={cr}\n",
                f"CRC={int(crc)}\n", f"PRE={preamble}\n",
                f"SYNC=0x{sync_word:02X}\n",
                "FREQ=915000000\n", f"PWR={PWR_DBM}\n", f"PAYLOAD={payload}\n",
                f"LDRO={int(bool(ldro_force))}\n"]
        # Drop output left from earlier traffic, such as a late TX reply.
        self.s.reset_input_buffer()
        for c in cmds:
            self._command(c)
        # The RAK applies a pending config on its next loop, then the SX1262
        # must settle (BW change).  Too short a wait leaves it on the old BW.
        time.sleep(1.5)
        self.s.reset_input_buffer()

    def tx_async(self) -> threading.Thread:
        def go():
            self.s.write(b"TX\n")
            self.s.flush()
        t = threading.Thread(target=go, daemon=True)
        t.start()
        return t

    def rx(self, timeout: float = 5.0) -> bytes:
        """Read until a *complete* ``RX <len> <rssi> <snr> <hex>`` line arrives.

        A 255-byte payload carries 510 hex characters, so stopping at the
        length field would truncate it and make a valid decode look wrong.
        """
        buf = b""
        t0 = time.time()
        while time.time() - t0 < timeout:
            chunk = self.s.read(self.s.in_waiting or 1)
            if chunk:
                buf += chunk
            m = re.search(
                rb"RX (\d+) (-?\d+) (-?\d+) (\d+) ([0-9A-Fa-f]+)\r?\n", buf)
            if m and len(m.group(5)) >= int(m.group(1)) * 2:
                break
            time.sleep(0.02)
        return buf

    def close(self):
        self.s.close()


def parse_rx(buf: bytes):
    """``(len, rssi, snr, t_us, hex)`` from an ``RX`` line, else ``None``.

    ``t_us`` is the RAK's monotonic device clock at RX-done, in microseconds
    since boot.
    """
    m = re.search(rb"RX (\d+) (-?\d+) (-?\d+) (\d+) ([0-9A-Fa-f]+)", buf)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)),
            int(m.group(4)), m.group(5).decode().upper())
