"""Unit tests for the RAK11300 serial plumbing (no hardware, no pyserial).

Pure helpers are covered here, plus ``Rak.rx`` against a fake serial port.
The rest of ``Rak`` needs a real port and is exercised by the ``hardware``
gate instead.
"""

import re
import sys
from pathlib import Path

import pytest

from liblora.common import LDRO_CONFIGS, has_ldro
from liblora.hw.rak import (
    BW_IDX,
    Rak,
    SF_ALL,
    SF_CODEC,
    configs,
    default_payload,
    effective_preamble,
    find_rak_port,
    select_rak_port,
    lo_offset,
    name_of,
    packet_seconds,
    parse_rx,
    parse_sf_list,
)


def test_name_of_payload_length_suffix():
    assert name_of(7, 125_000, 1) == "sf7_bw125_cr1"
    assert name_of(7, 125_000, 1, 255) == "sf7_bw125_cr1_len255"
    assert name_of(12, 500_000, 4, 32) == "sf12_bw500_cr4"


def test_default_payload_sequential():
    assert default_payload(3) == "000102"
    assert len(bytes.fromhex(default_payload(255))) == 255
    for bad in (0, 256):
        with pytest.raises(ValueError):
            default_payload(bad)


def test_configs_is_full_96_unique():
    cfgs = configs()
    assert len(cfgs) == 96
    assert len(set(cfgs)) == 96
    assert (5, 125_000, 1) in cfgs and (12, 500_000, 4) in cfgs


def test_bw_index_mapping():
    assert BW_IDX == {125_000: 0, 250_000: 1, 500_000: 2}


def test_has_ldro_matches_sx1262_configs():
    for sf, bw_hz in [(11, 125_000), (12, 125_000), (12, 250_000)]:
        assert has_ldro(sf, bw_hz)
    assert not has_ldro(11, 250_000)
    assert not has_ldro(12, 500_000)
    assert LDRO_CONFIGS == {(11, 125_000), (12, 125_000), (12, 250_000)}


def test_packet_seconds_known_values():
    # SF12/BW125/CR4/255B is the 14.03 s worst case.
    assert abs(packet_seconds(12, 125_000, 4, 255) - 14.03) < 0.01
    # SF7 255 B is cheap, which is why the hardware sweep can afford it.
    assert abs(packet_seconds(7, 125_000, 4, 255) - 0.63) < 0.05


def _datasheet_symbols(sf: int, bw: int, cr: int, plen: int) -> float:
    """SX1261/2 datasheet Rev 1.2, section 6.1.4: explicit header, CRC on.

    Written out from the datasheet, independent of the encoder.  The 4.25 and
    6.25 terms already include the two sync symbols and the SFD.
    """
    pre = 12 if sf <= 6 else 8
    n_bits = 8 * plen + 16 + 20
    if sf <= 6:
        blocks = -(-max(n_bits - 4 * sf, 0) // (4 * sf))
        return pre + 6.25 + 8 + blocks * (cr + 4)
    denom = 4 * (sf - 2) if has_ldro(sf, bw) else 4 * sf
    blocks = -(-max(n_bits - 4 * sf + 8, 0) // denom)
    return pre + 4.25 + 8 + blocks * (cr + 4)


@pytest.mark.parametrize("sf", range(5, 13))
def test_packet_seconds_matches_the_datasheet_formula(sf):
    for bw in (125_000, 250_000, 500_000):
        for cr in (1, 2, 3, 4):
            for plen in (1, 2, 3, 7, 16, 32, 100, 254, 255):
                want = _datasheet_symbols(sf, bw, cr, plen) * (1 << sf) / bw
                assert packet_seconds(sf, bw, cr, plen) == pytest.approx(
                    want, rel=1e-12), (sf, bw, cr, plen)


def test_lo_offset_floors_at_200k():
    assert lo_offset(125_000) == 200_000
    assert lo_offset(500_000) == 300_000


def test_parse_rx_reads_complete_line():
    buf = b"noise\r\nRX 32 -41 12 1234567 00010203ABCD\r\n"
    assert parse_rx(buf) == (32, -41, 12, 1234567, "00010203ABCD")
    assert parse_rx(b"nothing here") is None


class _ChunkedSerial:
    """Serial stand-in that delivers a byte string a few bytes at a time."""

    def __init__(self, data: bytes, chunk: int):
        self.data, self.chunk = data, chunk

    @property
    def in_waiting(self):
        return min(self.chunk, len(self.data))

    def read(self, n):
        out, self.data = self.data[:n], self.data[n:]
        return out


def test_rak_rx_waits_for_the_whole_hex_field():
    """A 255 B payload is 510 hex characters, which arrive over many reads.

    Returning as soon as the line's prefix appears would hand back a
    truncated payload, and a valid decode would look like a mismatch.
    """
    payload = default_payload(255)
    line = f"RX 255 -40 10 99 {payload}\r\n".encode()
    rak = object.__new__(Rak)
    rak.s = _ChunkedSerial(line, chunk=32)
    got = parse_rx(rak.rx(timeout=5.0))
    assert got is not None and got[4] == payload.upper()


def test_firmware_tx_timeout_exceeds_the_longest_packet():
    """The radio aborts a TX that outlives its timeout, mid-air.

    A 3 s timeout once truncated every packet longer than 3 s.  The longest
    packet in scope is SF12/BW125/CR4/255 B, about 14 s.
    """
    header = (Path(__file__).resolve().parents[2]
              / "firmware/lib/rak_radio/src/rak_radio.h").read_text()
    m = re.search(r"#define\s+TX_TIMEOUT_VALUE\s+(\d+)", header)
    assert m, "TX_TIMEOUT_VALUE not found in rak_radio.h"
    longest = max(packet_seconds(sf, bw, 4, 255)
                  for sf in SF_ALL for bw in (125_000, 250_000, 500_000))
    assert int(m.group(1)) / 1000 > 1.5 * longest


def test_effective_preamble_applies_the_sf56_floor():
    assert effective_preamble(7, 8) == 8
    assert effective_preamble(7, 16) == 16
    assert effective_preamble(6, 8) == 12
    assert effective_preamble(5, 8) == 12
    assert effective_preamble(6, 16) == 16


def test_packet_seconds_accepts_a_custom_preamble():
    base = packet_seconds(7, 125_000, 4, 255)
    extra = 8 * (1 << 7) / 125_000
    assert packet_seconds(7, 125_000, 4, 255, preamble_len=16) == pytest.approx(
        base + extra)


def test_find_rak_port_prefers_existing_env(tmp_path, monkeypatch):
    fake = tmp_path / "usbmodemTEST"
    fake.write_bytes(b"")
    monkeypatch.setenv("RAK_PORT", str(fake))
    assert find_rak_port() == str(fake)


def test_select_rak_port_prefers_the_golden_board():
    ports = [
        ("C1CC60E630868A4B", "/dev/a"),
        ("518460E6227D8653", "/dev/b"),
        ("518460E6227C0B53", "/dev/c"),
    ]
    assert select_rak_port(ports) == "/dev/c"


def test_select_rak_port_uses_a_serial_suffix():
    ports = [("518460E6227D8653", "/dev/b"),
             ("518460E6227C0B53", "/dev/c")]
    assert select_rak_port(ports, "8653") == "/dev/b"
    assert select_rak_port(ports, "0b53") == "/dev/c"


def test_select_rak_port_refuses_an_ambiguous_or_missing_board():
    ports = [("C1CC60E630868A4B", "/dev/a"),
             ("518460E6227D8653", "/dev/b")]
    assert select_rak_port(ports) is None
    assert select_rak_port(ports, "zzzz") is None
    assert select_rak_port(ports, "1") is None


def test_select_rak_port_accepts_a_sole_non_golden_board():
    assert select_rak_port([("C1CC60E630868A4B", "/dev/a")]) == "/dev/a"


def test_find_rak_port_selects_by_usb_serial(monkeypatch):
    monkeypatch.setenv("RAK_PORT", "/nonexistent/rak")
    monkeypatch.setenv("RAK_SERIAL", "8653")
    monkeypatch.setattr("liblora.hw.rak.rak_ports", lambda: [
        ("C1CC60E630868A4B", "/dev/a"),
        ("518460E6227D8653", "/dev/b"),
        ("518460E6227C0B53", "/dev/c"),
    ])
    assert find_rak_port() == "/dev/b"
    monkeypatch.delenv("RAK_SERIAL")
    assert find_rak_port() == "/dev/c"
    assert find_rak_port("a4b") == "/dev/a"


def test_configs_default_is_the_codec_set():
    assert tuple(SF_CODEC) == tuple(range(5, 13))
    assert len(configs()) == 96


def test_configs_accepts_sf5_and_sf6():
    cfgs = configs(sfs=(5, 6))
    assert len(cfgs) == 24
    assert len(set(cfgs)) == 24
    assert (5, 125_000, 1) in cfgs and (6, 500_000, 4) in cfgs
    assert all(sf in (5, 6) for sf, _bw, _cr in cfgs)


def test_parse_sf_list_accepts_the_full_envelope():
    assert tuple(SF_ALL) == tuple(range(5, 13))
    assert parse_sf_list("5,6") == (5, 6)
    assert parse_sf_list("7") == (7,)
    with pytest.raises(ValueError):
        parse_sf_list("4")
    with pytest.raises(ValueError):
        parse_sf_list("13")
    with pytest.raises(ValueError):
        parse_sf_list("5,5")


def test_packet_seconds_sf5_sf6():
    # SF5/125/CR1/32 B: 12 preamble + 6.25 overhead + 78 symbols.  The
    # 6.25 already covers the sync symbols and the two SF5/6 extra symbols.
    assert abs(packet_seconds(5, 125_000, 1, 32) - 0.02464) < 1e-5
    # SF6/500/CR1/32 B.
    assert abs(packet_seconds(6, 500_000, 1, 32) - 0.01104) < 1e-5
    # SF6/125/CR4/255 B.
    assert abs(packet_seconds(6, 125_000, 4, 255) - 0.365696) < 1e-5


def test_busy_duty_rak_option_selects_a_board(monkeypatch):
    from tools import busy_duty

    class Stop(Exception):
        pass

    calls = {}

    def fake_rak(port):
        calls["port"] = port
        raise Stop

    monkeypatch.setattr(busy_duty.pl, "probe_path", lambda: Path(__file__))
    monkeypatch.setattr(
        busy_duty, "find_rak_port",
        lambda want: "/dev/rak" if want == "0B53" else None,
    )
    monkeypatch.setattr(busy_duty.pl, "deploy", lambda _probe: False)
    monkeypatch.setattr(busy_duty.pl, "restore_daemon", lambda _was: None)
    monkeypatch.setattr(busy_duty, "Rak", fake_rak)
    monkeypatch.setattr(sys, "argv", ["busy_duty.py", "--rak", "0B53"])
    with pytest.raises(Stop):
        busy_duty.main()
    assert calls["port"] == "/dev/rak"


class _ConfigSerial:
    """Fake serial that answers each config command with OK, or an ERR."""

    def __init__(self, error_on: str | None = None, silent: bool = False,
                 late: bytes = b""):
        self.writes: list[str] = []
        self.late = late  # arrives just before the first reply
        self.error_on = error_on
        self.silent = silent
        self.rx = b""
        self.resets = 0

    @property
    def in_waiting(self):
        return len(self.rx)

    def write(self, data):
        text = data.decode()
        self.writes.append(text)
        if self.silent:
            return len(data)
        self.rx += self.late
        self.late = b""
        if self.error_on and text.startswith(self.error_on):
            self.rx += b"ERR invalid test command\r\n"
        else:
            self.rx += ("OK " + text.strip() + "\r\n").encode()
        return len(data)

    def flush(self):
        pass

    def read(self, n):
        out, self.rx = self.rx[:n], self.rx[n:]
        return out

    def reset_input_buffer(self):
        self.resets += 1
        self.rx = b""


def _fake_rak(serial_obj):
    rak = object.__new__(Rak)
    rak.s = serial_obj
    rak.port = "/dev/fake"
    rak.firmware = "INTEROP2"
    return rak


def test_configure_validates_locally_before_writing(monkeypatch):
    from liblora.hw import rak as rak_mod
    monkeypatch.setattr(rak_mod.time, "sleep", lambda _s: None)
    bad_calls = [
        dict(sf=4, bw=125_000, cr=1, payload="00"),
        dict(sf=7.0, bw=125_000, cr=1, payload="00"),
        dict(sf=True, bw=125_000, cr=1, payload="00"),
        dict(sf=7, bw=100_000, cr=1, payload="00"),
        dict(sf=7, bw=125_000, cr=0, payload="00"),
        dict(sf=7, bw=125_000, cr=5, payload="00"),
        dict(sf=7, bw=125_000, cr=True, payload="00"),
        dict(sf=7, bw=125_000, cr=1, payload=""),
        dict(sf=7, bw=125_000, cr=1, payload="0"),
        dict(sf=7, bw=125_000, cr=1, payload="zz"),
        dict(sf=7, bw=125_000, cr=1, payload="00" * 256),
        dict(sf=7, bw=125_000, cr=1, payload="00", preamble=0),
        dict(sf=7, bw=125_000, cr=1, payload="00", preamble=True),
        dict(sf=7, bw=125_000, cr=1, payload="00", preamble=70_000),
        dict(sf=7, bw=125_000, cr=1, payload="00", sync_word=256),
        dict(sf=7, bw=125_000, cr=1, payload="00", sync_word=-1),
        dict(sf=7, bw=125_000, cr=1, payload="00", sync_word=True),
        dict(sf=11, bw=125_000, cr=1, payload="00", ldro_force=1),
        dict(sf=11, bw=125_000, cr=1, payload="00", ldro_force="true"),
    ]
    for kw in bad_calls:
        s = _ConfigSerial()
        with pytest.raises(ValueError):
            _fake_rak(s).configure(**kw)
        assert s.writes == [], kw


def test_configure_checks_each_reply_and_sends_ldro_reset(monkeypatch):
    from liblora.hw import rak as rak_mod
    monkeypatch.setattr(rak_mod.time, "sleep", lambda _s: None)
    s = _ConfigSerial()
    _fake_rak(s).configure(7, 125_000, 1, "001122", preamble=16,
                           sync_word=0x2B)
    assert s.resets == 2
    assert all(cmd.endswith("\n") for cmd in s.writes)
    assert "PRE=16\n" in s.writes
    assert "SYNC=0x2B\n" in s.writes
    assert "PAYLOAD=001122\n" in s.writes
    assert "LDRO=0\n" in s.writes


def test_configure_sends_forced_ldro_at_sf7_to_sf12(monkeypatch):
    from liblora.hw import rak as rak_mod
    monkeypatch.setattr(rak_mod.time, "sleep", lambda _s: None)
    for sf, bw in ((7, 125_000), (10, 250_000), (11, 250_000)):
        s = _ConfigSerial()
        _fake_rak(s).configure(sf, bw, 1, "00", ldro_force=True)
        assert "LDRO=1\n" in s.writes
    for sf in (5, 6):
        bad = _ConfigSerial()
        with pytest.raises(ValueError):
            _fake_rak(bad).configure(sf, 125_000, 1, "00", ldro_force=True)
        assert bad.writes == []
    s3 = _ConfigSerial()
    _fake_rak(s3).configure(11, 250_000, 1, "00", ldro_force=False)
    assert "LDRO=0\n" in s3.writes


def test_configure_skips_a_late_reply_to_an_earlier_command(monkeypatch):
    """A late TX reply must not be taken as the SF reply."""
    from liblora.hw import rak as rak_mod
    monkeypatch.setattr(rak_mod.time, "sleep", lambda _s: None)
    s = _ConfigSerial(error_on="SF=", late=b"OK TX len=32\r\n")
    with pytest.raises(RuntimeError, match="SF=7"):
        _fake_rak(s).configure(7, 125_000, 1, "00")
    assert s.writes == ["SF=7\n"]


def test_configure_raises_on_an_err_reply(monkeypatch):
    from liblora.hw import rak as rak_mod
    monkeypatch.setattr(rak_mod.time, "sleep", lambda _s: None)
    s = _ConfigSerial(error_on="CR=")
    with pytest.raises(RuntimeError, match="CR=1"):
        _fake_rak(s).configure(7, 125_000, 1, "00")
    assert s.resets == 1


def test_configure_raises_when_a_reply_never_arrives(monkeypatch):
    from liblora.hw import rak as rak_mod
    monkeypatch.setattr(rak_mod.time, "sleep", lambda _s: None)
    clock = iter([0.0, 3.0, 3.0, 3.0])
    monkeypatch.setattr(rak_mod.time, "monotonic", lambda: next(clock, 3.0))
    s = _ConfigSerial(silent=True)
    with pytest.raises(RuntimeError, match="SF=7"):
        _fake_rak(s).configure(7, 125_000, 1, "00")
