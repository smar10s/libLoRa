"""Hardware-gated checks for the liblora_radio Pluto/styx backend.

Drives the public C API through the on-device ``lora_radio_probe`` binary and
the RAK.  The probe is deployed to the Pluto over SSH and bypasses the shesha
daemon: it talks to the AD9361 and DDR DMA directly through the Styx HAL.

* ``pluto_tx_rak_rx`` — the backend encodes and streams a frame; the SX1262
  must decode the exact payload.
* ``pluto_rx_rak_tx`` — the RAK transmits; the backend's streaming receiver
  must decode the exact payload.
* ``pluto_tx_restarts_rx`` — a transmit on a device with an open RX channel
  stops and restarts RX; the following RAK frame must still decode.

These tests fail loudly when the ARM probe, RAK, or SSH access is missing.
Run single-process (no ``-n``)::

    PYTHONPATH=python python -m pytest python/tests/test_radio_hw.py -m hardware
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from liblora.hw import probe as pl
from liblora.hw.interop import interop_payload
from liblora.hw.rak import Rak, find_rak_port, packet_seconds, parse_rx


def _deploy(probe: Path) -> bool:
    try:
        return pl.deploy(probe)
    except subprocess.CalledProcessError as e:
        pytest.fail(f"probe deploy failed (rc={e.returncode}): "
                    f"{(e.stderr or '').strip()}")


def _preflight(request) -> None:
    if request.config.getoption("--no-hardware"):
        pytest.skip("hardware tests disabled (--no-hardware)")
    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.fail("Hardware tests require single-process mode (no -n).")
    if shutil.which("sshpass") is None:
        pytest.fail("sshpass not found; install it (brew install sshpass)")
    if pl.probe_path() is None:
        pytest.fail(
            "ARM lora_radio_probe not found. Build it with:\n"
            "  scripts/build_arm.sh"
        )
    if find_rak_port() is None:
        pytest.fail(
            "No RAK selected — is one plugged in? "
            "Set RAK_SERIAL or RAK_PORT to choose among several boards."
        )
    probe = pl.ssh("true")
    if probe.returncode != 0:
        pytest.fail(
            f"Pluto SSH failed for {pl.PLUTO_HOST}: {probe.stderr.strip()}"
        )


@pytest.fixture(scope="module")
def hw(request):
    _preflight(request)
    probe = pl.probe_path()
    assert probe is not None
    was_daemon = _deploy(probe)
    rak = None
    try:
        rak = Rak(find_rak_port())
        if rak.firmware != "INTEROP2":
            pytest.fail(
                f"RAK has '{rak.firmware}' firmware — radio checks require INTEROP2.\n"
                "  Flash: cd firmware && make flash SKETCH=Interop"
            )
        yield rak
    finally:
        if rak is not None:
            rak.close()
        pl.restore_daemon(was_daemon)


def _stream_rate(bw: int) -> int:
    fs = 2_500_000
    return bw * 2 if fs % (bw * 2) == 0 else fs


def _remote_cmd(mode: str, sf: int, bw: int, cr: int, payload: bytes,
                rate: int, duration: float) -> str:
    return (
        f"{pl.PROBE_REMOTE} {mode} --sf {sf} --bw {bw / 1000:g} --cr {cr}"
        f" --freq 915000000 --stream-rate {rate}"
        f" --duration {duration:.2f} --payload {payload.hex()}"
    )


def _tx_probe(sf: int, bw: int, cr: int,
              payload: bytes) -> subprocess.CompletedProcess:
    cmd = _remote_cmd("tx", sf, bw, cr, payload, 2_500_000, 0.0)
    return pl.ssh(cmd, timeout=120)


def _rx_probe(mode: str, rak: Rak, sf: int, bw: int, cr: int,
              payload: bytes) -> str | None:
    rate = _stream_rate(bw)
    duration = pl.rx_duration_s(sf, bw, cr, len(payload))
    cmd = _remote_cmd(mode, sf, bw, cr, payload, rate, duration)
    proc = subprocess.Popen(pl.ssh_args(cmd), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    decoded = None
    timed_out = threading.Event()

    def on_timeout() -> None:
        timed_out.set()
        try:
            proc.kill()
        except Exception:
            pass

    watchdog = threading.Timer(duration + 25.0, on_timeout)
    watchdog.start()
    try:
        for line in proc.stdout:
            line = line.strip()
            if line == "READY":
                rak.tx_async()
            elif line.startswith("DECODED"):
                parts = line.split()
                decoded = parts[1] if len(parts) > 1 else None
            elif line.startswith("NODECODE"):
                decoded = None
        proc.wait(timeout=duration + 20.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    finally:
        watchdog.cancel()
        pl.kill_probe()
    if timed_out.is_set():
        return None
    return decoded


_HW_CASES = [
    (7, 125_000, 1, 32),
    (6, 250_000, 2, 32),
    (9, 500_000, 3, 32),
    (7, 125_000, 4, 255),
    # About 14 s on air: far past the transmit prefill, so the modulator must
    # keep up with the DAC for the whole frame.
    (12, 125_000, 4, 255),
]
_HW_IDS = [f"sf{sf}_bw{bw}_cr{cr}_len{plen}" for sf, bw, cr, plen in _HW_CASES]


@pytest.mark.hardware
@pytest.mark.parametrize("case", _HW_CASES, ids=_HW_IDS)
def test_radio_pluto_tx_rak_rx(hw, case):
    rak = hw
    sf, bw, cr, plen = case
    payload = interop_payload(plen)
    rak.configure(sf, bw, cr, payload.hex())
    proc = _tx_probe(sf, bw, cr, payload)
    assert proc.returncode == 0, proc.stderr
    assert "TXDONE status=0" in proc.stdout, proc.stdout
    got = parse_rx(rak.rx(timeout=max(6.0, packet_seconds(sf, bw, cr, plen) + 4.0)))
    assert got is not None and got[4] == payload.hex().upper(), (
        f"RAK missed {sf}/{bw}/{cr} len={plen}: {got}")


@pytest.mark.hardware
@pytest.mark.parametrize("case", _HW_CASES, ids=_HW_IDS)
def test_radio_pluto_rx_rak_tx(hw, case):
    rak = hw
    sf, bw, cr, plen = case
    payload = interop_payload(plen)
    rak.configure(sf, bw, cr, payload.hex())
    decoded = _rx_probe("rx", rak, sf, bw, cr, payload)
    assert decoded == payload.hex().upper(), (
        f"radio RX missed {sf}/{bw}/{cr} len={plen}: {decoded}")


@pytest.mark.hardware
def test_radio_pluto_tx_restarts_rx(hw):
    rak = hw
    payload = interop_payload(32)
    rak.configure(7, 125_000, 1, payload.hex())
    decoded = _rx_probe("txrx", rak, 7, 125_000, 1, payload)
    assert decoded == payload.hex().upper(), f"RX lost after TX: {decoded}"
