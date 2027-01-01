"""Run the on-device radio probe on the Pluto over SSH.

The probe drives the shipped receive and transmit path on the Pluto. It
talks to the radio directly, so the shesha daemon must be stopped while it
runs. Deploying stops the daemon; restoring restarts it if it was running.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

PLUTO_HOST = os.environ.get("PLUTO_HOST", "192.168.2.1")
PLUTO_USER = os.environ.get("PLUTO_USER", "root")
PLUTO_PASS = os.environ.get("PLUTO_PASS", "analog")
PLUTO_TARGET = (PLUTO_HOST if "@" in PLUTO_HOST
                else f"{PLUTO_USER}@{PLUTO_HOST}")
PROBE_REMOTE = "/tmp/lora_radio_probe"
SSH_OPTS = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=8",
]

_REPO = Path(__file__).resolve().parents[3]

# Text that means the SSH transport failed, not the radio.
TRANSPORT_MARKERS = (
    "Permission denied",
    "ssh: connect to host",
    "Connection refused",
    "Connection timed out",
    "No route to host",
    "Host is down",
    "Connection reset by peer",
    "Connection closed by",
    "kex_exchange_identification",
    "Broken pipe",
    "sshpass: Failed to run command",
)


def is_transport_error(text: str) -> bool:
    return any(marker in text for marker in TRANSPORT_MARKERS)


def rx_duration_s(sf: int, bw: int, cr: int, plen: int,
                  preamble_len: int | None = None) -> float:
    """How long a probe receive run must last to catch one packet.

    The run's clock starts before the detector calibrates on about 80
    symbols of noise. The sender starts only after that. The receiver does
    not know the payload length when it detects a packet. It holds the
    window for the longest frame at this coding rate, plus 64 symbols. The
    decode starts after that, so a short packet waits as long as a long one.
    """
    from liblora.hw.rak import packet_seconds

    symbol = (1 << sf) / bw
    longest = packet_seconds(sf, bw, cr, max(plen, 255), preamble_len)
    return 80.0 * symbol + longest + 64.0 * symbol + 10.0


def probe_path() -> Path | None:
    """The local ARM probe build, or ``None`` if it has not been built."""
    env = os.environ.get("LORA_RADIO_PROBE_BIN")
    p = Path(env) if env else _REPO / "build-arm" / "tools" / "lora_radio_probe"
    return p if p.is_file() else None


def ssh_args(cmd: str) -> list[str]:
    return ["sshpass", "-p", PLUTO_PASS, "ssh"] + SSH_OPTS + [PLUTO_TARGET, cmd]


def ssh(cmd: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(ssh_args(cmd), capture_output=True, text=True, **kw)


def ssh_retry(cmd: str, attempts: int = 3, **kw) -> subprocess.CompletedProcess:
    """Run an idempotent command, retrying an SSH transport failure.

    About one SSH login in sixty is refused at random. A setup step should
    not abort a long run for that.
    """
    for i in range(attempts):
        r = ssh(cmd, **kw)
        if r.returncode != 255 or not is_transport_error(r.stderr):
            return r
        time.sleep(0.5 * (i + 1))
    return r


def kill_probe() -> None:
    ssh_retry("killall lora_radio_probe 2>/dev/null; true")
    time.sleep(0.2)


def deploy(probe: Path) -> bool:
    """Copy the probe and stop the daemon. Returns whether it was running."""
    kill_probe()
    was_running = bool(ssh_retry("pidof shesha-daemon").stdout.strip())
    ssh_retry("killall shesha-daemon 2>/dev/null; true")
    time.sleep(0.3)
    try:
        for i in range(3):
            r = subprocess.run(
                ["sshpass", "-p", PLUTO_PASS, "scp", "-O"] + SSH_OPTS
                + [str(probe), f"{PLUTO_TARGET}:{PROBE_REMOTE}"],
                capture_output=True, text=True,
            )
            if r.returncode == 0 or not is_transport_error(r.stderr):
                break
            time.sleep(0.5 * (i + 1))
        r.check_returncode()
        r = ssh_retry(f"chmod +x {PROBE_REMOTE}")
        r.check_returncode()
    except Exception:
        restore_daemon(was_running)
        raise
    return was_running


def restore_daemon(was_running: bool) -> None:
    """Stop the probe, then restart the daemon if it had been running."""
    kill_probe()
    if was_running:
        ssh_retry("pidof shesha-daemon >/dev/null || "
                  "{ nohup shesha-daemon 5555 > /tmp/shesha.log 2>&1 & sleep 0.5; }")


def pluto_temps() -> dict:
    """Radio chip temperature and uptime, for a soak record."""
    # Device indices move across boots; select by the IIO device name.
    out = ssh(
        'rf=""; for d in /sys/bus/iio/devices/iio:device*; do '
        'if [ "$(cat $d/name 2>/dev/null)" = "ad9361-phy" ]; then '
        "rf=$(cat $d/in_temp0_input 2>/dev/null); fi; done; "
        'echo "$rf $(cut -d. -f1 /proc/uptime)"'
    ).stdout.split()
    try:
        return {"rfic_temp_c": float(out[0]) / 1000, "uptime_s": int(out[1])}
    except (IndexError, ValueError):
        return {}


def parse_fields(line: str) -> dict:
    """``key=value`` tokens of a probe line, with numbers converted."""
    fields: dict = {}
    for tok in line.split():
        key, sep, val = tok.partition("=")
        if not sep:
            continue
        for conv in (int, float):
            try:
                fields[key] = conv(val, 0) if conv is int else conv(val)
                break
            except ValueError:
                continue
        else:
            fields[key] = val
    return fields
