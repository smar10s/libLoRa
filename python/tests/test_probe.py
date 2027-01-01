"""The hardware harnesses read the on-device probe's output lines."""

from liblora.hw.probe import is_transport_error, parse_fields


def test_decoded_line_fields():
    line = ("DECODED 0011AA crc=1 sync=0x12 pre=8 cfo=-312.5 snr=9.8 "
            "rssi=-41.0 sample=123456 time_ns=789")
    got = parse_fields(line)
    assert got["crc"] == 1
    assert got["sync"] == 0x12
    assert got["pre"] == 8
    assert got["cfo"] == -312.5
    assert got["sample"] == 123456
    assert "DECODED" not in got and "0011AA" not in got


def test_summary_line_separates_detector_and_decode_misses():
    assert parse_fields("SUMMARY decoded=0 detections=0") == {
        "decoded": 0, "detections": 0}
    assert parse_fields("SUMMARY decoded=0 detections=2")["detections"] == 2


def test_transport_errors_are_not_radio_misses():
    assert is_transport_error("Permission denied, please try again.")
    assert not is_transport_error("rx_wait failed: -5")


def test_ssh_target_and_password_come_from_the_environment():
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(repo / "python"),
        "PLUTO_HOST": "10.0.0.9",
        "PLUTO_USER": "pi",
        "PLUTO_PASS": "secret",
    })
    out = subprocess.check_output(
        [sys.executable, "-c",
         "from liblora.hw import probe as p; print(' '.join(p.ssh_args('true')))"],
        env=env, text=True,
    )
    assert "pi@10.0.0.9" in out
    assert "secret" in out
    assert "root@192.168.2.1" not in out
