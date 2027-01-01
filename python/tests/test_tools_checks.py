"""Regression tests for the standalone analysis and hardware tools."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from liblora.hw.rak import packet_seconds

REPO = Path(__file__).resolve().parents[2]


def test_recapture_validation_timeout_covers_long_payloads(monkeypatch):
    from tools import recapture_vectors as rv

    seen = {}

    class _Rak:
        def configure(self, *a, **k):
            pass

        def rx(self, timeout=5.0):
            seen["timeout"] = timeout
            return b""

    monkeypatch.setattr(rv, "load_vector", lambda path: (
        np.zeros(64, dtype=np.complex64), {"sample_rate_hz": 2_500_000}))
    monkeypatch.setattr(rv, "trim_to_packet", lambda iq: iq)
    monkeypatch.setattr(rv, "transmit", lambda *a, **k: 0)
    monkeypatch.setattr(rv.time, "sleep", lambda _s: None)
    client = SimpleNamespace(tx_stop=lambda: None)
    payload = "00" * 255
    assert rv.validate_one(client, _Rak(), "/tmp/out", 12, 125_000, 4,
                           255, payload) is None
    floor = packet_seconds(12, 125_000, 4, 255)
    assert seen["timeout"] >= floor + 5.0
    assert seen["timeout"] > 5.0


def test_recapture_docstring_reports_current_vector_count():
    from tools import recapture_vectors as rv

    assert "96 golden vectors" in (rv.__doc__ or "")
    assert "72 golden" not in (rv.__doc__ or "")


@pytest.mark.parametrize("modname,args", [
    ("sensitivity_sweep",
     (7, 1, 32, 125.0, 2_500_000.0, 20.0, 1)),
    ("cfo_sweep",
     (7, 1, 32, 125.0, 2_500_000.0, 20.0, 0.0, 1)),
    ("sfo_sweep",
     (7, 1, 32, 125.0, 2_500_000.0, 20.0, 0.0, 1)),
])
def test_sweep_workers_do_not_swallow_decoder_crashes(
    monkeypatch, modname, args
):
    mod = importlib.import_module("tools." + modname)
    monkeypatch.setattr(mod, "demodulate",
                        lambda *a, **k: (_ for _ in ()).throw(
                            ValueError("decoder bug")))
    with pytest.raises(ValueError, match="decoder bug"):
        mod._run_trial(*args)


def test_sensitivity_helper_does_not_swallow_decoder_crashes(monkeypatch):
    import tests.test_sensitivity as ts

    monkeypatch.setattr(ts, "demodulate",
                        lambda *a, **k: (_ for _ in ()).throw(
                            IndexError("decoder crash")))
    with pytest.raises(IndexError, match="decoder crash"):
        ts._run_trials(7, 1, 1, 20.0, trials=1)


def _inline_pool(captured):
    class _Pool:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, *job):
            captured.append(job)
            fut = Future()
            fut.set_result({"ok": True, "crc_fail": False,
                            "decode_fail": False, "dt": 0.0})
            return fut

    return _Pool


def test_sfo_sweep_uses_each_payload_lengths_snr_baseline(monkeypatch):
    from tools import sfo_sweep as sf

    captured = []
    monkeypatch.setattr(sf, "ProcessPoolExecutor", _inline_pool(captured))
    monkeypatch.setattr(sys, "argv", [
        "sfo_sweep.py", "--sf", "7", "--plen", "32,255", "--eps", "0",
        "--trials", "1",
    ])
    assert sf.main() == 0
    snr_by_plen = {}
    for job in captured:
        # (sf, cr, plen, bw_khz, fs, snr_db, eps, seed)
        snr_by_plen[job[2]] = job[5]
    assert snr_by_plen[32] == round(
        sf.SENSITIVITY_10PCT_32B[7] + sf.SNR_MARGIN, 1)
    assert snr_by_plen[255] == round(
        sf.SENSITIVITY_10PCT_255B[7] + sf.SNR_MARGIN, 1)
    assert snr_by_plen[32] != snr_by_plen[255]


def _measured_10pct(path: Path) -> dict[int, float]:
    from tools.sensitivity_summary import per_at_target

    doc = json.loads(path.read_text())
    rows = doc["results"]
    out = {}
    for sf in range(5, 13):
        subset = [r for r in rows if r["sf"] == sf and r["cr"] == 1]
        value = per_at_target(subset)
        assert value is not None, f"no 10% bracket for SF{sf}"
        out[sf] = value
    return out


def test_sweep_thresholds_match_the_sensitivity_data():
    from tools import cfo_sweep, sfo_sweep

    data = REPO / "docs" / "data" / "sensitivity"
    want_32 = _measured_10pct(data / "bw125-32b.json")
    want_255 = _measured_10pct(data / "bw125-255b.json")
    for sf, value in want_32.items():
        assert cfo_sweep.SENSITIVITY_10PCT[sf] == pytest.approx(
            value, abs=0.06), f"cfo SF{sf}"
        assert sfo_sweep.SENSITIVITY_10PCT_32B[sf] == pytest.approx(
            value, abs=0.06), f"sfo 32B SF{sf}"
    for sf, value in want_255.items():
        assert sfo_sweep.SENSITIVITY_10PCT_255B[sf] == pytest.approx(
            value, abs=0.06), f"sfo 255B SF{sf}"


def test_interop_decoder_watchdog_kills_a_hung_process():
    from tools import interop_decoder_c as idc

    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; print('READY', flush=True); time.sleep(30)"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    t0 = time.monotonic()
    result = idc._consume_process(proc, 0.3, lambda: None)
    elapsed = time.monotonic() - t0
    assert result is None
    assert elapsed < 5.0
    assert proc.poll() is not None


def test_interop_decoder_drains_stderr_without_deadlock():
    from tools import interop_decoder_c as idc

    code = (
        "import sys\n"
        "sys.stderr.write('e' * 200000)\n"
        "sys.stderr.flush()\n"
        "print('READY', flush=True)\n"
        "print('DECODED AABB', flush=True)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    called = []
    result = idc._consume_process(proc, 5.0, lambda: called.append(1))
    assert result == "AABB"
    assert called == [1]


def test_dump_capture_symbols_default_is_short_and_missing_is_error(
    tmp_path, monkeypatch
):
    from tools import dump_capture_symbols as dcs

    caps = tmp_path / "caps"
    caps.mkdir()
    for name in ("sf7_bw125_cr1", "sf7_bw125_cr1_len255", "sf8_bw125_cr1_len2"):
        (caps / (name + ".iq")).write_bytes(b"")
    seen = []

    def fake_dump(iq_path, outdir):
        seen.append(Path(iq_path).stem)
        return str(Path(outdir) / (Path(iq_path).stem + ".sym"))

    monkeypatch.setattr(dcs, "dump_one", fake_dump)
    out = tmp_path / "out"
    assert dcs.main(["--captures", str(caps), "--out", str(out)]) == 0
    assert set(seen) == {"sf7_bw125_cr1", "sf8_bw125_cr1_len2"}
    seen.clear()
    assert dcs.main(["--captures", str(caps), "--out", str(out),
                     "--long"]) == 0
    assert seen == ["sf7_bw125_cr1_len255"]
    assert dcs.main(["--captures", str(tmp_path / "missing"),
                     "--out", str(out)]) != 0
    seen.clear()
    bad_out = tmp_path / "bad_out"
    assert dcs.main(["--captures", str(caps), "--out", str(bad_out),
                     "missing_name"]) != 0
    assert seen == []
    assert not bad_out.exists()
    bad_out2 = tmp_path / "bad_out2"
    assert dcs.main(["--captures", str(tmp_path / "missing"),
                     "--out", str(bad_out2)]) != 0
    assert not bad_out2.exists()


def test_busy_duty_rejects_empty_rows():
    from tools import busy_duty

    with pytest.raises(RuntimeError, match="no windows"):
        busy_duty._summary([])


def test_busy_duty_rejects_zero_windows(monkeypatch):
    from tools import busy_duty

    monkeypatch.setattr(busy_duty.pl, "probe_path", lambda: Path(__file__))
    monkeypatch.setattr(sys, "argv", ["busy_duty.py", "--windows", "0"])
    assert busy_duty.main() == 2


def test_busy_duty_reports_failure_and_restores_daemon(monkeypatch):
    from tools import busy_duty

    class _BoomRak:
        def __init__(self, *a, **k):
            raise RuntimeError("no RAK")

    monkeypatch.setattr(busy_duty.pl, "probe_path", lambda: Path(__file__))
    monkeypatch.setattr(busy_duty.pl, "deploy", lambda _p: False)
    restored = []
    monkeypatch.setattr(busy_duty.pl, "restore_daemon",
                        lambda was: restored.append(was))
    monkeypatch.setattr(busy_duty, "Rak", _BoomRak)
    monkeypatch.setattr(sys, "argv", ["busy_duty.py", "--log", ""])
    assert busy_duty.main() != 0
    assert restored == [False]


def test_collision_summary_help_and_unknown_argument():
    from tools import collision_summary
    with pytest.raises(SystemExit) as exc:
        collision_summary.main(["--help"])
    assert exc.value.code == 0
    with pytest.raises(SystemExit) as exc:
        collision_summary.main(["--not-an-option"])
    assert exc.value.code == 2


def test_probe_pluto_env_overrides_target_and_password():
    import os

    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(REPO / "python"),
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


def test_interop_decoder_propagates_trigger_errors():
    from tools import interop_decoder_c as idc

    proc = subprocess.Popen(
        [sys.executable, "-c",
         "import time; print('READY', flush=True); time.sleep(30)"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )

    def boom():
        raise RuntimeError("trigger failed")

    with pytest.raises(RuntimeError, match="trigger failed"):
        idc._consume_process(proc, 5.0, boom)
    assert proc.poll() is not None
