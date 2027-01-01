"""Collision capture, synthesis and scoring tools follow run configs.

The baseline config is SF7/BW125, 8 B, preamble 8, sync 0x12, 2.5 MSPS.
These checks cover the extended configs: a 16-symbol preamble, another sync
byte, BW500 and the one-sample-per-chip receiver.
"""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import collision_capture  # noqa: E402
import collision_score  # noqa: E402
import collision_score_c  # noqa: E402
import collision_summary  # noqa: E402
import collision_synth  # noqa: E402

from liblora.acquire import demodulate  # noqa: E402
from liblora.hw.interop import interop_payload  # noqa: E402


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _rows(run):
    with open(os.path.join(run, "scored.jsonl")) as f:
        return [json.loads(line) for line in f]


def test_synth_supports_preamble_sync_bw_and_one_sps(tmp_path):
    run = tmp_path / "run"
    argv = [
        "--out", str(run), "--sf", "7", "--bw", "500000", "--cr", "1",
        "--len", "8", "--preamble", "16", "--sync", "0x2B", "--os", "1",
        "--gap", "6", "--trials", "1", "--min", "40", "--max", "40",
        "--snr", "25", "--seed", "2",
    ]
    assert collision_synth.main(argv) == 0
    meta = _read_json(run / "run.json")
    assert meta["sf"] == 7
    assert meta["bw_khz"] == 500
    assert meta["preamble"] == 16
    assert meta["sync_word"] == 0x2B
    assert meta["fs"] == 500_000

    trials = [json.loads(line) for line in open(run / "trials.jsonl")]
    solo = next(t for t in trials if t["kind"] == "solo-strong")
    iq = collision_score.load_iq(os.path.join(str(run), solo["name"] + ".iq"))
    results = demodulate(iq, 7, 500e3, fs=500e3, rf_hz=meta["freq_hz"], sync_words=(0x2B,))
    strong = bytes.fromhex(meta["senders"]["strong"]["payload_hex"])
    assert any(r.crc_ok and bytes(r.payload) == strong
               and r.preamble_len == 16 for r in results)


def test_score_and_summary_follow_preamble_sync_and_bw(tmp_path):
    run = tmp_path / "run"
    argv = [
        "--out", str(run), "--sf", "7", "--bw", "500000", "--cr", "1",
        "--len", "8", "--preamble", "16", "--sync", "0x2B", "--os", "1",
        "--gap", "6", "--trials", "1", "--min", "44", "--max", "44",
        "--ppm-strong", "2.1", "--ppm-weak", "2.3",
        "--snr", "25", "--seed", "3",
    ]
    assert collision_synth.main(argv) == 0
    assert collision_score.main([str(run)]) == 0
    rows = _rows(run)
    pair = next(r for r in rows if r["kind"] == "pair")
    assert pair["loc"]["strong"]["placed"] and pair["loc"]["weak"]["placed"]
    assert abs(pair["placement_sym"] - 44.0) < 0.1
    assert abs(pair["gap_db"] - 6.0) < 1.0
    assert pair["liblora"] == {"strong": True, "weak": True}

    name, cells, _gap = collision_summary.summarize(str(run))
    assert name == "run"
    assert "clear+" in cells


def test_summary_uses_the_run_preamble(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    meta = {
        "sf": 7, "bw_khz": 125, "cr": 1, "payload_len": 8, "preamble": 16,
        "senders": {
            "strong": {"serial": "SYNTH-STRONG", "payload_hex": "00"},
            "weak": {"serial": "SYNTH-WEAK", "payload_hex": "01"},
        },
    }
    (run / "run.json").write_text(json.dumps(meta))
    row = {
        "trial": 0, "kind": "pair", "placement_sym": 12.0,
        "gap_db": 6.0, "source": "measured",
        "listener": {"strong": True, "weak": False},
        "liblora": {"strong": True, "weak": False},
    }
    (run / "scored.jsonl").write_text(json.dumps(row) + "\n")
    _name, cells, _gap = collision_summary.summarize(str(run))
    assert "near" in cells, "a 16-symbol preamble puts placement 12 in near"
    assert "B" not in cells


def test_score_rescores_at_one_sample_per_chip(tmp_path):
    run = tmp_path / "run"
    argv = [
        "--out", str(run), "--sf", "7", "--bw", "125000", "--cr", "1",
        "--len", "8", "--gap", "6", "--trials", "1", "--min", "36",
        "--max", "36", "--ppm-strong", "2.1", "--ppm-weak", "2.3",
        "--snr", "25", "--seed", "4",
    ]
    assert collision_synth.main(argv) == 0
    meta = _read_json(run / "run.json")
    assert meta["fs"] == 2_500_000
    assert collision_score.main([str(run), "--os", "1"]) == 0
    pair = next(r for r in _rows(run) if r["kind"] == "pair")
    assert pair["loc"]["strong"]["placed"] and pair["loc"]["weak"]["placed"]
    assert abs(pair["placement_sym"] - 36.0) < 0.1
    assert pair["liblora"] == {"strong": True, "weak": True}


def test_capture_config_commands_carry_preamble_sync_and_bw():
    cmds = collision_capture.config_commands(
        7, 500_000, 4, 2, b"\x00\x01", 915_000_000, preamble=16, sync_word=0x2B)
    assert "BW=2" in cmds
    assert "PRE=16" in cmds
    assert "SYNC=0x2B" in cmds


def test_capture_metadata_and_decimation_follow_the_run_config(tmp_path):
    meta = collision_capture.build_meta(
        sf=7, bw_khz=500, cr=1, plen=8, freq_hz=915_000_000, fs=500_000,
        gain_db=12.0, packet_s=0.01, preamble=16, sync_word=0x2B,
        senders={"strong": {"serial": "S"}, "weak": {"serial": "W"}},
        listener="L", argv=[])
    assert meta["preamble"] == 16
    assert meta["sync_word"] == 0x2B
    assert meta["fs"] == 500_000

    # A decimated capture becomes a shorter one-sample-per-chip file and its
    # sidecar records the new rate.
    fs, bw = 2_500_000.0, 125_000.0
    t = np.arange(4000)
    x = (np.exp(2j * np.pi * 5000.0 * t / fs) * 100.0).astype(np.complex64)
    path = tmp_path / "tone.iq"
    collision_score.save_iq(str(path), x)
    side = {"sample_rate_hz": int(fs), "n_samples": len(x),
            "duration_ms": round(len(x) / fs * 1000)}
    (tmp_path / "tone.json").write_text(json.dumps(side))
    info = collision_capture.decimate_capture_file(
        str(path), fs, bw, target_os=1)
    assert info["sample_rate_hz"] == 125_000
    assert info["n_samples"] == len(x) // 20
    new_side = _read_json(tmp_path / "tone.json")
    assert new_side["sample_rate_hz"] == 125_000
    assert new_side["n_samples"] == len(x) // 20


def test_score_c_passes_a_nondefault_sync_and_decimates(tmp_path, monkeypatch):
    meta = {
        "sf": 7, "bw_khz": 125, "cr": 1, "payload_len": 8, "sync_word": 0x2B,
        "freq_hz": 915_000_000, "fs": 2_500_000, "preamble": 16,
        "senders": {"strong": {"payload_hex": "0011223344556677"}},
    }
    args = collision_score_c.tool_args(meta, "x.iq")
    assert "--sync" in args and "0x2B" in args
    assert "--sync" not in collision_score_c.tool_args(
        {**meta, "sync_word": 0x12}, "x.iq")

    iq_path = tmp_path / "t.iq"
    t = np.arange(2000)
    collision_score.save_iq(str(iq_path),
                            np.exp(2j * np.pi * 1000.0 * t / 2.5e6).astype(
                                np.complex64))
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return type("R", (), {"stdout": "rc=0 ok=1 hex=0011223344556677\n"})()

    monkeypatch.setattr(collision_score_c.subprocess, "run", fake_run)
    got = collision_score_c.decode(str(iq_path), meta, str(tmp_path),
                                   target_os=1)
    assert got == ["0011223344556677"]
    assert "--sync" in seen["cmd"] and "0x2B" in seen["cmd"]
    side = _read_json(tmp_path / "t.json")
    assert side["sample_rate_hz"] == 125_000


def test_score_workers_match_the_serial_scoring(tmp_path):
    run = tmp_path / "run"
    argv = [
        "--out", str(run), "--sf", "7", "--bw", "125000", "--cr", "1",
        "--len", "8", "--gap", "6", "--trials", "1", "--min", "36",
        "--max", "36", "--snr", "25", "--seed", "5",
    ]
    assert collision_synth.main(argv) == 0
    assert collision_score.main([str(run), "--no-liblora"]) == 0
    serial_rows = _rows(run)
    assert collision_score.main([str(run), "--no-liblora", "--workers", "2"],
                                ) == 0
    parallel_rows = _rows(run)
    assert parallel_rows == serial_rows
