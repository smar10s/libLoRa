"""Tests for the 10% PER extraction from sensitivity sweeps."""

import json

import pytest

from tools.sensitivity_summary import per_at_target, summarize


def _rows(sf: int, cr: int, plen: int, points: list[tuple[float, float]]):
    return [
        {"sf": sf, "cr": cr, "payload_len": plen, "snr_db": snr,
         "per": per, "trials": 100, "errors": round(per * 100)}
        for snr, per in points
    ]


def test_per_at_target_interpolates_between_bracketing_points():
    rows = _rows(7, 1, 32, [(-4.0, 0.0), (-5.0, 0.05), (-6.0, 0.20)])

    assert per_at_target(rows) == pytest.approx(-5.333, abs=0.001)


def test_per_at_target_returns_an_exact_hit():
    rows = _rows(7, 1, 32, [(-4.0, 0.0), (-5.0, 0.10), (-6.0, 0.20)])

    assert per_at_target(rows) == -5.0


def test_per_at_target_returns_none_without_a_bracket():
    rows = _rows(7, 1, 32, [(-4.0, 0.0), (-5.0, 0.05)])

    assert per_at_target(rows) is None


def test_summarize_fills_theory_and_loss_and_is_json_safe():
    rows = _rows(7, 1, 32, [(-6.0, 0.05), (-7.0, 0.20)])
    summary = summarize(rows)

    assert len(summary) == 1
    row = summary[0]
    assert row["measured_db"] == pytest.approx(-6.33, abs=0.001)
    assert row["theory_db"] == pytest.approx(-8.13, abs=0.01)
    assert row["loss_db"] == pytest.approx(1.8, abs=0.01)
    json.dumps(summary)


def test_summarize_marks_an_unbracketed_group():
    summary = summarize(_rows(5, 1, 32, [(-2.0, 0.0), (-3.0, 0.05)]))

    assert summary[0]["brackets_target"] is False


def test_summarize_uses_the_row_bandwidth():
    rows = _rows(12, 1, 255, [(-20.0, 0.05), (-21.0, 0.20)])
    for row in rows:
        row["bw_khz"] = 500
    summary = summarize(rows)

    assert summary[0]["bw_khz"] == 500
    assert summary[0]["theory_db"] == pytest.approx(-21.51, abs=0.01)
    assert summary[0]["loss_db"] == pytest.approx(
        summary[0]["measured_db"] - summary[0]["theory_db"], abs=0.01)
