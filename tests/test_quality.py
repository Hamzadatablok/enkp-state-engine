"""Tests for the data-quality gate and the daily-log reader (synthetic data only)."""
import datetime as dt
import os
import warnings

import numpy as np
import pytest

from enkp_state import (
    DataQualityError,
    StateEstimationPipeline,
    check_quality,
    generate_hand_logged,
    generate_subject,
    read_daily_log_csv,
)

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "hand_logged_sample.csv")


def _dates(n, start=dt.date(2026, 1, 1)):
    return [start + dt.timedelta(days=i) for i in range(n)]


def _flags(report, name):
    return next(c for c in report.columns if c.name == name).flags


# ------------------------------------------------------------------ the gate #
def test_simulated_wearable_data_passes():
    sig, _ = generate_subject(n_days=120, seed=1)
    r = check_quality(sig, dates=_dates(120))
    assert r.verdict == "ok"
    assert r.ok_for_inference
    assert r.missing_signals == []


def test_simulated_hand_logged_diary_fails_with_reasons():
    cols, dates = generate_hand_logged(n_days=200, seed=0)
    r = check_quality(cols, dates=dates)
    assert r.verdict == "fail"
    assert set(r.missing_signals) == {"hrv", "rhr", "skin_temp", "resp_rate", "sleep_quality"}
    assert "constant" in _flags(r, "pain_lower_back")
    assert "dominant value" in _flags(r, "sleep_hours")
    assert "rounded to 0/5" in _flags(r, "heart_rate")
    assert "empty" in _flags(r, "custom_score")


def test_constant_and_dominant_detection():
    r = check_quality({"a": [1] * 50, "b": [7.0] * 40 + [6.0] * 10, "c": list(range(50))})
    assert "constant" in _flags(r, "a")
    assert "dominant value" in _flags(r, "b")
    assert _flags(r, "c") == []


def test_heaping_only_on_measured_columns():
    rounded = [60, 65, 70, 75, 80, 85] * 5
    r = check_quality({"heart_rate": rounded, "pushups": rounded})
    assert "rounded to 0/5" in _flags(r, "heart_rate")
    assert not any("rounded" in f for f in _flags(r, "pushups"))


def test_zero_placeholders_and_implausible_values():
    r = check_quality({"bp_diastolic": [80, 78, 0, 16, 82, 79]})
    flags = " ".join(_flags(r, "bp_diastolic"))
    assert "0 typed for 'not measured' (1)" in flags
    assert "1 implausible value(s)" in flags


def test_height_is_not_flagged_as_constant():
    r = check_quality({"height_cm": [180] * 30})
    assert _flags(r, "height_cm") == []


def test_missing_day_runs_are_reported():
    sig, _ = generate_subject(n_days=60, seed=2)
    d = _dates(60)
    keep = [i for i in range(60) if not 20 <= i < 40]
    sub = {k: v[keep] for k, v in sig.items()}
    r = check_quality(sub, dates=[d[i] for i in keep])
    assert r.longest_gap_days == 20
    assert r.missing_ranges == ["2026-01-21 to 2026-02-09"]
    assert r.verdict == "warn"


def test_report_round_trips_to_dict_and_text():
    cols, dates = generate_hand_logged(n_days=60, seed=1)
    r = check_quality(cols, dates=dates)
    d = r.to_dict()
    assert d["verdict"] == "fail" and d["ok_for_inference"] is False
    assert "DATA QUALITY GATE: FAIL" in r.summary()


# --------------------------------------------------------------- pipeline use #
def test_pipeline_refuses_when_signals_are_absent():
    cols, _ = generate_hand_logged(n_days=60, seed=1)
    with pytest.raises(DataQualityError):
        StateEstimationPipeline().fit(cols)


def test_pipeline_strict_refuses_coarse_signals_and_warn_mode_warns():
    sig, _ = generate_subject(n_days=120, seed=3)
    coarse = dict(sig)
    coarse["hrv"] = np.full(120, 50.0)
    coarse["skin_temp"] = np.full(120, 33.5)
    coarse["resp_rate"] = np.full(120, 14.0)
    with pytest.raises(DataQualityError):
        StateEstimationPipeline(quality_gate="strict").fit(coarse)
    with pytest.warns(UserWarning, match="DATA QUALITY GATE: FAIL"):
        StateEstimationPipeline(quality_gate="warn", n_init=1).fit(coarse)


def test_pipeline_gate_silent_on_good_data():
    sig, _ = generate_subject(n_days=120, seed=4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pipe = StateEstimationPipeline(n_init=1).fit(sig)
    assert pipe.quality_report_.verdict == "ok"


# ------------------------------------------------------------------ the reader #
def test_reader_handles_bom_order_blanks_and_types():
    log = read_daily_log_csv(FIXTURE)
    assert len(log) == 5
    assert log.dates[0] == dt.date(2025, 5, 1) and log.dates[-1] == dt.date(2025, 5, 6)
    assert "date" not in log.columns and "heart_rate" in log.columns
    assert log.columns["notes"][1] == "note with, a comma"      # quoted comma kept
    assert log.columns["duration_min"][2] == ""                  # blank cell kept blank
    assert log.columns["duration_min"][3] == "00"                # parsed as 0 by the gate
    assert log.source_names["heart_rate"] == "Heart Rate"


def test_reader_check_finds_fixture_problems():
    r = read_daily_log_csv(FIXTURE).check()
    assert r.verdict == "fail"
    assert r.missing_ranges == ["2025-05-03"]
    assert "constant" in _flags(r, "pain_wrist")
    assert any("0 typed" in f for f in _flags(r, "height_cm"))
    assert any("implausible" in f for f in _flags(r, "height_cm"))   # 17 instead of 170
    assert "empty" in _flags(r, "ncwp_score")
    assert "notes" not in [c.name for c in r.columns]


def test_reader_lenient_mapping():
    r = read_daily_log_csv(FIXTURE).check(lenient=True)
    assert "rhr" not in r.missing_signals and "sleep_quality" not in r.missing_signals


def test_check_cli_demo_and_file(tmp_path, capsys):
    from enkp_state.check import main

    assert main(["--demo"]) == 0
    out = tmp_path / "r.json"
    assert main([FIXTURE, "--json", str(out)]) == 0
    assert out.exists()
    assert "DATA QUALITY GATE" in capsys.readouterr().out
