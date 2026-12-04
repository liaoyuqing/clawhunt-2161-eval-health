"""AC3: the same input and seed reproduce every confidence interval."""

from __future__ import annotations

import json

from cal_eval_health import report
from cal_eval_health.cli import main


def test_same_seed_reproduces_every_number(fixture_records):
    first = report.evaluate(fixture_records, seed=424242, n_resamples=40)
    second = report.evaluate(fixture_records, seed=424242, n_resamples=40)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["metrics"]["auc"]["ci95"] == second["metrics"]["auc"]["ci95"]
    assert first["metrics"]["ks"]["ci95"] == second["metrics"]["ks"]["ci95"]


def test_cli_report_is_byte_identical(tmp_path, fixture_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    assert main(["--input", str(fixture_path), "--out", str(first), "--bootstrap", "40", "--no-figures"]) == 0
    assert main(["--input", str(fixture_path), "--out", str(second), "--bootstrap", "40", "--no-figures"]) == 0
    assert (first / "report.json").read_bytes() == (second / "report.json").read_bytes()
    assert (first / "calibration-run-record.json").read_bytes() == (second / "calibration-run-record.json").read_bytes()


def test_different_seed_moves_the_interval(fixture_records):
    first = report.evaluate(fixture_records, seed=1, n_resamples=40)
    second = report.evaluate(fixture_records, seed=2, n_resamples=40)
    assert first["metrics"]["auc"]["ci95"] != second["metrics"]["auc"]["ci95"]


def test_interval_brackets_the_point_estimate(fixture_records):
    result = report.evaluate(fixture_records, seed=7, n_resamples=200)
    low, high = result["metrics"]["auc"]["ci95"]
    assert low < result["metrics"]["auc"]["value"] < high
    assert result["metrics"]["auc"]["valid_resamples"] >= 190


def test_committed_sample_matches_a_fresh_run(fixture_records, sample_path):
    fresh = report.dumps_report(report.evaluate(fixture_records))
    assert sample_path.read_text(encoding="utf-8") == fresh
