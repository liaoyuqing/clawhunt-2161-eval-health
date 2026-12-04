"""End to end behaviour of the command line tool."""

from __future__ import annotations

import json

from cal_eval_health.cli import main


def test_cli_writes_report_record_and_figures(tmp_path, fixture_path):
    out = tmp_path / "out"
    assert main(["--input", str(fixture_path), "--out", str(out), "--bootstrap", "30"]) == 0

    payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert payload["schema"] == "cal-eval-health/report-v1"
    with fixture_path.open("r", encoding="utf-8") as handle:
        expected_rows = sum(1 for _ in handle) - 1
    assert payload["input"]["rows"] == expected_rows
    assert payload["config"]["bootstrap_resamples"] == 30
    assert payload["config"]["min_segment_sample"] == 50
    assert payload["config"]["bootstrap_unit"] == "enterprise_id"
    for name in ("auc", "pr_auc", "ks"):
        assert 0.0 <= payload["metrics"][name]["value"] <= 1.0
        assert len(payload["metrics"][name]["ci95"]) == 2
    assert len(payload["decile_table"]) == 10
    assert len(payload["band_curve"]) == 5
    assert set(payload["segments"]) == {"site", "tier", "stage"}
    assert payload["segments"]["site"]["Venue-Epsilon"] == {"n": 37}

    for name in ("roc_curve.png", "pr_curve.png", "decile_churn.png", "band_churn.png"):
        figure = out / "figures" / name
        assert figure.exists()
        assert figure.stat().st_size > 5000

    record = json.loads((out / "calibration-run-record.json").read_text(encoding="utf-8"))
    assert record["status"] == "pending_review"
    assert record["applied"] is False
    assert record["requires_human_review"] is True
    assert record["side_effects"] == {
        "online_config_modified": False,
        "outbound_delivery": False,
        "money_calculation": False,
    }
    assert record["metrics"]["auc"] == payload["metrics"]["auc"]["value"]


def test_cli_skips_figures_when_asked(tmp_path, fixture_path):
    out = tmp_path / "plain"
    assert main(["--input", str(fixture_path), "--out", str(out), "--bootstrap", "10", "--no-figures"]) == 0
    assert not (out / "figures").exists()


def test_cli_rejects_a_missing_column(tmp_path):
    broken = tmp_path / "broken.csv"
    broken.write_text("enterprise_id,site,tier,stage,health_score" + chr(10) + "ent-1,Venue-A,Tier-Basic,Stage-Launch,50" + chr(10), encoding="utf-8")
    assert main(["--input", str(broken), "--out", str(tmp_path / "out")]) == 2


def test_cli_rejects_a_single_class_sample(tmp_path):
    path = tmp_path / "one-class.csv"
    rows = ["enterprise_id,site,tier,stage,health_score,churn_90d"]
    for index in range(40):
        rows.append("ent-" + str(index % 5) + ",Venue-A,Tier-Basic,Stage-Launch," + str(30 + index) + ",0")
    path.write_text(chr(10).join(rows) + chr(10), encoding="utf-8")
    assert main(["--input", str(path), "--out", str(tmp_path / "out")]) == 2


def test_report_carries_no_generation_timestamp(tmp_path, fixture_path):
    out = tmp_path / "stamp"
    assert main(["--input", str(fixture_path), "--out", str(out), "--bootstrap", "20", "--no-figures"]) == 0
    text = (out / "report.json").read_text(encoding="utf-8")
    for token in ("generated_at", "timestamp", "created_at", "run_at"):
        assert token not in text
