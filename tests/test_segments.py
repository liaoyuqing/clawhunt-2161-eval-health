"""AC2: a segment below the minimum sample size reports only its row count."""

from __future__ import annotations

import pytest

from cal_eval_health import report


def test_small_segment_reports_only_the_row_count(make_block):
    records = make_block("Venue-Small", 49, 2, 11) + make_block("Venue-Large", 160, 8, 12)
    result = report.evaluate(records, seed=3, n_resamples=25)
    entry = result["segments"]["site"]["Venue-Small"]
    assert entry == {"n": 49}
    assert set(entry) == {"n"}


def test_threshold_boundary_is_inclusive(make_block):
    records = make_block("Venue-Edge", 50, 3, 21) + make_block("Venue-Bulk", 200, 8, 22)
    at_threshold = report.evaluate(records, seed=3, n_resamples=25, min_segment_sample=50)
    assert "auc" in at_threshold["segments"]["site"]["Venue-Edge"]

    below = report.evaluate(records, seed=3, n_resamples=25, min_segment_sample=51)
    assert below["segments"]["site"]["Venue-Edge"] == {"n": 50}


def test_large_segment_keeps_metrics_and_interval(make_block):
    records = make_block("Venue-Small", 49, 2, 11) + make_block("Venue-Large", 220, 8, 12)
    result = report.evaluate(records, seed=4, n_resamples=30)
    entry = result["segments"]["site"]["Venue-Large"]
    assert entry["n"] == 220
    assert 0.0 <= entry["auc"] <= 1.0
    low, high = entry["auc_ci95"]
    assert low <= high
    assert entry["auc_valid_resamples"] >= 1


def test_every_dimension_applies_the_same_rule(make_block):
    records = make_block("Venue-One", 40, 2, 31, tier="Tier-Small", stage="Stage-Small")
    records += make_block("Venue-Two", 180, 6, 32, tier="Tier-Bulk", stage="Stage-Bulk")
    result = report.evaluate(records, seed=5, n_resamples=20)
    assert result["segments"]["tier"]["Tier-Small"] == {"n": 40}
    assert result["segments"]["stage"]["Stage-Small"] == {"n": 40}
    assert result["segments"]["tier"]["Tier-Bulk"]["n"] == 180
    assert result["segments"]["stage"]["Stage-Bulk"]["n"] == 180


def test_suppressed_entry_is_json_safe(make_block):
    records = make_block("Venue-Small", 37, 2, 41) + make_block("Venue-Large", 120, 6, 42)
    result = report.evaluate(records, seed=6, n_resamples=15)
    payload = report.dumps_report(result)
    assert '"n": 37' in payload
    assert "Venue-Small" in payload
    with pytest.raises(TypeError):
        report.dumps_report({"bad": object()})
