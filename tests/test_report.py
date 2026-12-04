"""Report assembly and the pending-review run record."""

from __future__ import annotations

import pytest

from cal_eval_health import report
from cal_eval_health.data import Record


def test_run_record_stays_pending_until_reviewed(fixture_records):
    result = report.evaluate(fixture_records, seed=5, n_resamples=20)
    record = report.build_run_record(result)
    assert record["status"] == "pending_review"
    assert record["requires_human_review"] is True
    assert record["applied"] is False
    assert record["module"] == "cal.eval-health"
    assert record["metrics"]["auc"] == result["metrics"]["auc"]["value"]


def test_recommendation_grade_tracks_auc():
    assert report.recommend(0.85)["discrimination_grade"] == "strong"
    assert report.recommend(0.75)["discrimination_grade"] == "acceptable"
    assert report.recommend(0.65)["discrimination_grade"] == "weak"
    assert report.recommend(0.55)["discrimination_grade"] == "insufficient"


def test_single_class_sample_is_rejected():
    records = [
        Record("ent-" + str(index % 4), "Venue-A", "Tier-Basic", "Stage-Launch", float(index), 0)
        for index in range(40)
    ]
    with pytest.raises(report.EvaluationError):
        report.evaluate(records, n_resamples=5)


def test_one_enterprise_cannot_be_resampled():
    records = [
        Record("ent-only", "Venue-A", "Tier-Basic", "Stage-Launch", float(20 + index), index % 2)
        for index in range(40)
    ]
    with pytest.raises(ValueError):
        report.evaluate(records, n_resamples=5)


def test_defaults_match_the_agreed_definitions():
    assert report.DEFAULT_SEED == 20240101
    assert report.DEFAULT_RESAMPLES == 1000
    assert report.DEFAULT_ALPHA == 0.05
