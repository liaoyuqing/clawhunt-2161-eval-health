"""Decile and band tables."""

from __future__ import annotations

import numpy as np
import pytest

from cal_eval_health import binning


def test_decile_table_covers_every_row(fixture_arrays):
    risk, labels = fixture_arrays
    health = -risk
    edges = binning.decile_edges(health)
    rows = binning.decile_table(health, labels, edges)
    assert len(rows) == 10
    assert sum(row["n"] for row in rows) == labels.size
    assert rows[-1]["cumulative_capture"] == pytest.approx(1.0, abs=1e-12)
    assert rows[0]["churn_rate"] > rows[-1]["churn_rate"]
    assert [row["decile"] for row in rows] == list(range(1, 11))


def test_band_curve_covers_the_five_fixed_bands(fixture_arrays):
    risk, labels = fixture_arrays
    rows = binning.band_table(-risk, labels)
    assert [row["band"] for row in rows] == list(binning.BAND_LABELS)
    assert sum(row["n"] for row in rows) == labels.size
    for row in rows:
        assert row["churn_rate"] is None or 0.0 <= row["churn_rate"] <= 1.0


def test_band_assignment_on_the_edges():
    health = np.array([0.0, 20.0, 39.99, 40.0, 99.99, 100.0])
    assert list(binning.assign_bands(health)) == [0, 1, 1, 2, 4, 4]


def test_constant_scores_do_not_crash():
    health = np.full(60, 42.0)
    labels = np.array([0, 1] * 30)
    edges = binning.decile_edges(health)
    rows = binning.decile_table(health, labels, edges)
    assert sum(row["n"] for row in rows) == 60
    assert sum(1 for row in rows if row["n"] == 0) == 9
    assert rows[-1]["churn_rate"] == pytest.approx(0.5, abs=1e-12)


def test_empty_decile_reports_no_rate():
    health = np.array([10.0, 11.0, 12.0, 13.0])
    labels = np.array([0, 1, 0, 1])
    edges = binning.decile_edges(health)
    rows = binning.decile_table(health, labels, edges)
    assert any(row["n"] == 0 and row["churn_rate"] is None for row in rows)
