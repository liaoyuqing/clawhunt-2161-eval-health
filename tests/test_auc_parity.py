"""AC1: the ROC AUC agrees with scikit-learn to better than 1e-9."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from cal_eval_health import metrics


def test_auc_matches_sklearn_on_fixture(fixture_arrays):
    risk, labels = fixture_arrays
    ours = metrics.roc_auc(risk, labels)
    reference = roc_auc_score(labels, risk)
    assert abs(ours - reference) < 1e-9


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_auc_matches_sklearn_with_tied_scores(seed):
    generator = np.random.default_rng(seed)
    size = 400
    risk = np.round(generator.normal(size=size), 1)
    chance = 1.0 / (1.0 + np.exp(-1.5 * risk))
    labels = (generator.random(size) < chance).astype(int)
    labels[0] = 1
    labels[1] = 0
    assert abs(metrics.roc_auc(risk, labels) - roc_auc_score(labels, risk)) < 1e-9


def test_auc_matches_sklearn_on_a_tiny_hand_checked_sample():
    risk = np.array([1.0, 2.0, 3.0, 4.0])
    labels = np.array([0, 0, 1, 1])
    assert abs(metrics.roc_auc(risk, labels) - roc_auc_score(labels, risk)) < 1e-12
    assert abs(metrics.roc_auc(risk, labels) - 1.0) < 1e-12


def test_auc_is_one_half_for_tied_scores():
    risk = np.zeros(20)
    labels = np.array([0, 1] * 10)
    assert abs(metrics.roc_auc(risk, labels) - 0.5) < 1e-12


def test_average_precision_matches_sklearn(fixture_arrays):
    risk, labels = fixture_arrays
    assert abs(metrics.average_precision(risk, labels) - average_precision_score(labels, risk)) < 1e-9


def test_ks_matches_the_curve_gap(fixture_arrays):
    risk, labels = fixture_arrays
    stats = metrics.ks_statistic(risk, labels)
    assert 0.0 <= stats["ks"] <= 1.0
    assert abs(stats["tpr"] - stats["fpr"]) == pytest.approx(stats["ks"], abs=1e-12)
    assert stats["health_cut"] == -stats["risk_cut"]


def test_curve_points_span_the_unit_square(fixture_arrays):
    risk, labels = fixture_arrays
    fpr, tpr = metrics.roc_curve_points(risk, labels)
    assert fpr[0] == 0.0 and tpr[0] == 0.0
    assert fpr[-1] == 1.0 and tpr[-1] == 1.0
    precision, recall = metrics.pr_curve_points(risk, labels)
    assert precision[0] == 1.0 and recall[0] == 0.0
    assert recall[-1] == 1.0


def test_labels_are_validated():
    with pytest.raises(ValueError):
        metrics.roc_auc([0.1, 0.2], [0, 2])
    with pytest.raises(ValueError):
        metrics.roc_auc([0.1, 0.2], [1, 1])
