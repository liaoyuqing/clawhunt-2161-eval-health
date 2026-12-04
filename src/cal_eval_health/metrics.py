"""Discrimination metrics for the health score review.

Risk orientation: the churn risk score is the negated health score, so a
higher risk score means a higher chance of churn inside the 90 day window.
Only numpy is used; the definitions follow scikit-learn so parity can be
asserted in the unit tests.
"""

from __future__ import annotations

import numpy as np


def _validate(risk_scores, labels):
    risk = np.asarray(risk_scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    if risk.ndim != 1 or y.ndim != 1:
        raise ValueError("risk scores and labels must be one dimensional")
    if risk.size != y.size:
        raise ValueError("risk scores and labels must have the same length")
    if risk.size == 0:
        raise ValueError("at least one sample is required")
    if not np.all(np.isfinite(risk)):
        raise ValueError("risk scores must be finite numbers")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must be 0 or 1")
    return risk, y


def average_ranks(values):
    """Ranks with tied scores sharing their average rank (1 based)."""
    arr = np.asarray(values, dtype=float)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    ordered = arr[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    avg = (starts + 1 + ends) / 2.0
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def roc_auc(risk_scores, labels):
    """Mann-Whitney ROC AUC; equals roc_auc_score including tied scores."""
    risk, y = _validate(risk_scores, labels)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC AUC needs both classes present")
    ranks = average_ranks(risk)
    u = float(ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0
    return u / float(n_pos * n_neg)


def _threshold_stats(risk, y):
    """Cumulative true and false positives at every distinct risk cut."""
    order = np.argsort(-risk, kind="mergesort")
    ordered_risk = risk[order]
    ordered_y = y[order]
    edge = np.r_[np.flatnonzero(ordered_risk[1:] != ordered_risk[:-1]), ordered_risk.size - 1]
    tp = np.cumsum(ordered_y)[edge].astype(float)
    fp = np.cumsum(1 - ordered_y)[edge].astype(float)
    return ordered_risk[edge], tp, fp


def average_precision(risk_scores, labels):
    """Average precision following the scikit-learn step definition."""
    risk, y = _validate(risk_scores, labels)
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("average precision needs at least one positive label")
    _, tp, fp = _threshold_stats(risk, y)
    precision_all = tp / (tp + fp)
    recall_all = tp / float(n_pos)
    precision = np.r_[precision_all[::-1], 1.0]
    recall = np.r_[recall_all[::-1], 0.0]
    return float(-np.sum(np.diff(recall) * precision[:-1]))


def ks_statistic(risk_scores, labels):
    """Largest gap between the churn and the retained risk score CDFs."""
    risk, y = _validate(risk_scores, labels)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("KS needs both classes present")
    thresholds, tp, fp = _threshold_stats(risk, y)
    tpr = tp / float(n_pos)
    fpr = fp / float(n_neg)
    gap = tpr - fpr
    index = int(np.argmax(np.abs(gap)))
    cut = float(thresholds[index])
    return {
        "ks": float(abs(gap[index])),
        "tpr": float(tpr[index]),
        "fpr": float(fpr[index]),
        "risk_cut": cut,
        "health_cut": -cut,
    }


def roc_curve_points(risk_scores, labels):
    """Points of the ROC curve, anchored at both corners."""
    risk, y = _validate(risk_scores, labels)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC curve needs both classes present")
    _, tp, fp = _threshold_stats(risk, y)
    tpr = np.r_[0.0, tp / float(n_pos), 1.0]
    fpr = np.r_[0.0, fp / float(n_neg), 1.0]
    return fpr, tpr


def pr_curve_points(risk_scores, labels):
    """Precision and recall from the top risk cut down to the bottom one."""
    risk, y = _validate(risk_scores, labels)
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("precision recall curve needs at least one positive label")
    _, tp, fp = _threshold_stats(risk, y)
    precision = tp / (tp + fp)
    recall = tp / float(n_pos)
    return np.r_[1.0, precision], np.r_[0.0, recall]
