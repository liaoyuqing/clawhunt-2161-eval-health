"""Segment level AUC with small sample suppression.

A segment with fewer rows than the minimum sample size reports the row count
and nothing else, so that a group with too little evidence is never presented
as if its AUC could be read.
"""

from __future__ import annotations

import numpy as np

from .metrics import roc_auc

DEFAULT_MIN_SEGMENT_SAMPLE = 50
DIMENSIONS = ("site", "tier", "stage")
DIMENSION_LABELS = {
    "site": "会所",
    "tier": "会员等级",
    "stage": "企业阶段",
}


def build_masks(values):
    array = np.asarray([str(value) for value in values], dtype=object)
    return {name: (array == name) for name in sorted(set(array))}


def segment_report(risk_scores, labels, values, min_sample=None):
    """Per segment metrics; below the threshold only the row count is kept."""
    if min_sample is None:
        min_sample = DEFAULT_MIN_SEGMENT_SAMPLE
    risk = np.asarray(risk_scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    report = {}
    for name, mask in build_masks(values).items():
        n = int(mask.sum())
        if n < min_sample:
            report[name] = {"n": n}
            continue
        subset = y[mask]
        entry = {
            "n": n,
            "churned": int(subset.sum()),
            "churn_rate": float(subset.mean()),
        }
        if int(subset.min()) != int(subset.max()):
            entry["auc"] = float(roc_auc(risk[mask], subset))
        else:
            entry["auc"] = None
        report[name] = entry
    return report
