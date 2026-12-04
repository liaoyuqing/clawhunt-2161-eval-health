"""Decile bins and fixed score bands for the churn-rate tables.

Decile 1 always holds the lowest health scores, that is the highest churn
risk, so the cumulative capture column accumulates churn from decile 1 down.
"""

from __future__ import annotations

import numpy as np

BAND_EDGES = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)
BAND_LABELS = ("0-20", "20-40", "40-60", "60-80", "80-100")
DECILES = 10


def decile_edges(health_scores):
    """Quantile cut points frozen on the evaluation sample."""
    scores = np.asarray(health_scores, dtype=float)
    edges = np.asarray(np.quantile(scores, np.linspace(0.0, 1.0, DECILES + 1), method="linear"), dtype=float)
    edges[0] = min(float(edges[0]), float(scores.min()))
    edges[-1] = max(float(edges[-1]), float(scores.max()))
    return edges


def assign_deciles(health_scores, edges):
    scores = np.asarray(health_scores, dtype=float)
    index = np.searchsorted(np.asarray(edges, dtype=float), scores, side="right") - 1
    return np.clip(index, 0, DECILES - 1).astype(int)


def assign_bands(health_scores):
    scores = np.asarray(health_scores, dtype=float)
    index = np.searchsorted(np.asarray(BAND_EDGES, dtype=float), scores, side="right") - 1
    return np.clip(index, 0, len(BAND_LABELS) - 1).astype(int)


def decile_table(health_scores, labels, edges):
    scores = np.asarray(health_scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    bucket = assign_deciles(scores, edges)
    counts = np.bincount(bucket, minlength=DECILES)
    churned = np.bincount(bucket, weights=y.astype(float), minlength=DECILES)
    total_churned = float(churned.sum())
    rows = []
    running = 0.0
    for position in range(DECILES):
        running += float(churned[position])
        n = int(counts[position])
        rows.append({
            "decile": position + 1,
            "label": "D" + str(position + 1),
            "score_low": float(edges[position]),
            "score_high": float(edges[position + 1]),
            "n": n,
            "churned": int(churned[position]),
            "churn_rate": float(churned[position] / n) if n else None,
            "cumulative_capture": float(running / total_churned) if total_churned else None,
        })
    return rows


def band_table(health_scores, labels):
    scores = np.asarray(health_scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    bucket = assign_bands(scores)
    counts = np.bincount(bucket, minlength=len(BAND_LABELS))
    churned = np.bincount(bucket, weights=y.astype(float), minlength=len(BAND_LABELS))
    rows = []
    for position, label in enumerate(BAND_LABELS):
        n = int(counts[position])
        rows.append({
            "band": label,
            "low": BAND_EDGES[position],
            "high": BAND_EDGES[position + 1],
            "n": n,
            "churned": int(churned[position]),
            "churn_rate": float(churned[position] / n) if n else None,
        })
    return rows
