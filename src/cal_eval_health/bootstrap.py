"""Enterprise grouped bootstrap for every reported metric.

Resampling happens at the enterprise level: whole enterprises are drawn with
replacement and all of their rows follow. The generator is seeded so that the
same input and the same seed always reproduce identical confidence intervals.
"""

from __future__ import annotations

import numpy as np

from .binning import BAND_LABELS, DECILES, assign_bands, assign_deciles
from .metrics import average_precision, ks_statistic, roc_auc


def group_positions(group_ids):
    """Return the sorted enterprise keys and the row positions of each."""
    array = np.asarray([str(value) for value in group_ids], dtype=object)
    keys = sorted(set(array))
    positions = [np.flatnonzero(array == key) for key in keys]
    return keys, positions


def resample_positions(positions, n_resamples, seed):
    """Yield row index arrays for each grouped bootstrap draw."""
    generator = np.random.default_rng(seed)
    n_groups = len(positions)
    for _ in range(n_resamples):
        picks = generator.integers(0, n_groups, size=n_groups)
        yield np.concatenate([positions[int(pick)] for pick in picks])


def run_bootstrap(risk_scores, labels, group_ids, n_resamples, seed, decile_edges, segment_masks=None):
    """Per resample metric values in a name keyed dictionary."""
    risk = np.asarray(risk_scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    segment_masks = dict(segment_masks or {})
    names = ["auc", "pr_auc", "ks"]
    names += ["decile_" + str(index + 1) + "_churn_rate" for index in range(DECILES)]
    names += ["decile_" + str(index + 1) + "_cumulative_capture" for index in range(DECILES)]
    names += ["band_" + str(index + 1) + "_churn_rate" for index in range(len(BAND_LABELS))]
    names += ["segment_auc_" + key for key in segment_masks]
    out = {name: np.full(n_resamples, np.nan, dtype=float) for name in names}

    keys, positions = group_positions(group_ids)
    if len(keys) < 2:
        raise ValueError("grouped bootstrap needs at least two enterprises")

    for draw, index in enumerate(resample_positions(positions, n_resamples, seed)):
        draw_risk = risk[index]
        draw_labels = y[index]
        positives = int(draw_labels.sum())
        if 0 < positives < draw_labels.size:
            out["auc"][draw] = roc_auc(draw_risk, draw_labels)
            out["pr_auc"][draw] = average_precision(draw_risk, draw_labels)
            out["ks"][draw] = ks_statistic(draw_risk, draw_labels)["ks"]

        health = -draw_risk
        bucket = assign_deciles(health, decile_edges)
        counts = np.bincount(bucket, minlength=DECILES).astype(float)
        churned = np.bincount(bucket, weights=draw_labels.astype(float), minlength=DECILES)
        total_churned = float(churned.sum())
        rates = np.where(counts > 0, churned / np.maximum(counts, 1.0), np.nan)
        capture = np.cumsum(churned) / total_churned if total_churned else np.full(DECILES, np.nan)
        for position in range(DECILES):
            out["decile_" + str(position + 1) + "_churn_rate"][draw] = rates[position]
            out["decile_" + str(position + 1) + "_cumulative_capture"][draw] = capture[position]

        band_bucket = assign_bands(health)
        band_counts = np.bincount(band_bucket, minlength=len(BAND_LABELS)).astype(float)
        band_churned = np.bincount(band_bucket, weights=draw_labels.astype(float), minlength=len(BAND_LABELS))
        band_rates = np.where(band_counts > 0, band_churned / np.maximum(band_counts, 1.0), np.nan)
        for position in range(len(BAND_LABELS)):
            out["band_" + str(position + 1) + "_churn_rate"][draw] = band_rates[position]

        for key, mask in segment_masks.items():
            subset = mask[index]
            subset_labels = draw_labels[subset]
            if subset.sum() >= 2 and 0 < int(subset_labels.sum()) < subset_labels.size:
                out["segment_auc_" + key][draw] = roc_auc(draw_risk[subset], subset_labels)

    return out
