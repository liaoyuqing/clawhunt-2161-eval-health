"""PNG figures for the evaluation report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from . import binning, metrics
from .data import columns

COLOR_MAIN = "#1f5f8b"
COLOR_ACCENT = "#b04a3f"
COLOR_GRID = "#d9d9d9"


def _finish(figure, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(target, dpi=120)
    plt.close(figure)


def _error_bars(rates, intervals):
    low = np.array([interval[0] if interval[0] is not None else np.nan for interval in intervals], dtype=float)
    high = np.array([interval[1] if interval[1] is not None else np.nan for interval in intervals], dtype=float)
    values = np.asarray(rates, dtype=float)
    lower = np.clip(values - low, 0.0, None)
    upper = np.clip(high - values, 0.0, None)
    lower = np.nan_to_num(lower, nan=0.0)
    upper = np.nan_to_num(upper, nan=0.0)
    return np.vstack([lower, upper])


def roc_figure(records, result, target):
    cols = columns(records)
    risk = -np.asarray(cols["health_score"], dtype=float)
    labels = np.asarray(cols["churn_90d"], dtype=int)
    fpr, tpr = metrics.roc_curve_points(risk, labels)
    figure, axis = plt.subplots(figsize=(5.4, 4.6))
    axis.plot(fpr, tpr, color=COLOR_MAIN, linewidth=2.0, label="AUC = " + format(result["metrics"]["auc"]["value"], ".4f"))
    axis.plot([0.0, 1.0], [0.0, 1.0], color="#9a9a9a", linewidth=1.0, linestyle="--", label="random")
    axis.set_xlabel("false positive rate")
    axis.set_ylabel("true positive rate")
    axis.set_title("ROC curve, churn risk = negated health score")
    axis.grid(True, color=COLOR_GRID, linewidth=0.6)
    axis.legend(loc="lower right", frameon=False)
    _finish(figure, target)


def pr_figure(records, result, target):
    cols = columns(records)
    risk = -np.asarray(cols["health_score"], dtype=float)
    labels = np.asarray(cols["churn_90d"], dtype=int)
    precision, recall = metrics.pr_curve_points(risk, labels)
    figure, axis = plt.subplots(figsize=(5.4, 4.6))
    axis.step(recall, precision, where="post", color=COLOR_MAIN, linewidth=2.0, label="AP = " + format(result["metrics"]["pr_auc"]["value"], ".4f"))
    axis.axhline(float(result["input"]["churn_rate"]), color=COLOR_ACCENT, linewidth=1.0, linestyle="--", label="base churn rate")
    axis.set_xlabel("recall")
    axis.set_ylabel("precision")
    axis.set_title("Precision recall curve")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.02)
    axis.grid(True, color=COLOR_GRID, linewidth=0.6)
    axis.legend(loc="lower left", frameon=False)
    _finish(figure, target)


def decile_figure(result, target):
    rows = result["decile_table"]
    positions = np.arange(len(rows))
    rates = np.array([row["churn_rate"] if row["churn_rate"] is not None else np.nan for row in rows], dtype=float)
    captures = np.array([row["cumulative_capture"] if row["cumulative_capture"] is not None else np.nan for row in rows], dtype=float)
    figure, axis = plt.subplots(figsize=(7.4, 4.6))
    axis.bar(positions, rates, width=0.62, color=COLOR_MAIN, label="churn rate")
    axis.errorbar(positions, rates, yerr=_error_bars(rates, [row["churn_rate_ci95"] for row in rows]), fmt="none", ecolor="#333333", elinewidth=1.0, capsize=3)
    axis.set_xticks(positions)
    axis.set_xticklabels([row["label"] for row in rows])
    axis.set_xlabel("decile, D1 = lowest health score")
    axis.set_ylabel("90 day churn rate")
    axis.grid(True, axis="y", color=COLOR_GRID, linewidth=0.6)
    second = axis.twinx()
    second.plot(positions, captures, color=COLOR_ACCENT, marker="o", linewidth=1.6, label="cumulative capture")
    second.set_ylabel("cumulative churn captured")
    second.set_ylim(0.0, 1.05)
    handles = [axis.containers[0], second.lines[0]]
    axis.legend(handles, ["churn rate", "cumulative capture"], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    axis.set_title("Churn rate by health score decile, 95 percent bootstrap interval")
    _finish(figure, target)


def band_figure(result, target):
    rows = result["band_curve"]
    positions = np.arange(len(rows))
    rates = np.array([row["churn_rate"] if row["churn_rate"] is not None else np.nan for row in rows], dtype=float)
    counts = [row["n"] for row in rows]
    figure, axis = plt.subplots(figsize=(6.6, 4.6))
    axis.plot(positions, rates, color=COLOR_MAIN, marker="o", linewidth=2.0, label="observed churn rate")
    axis.errorbar(positions, rates, yerr=_error_bars(rates, [row["churn_rate_ci95"] for row in rows]), fmt="none", ecolor="#333333", elinewidth=1.0, capsize=3)
    axis.set_xticks(positions)
    axis.set_xticklabels([row["band"] + chr(10) + "n=" + str(n) for row, n in zip(rows, counts)], fontsize=8)
    axis.set_xlabel("health score band")
    axis.set_ylabel("90 day churn rate")
    axis.grid(True, color=COLOR_GRID, linewidth=0.6)
    axis.set_title("Observed churn rate by health score band")
    axis.legend(loc="upper right", frameon=False)
    _finish(figure, target)


def write_all(records, result, out_dir):
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "roc": directory / "roc_curve.png",
        "pr": directory / "pr_curve.png",
        "decile": directory / "decile_churn.png",
        "band": directory / "band_churn.png",
    }
    roc_figure(records, result, paths["roc"])
    pr_figure(records, result, paths["pr"])
    decile_figure(result, paths["decile"])
    band_figure(result, paths["band"])
    return paths
