"""Assembly of the machine readable report and the calibration run record."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from . import binning, metrics, segments
from .bootstrap import run_bootstrap
from .data import columns

SCHEMA = "cal-eval-health/report-v1"
DEFAULT_SEED = 20240101
DEFAULT_RESAMPLES = 1000
DEFAULT_ALPHA = 0.05
PENDING_REVIEW = "pending_review"


class EvaluationError(ValueError):
    """Raised when the sample cannot support the requested evaluation."""


def _num(value, digits=12):
    if value is None:
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return round(number, digits)


def fingerprint(records):
    """Stable short hash of the scoring snapshot, used to tie evidence together."""
    text = "|".join(
        ",".join([
            record.enterprise_id,
            record.site,
            record.tier,
            record.stage,
            format(record.health_score, ".6f"),
            str(record.churn_90d),
        ])
        for record in records
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def ci_summary(values, alpha):
    """Percentile interval over the valid bootstrap draws."""
    array = np.asarray(values, dtype=float)
    valid = array[np.isfinite(array)]
    if valid.size == 0:
        return {"ci95": [None, None], "valid_resamples": 0}
    low, high = np.percentile(valid, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)], method="linear")
    return {"ci95": [_num(low), _num(high)], "valid_resamples": int(valid.size)}


def recommend(auc):
    """Advisory wording; the record stays pending review either way."""
    if auc >= 0.80:
        grade = "strong"
        summary = "健康分对 90 天流失的区分度较强，可作为本轮校准的输入。"
        next_step = "按当前分箱继续观测，下一轮用同一批虚构样本复评。"
    elif auc >= 0.70:
        grade = "acceptable"
        summary = "区分度可接受，但低分区仍有提升空间。"
        next_step = "先复核低分分箱的样本构成，再决定是否调整权重。"
    elif auc >= 0.60:
        grade = "weak"
        summary = "区分度偏弱，健康分尚不足以单独驱动流失预警。"
        next_step = "与业务方复核指标口径，暂不据此改动线上配置。"
    else:
        grade = "insufficient"
        summary = "区分度不足，当前分数排序接近随机。"
        next_step = "回退到指标口径与数据质量排查，本轮不产出校准建议。"
    return {"discrimination_grade": grade, "summary": summary, "suggested_next_step": next_step}


def evaluate(records, *, seed=DEFAULT_SEED, n_resamples=DEFAULT_RESAMPLES, alpha=DEFAULT_ALPHA, min_segment_sample=segments.DEFAULT_MIN_SEGMENT_SAMPLE):
    """Compute the full evaluation payload from validated records."""
    cols = columns(records)
    health = np.asarray(cols["health_score"], dtype=float)
    labels = np.asarray(cols["churn_90d"], dtype=int)
    risk = -health
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise EvaluationError("the sample needs both churned and retained rows")
    if n_resamples < 1:
        raise EvaluationError("bootstrap resamples must be positive")
    if not 0.0 < alpha < 1.0:
        raise EvaluationError("alpha must be between 0 and 1")

    auc = metrics.roc_auc(risk, labels)
    pr_auc = metrics.average_precision(risk, labels)
    ks = metrics.ks_statistic(risk, labels)
    edges = binning.decile_edges(health)
    deciles = binning.decile_table(health, labels, edges)
    bands = binning.band_table(health, labels)

    segment_masks = {}
    segment_report = {}
    for dimension in segments.DIMENSIONS:
        values = cols[dimension]
        per_dimension = segments.segment_report(risk, labels, values, min_segment_sample)
        segment_report[dimension] = per_dimension
        masks = segments.build_masks(values)
        for name, entry in per_dimension.items():
            if entry["n"] >= min_segment_sample:
                segment_masks[dimension + "::" + name] = masks[name]

    boot = run_bootstrap(risk, labels, cols["enterprise_id"], n_resamples, seed, edges, segment_masks)

    for row in deciles:
        number = str(row["decile"])
        rate = ci_summary(boot["decile_" + number + "_churn_rate"], alpha)
        capture = ci_summary(boot["decile_" + number + "_cumulative_capture"], alpha)
        row["churn_rate_ci95"] = rate["ci95"]
        row["churn_rate_valid_resamples"] = rate["valid_resamples"]
        row["cumulative_capture_ci95"] = capture["ci95"]
        row["cumulative_capture_valid_resamples"] = capture["valid_resamples"]

    for position, row in enumerate(bands):
        band = ci_summary(boot["band_" + str(position + 1) + "_churn_rate"], alpha)
        row["churn_rate_ci95"] = band["ci95"]
        row["churn_rate_valid_resamples"] = band["valid_resamples"]

    for key in segment_masks:
        dimension, name = key.split("::", 1)
        summary = ci_summary(boot["segment_auc_" + key], alpha)
        segment_report[dimension][name]["auc_ci95"] = summary["ci95"]
        segment_report[dimension][name]["auc_valid_resamples"] = summary["valid_resamples"]

    metric_block = {
        "auc": dict({"value": _num(auc)}, **ci_summary(boot["auc"], alpha)),
        "pr_auc": dict({"value": _num(pr_auc)}, **ci_summary(boot["pr_auc"], alpha)),
        "ks": dict({
            "value": _num(ks["ks"]),
            "tpr": _num(ks["tpr"]),
            "fpr": _num(ks["fpr"]),
            "risk_cut": _num(ks["risk_cut"]),
            "health_cut": _num(ks["health_cut"]),
        }, **ci_summary(boot["ks"], alpha)),
    }

    return {
        "schema": SCHEMA,
        "input": {
            "rows": int(labels.size),
            "enterprises": int(len(set(cols["enterprise_id"]))),
            "churned": n_pos,
            "retained": n_neg,
            "churn_rate": _num(labels.mean()),
            "health_score": {
                "min": _num(health.min()),
                "max": _num(health.max()),
                "mean": _num(health.mean()),
            },
            "fingerprint": fingerprint(records),
        },
        "config": {
            "seed": int(seed),
            "bootstrap_resamples": int(n_resamples),
            "ci_level": _num(1.0 - alpha, 6),
            "bootstrap_unit": "enterprise_id",
            "min_segment_sample": int(min_segment_sample),
            "deciles": binning.DECILES,
            "bands": [{"label": label, "low": binning.BAND_EDGES[i], "high": binning.BAND_EDGES[i + 1]} for i, label in enumerate(binning.BAND_LABELS)],
            "risk_score": "-health_score",
            "positive_label": "churn_90d=1",
            "segment_dimensions": [{"key": key, "label": segments.DIMENSION_LABELS[key]} for key in segments.DIMENSIONS],
        },
        "metrics": metric_block,
        "decile_table": deciles,
        "band_curve": bands,
        "segments": segment_report,
        "recommendation": recommend(auc),
    }


def dumps_report(result):
    return json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + chr(10)


def build_run_record(result):
    """Offline record handed to the calibration run log, always pending review."""
    return {
        "record_type": "calibration_run_record",
        "module": "cal.eval-health",
        "schema": SCHEMA,
        "status": PENDING_REVIEW,
        "applied": False,
        "requires_human_review": True,
        "side_effects": {
            "online_config_modified": False,
            "outbound_delivery": False,
            "money_calculation": False,
        },
        "input": {"fingerprint": result["input"]["fingerprint"], "rows": result["input"]["rows"]},
        "metrics": {name: result["metrics"][name]["value"] for name in ("auc", "pr_auc", "ks")},
        "recommendation": result["recommendation"],
        "evidence": {"report": "report.json", "figures": "figures/"},
    }


def dumps_run_record(result):
    return json.dumps(build_run_record(result), ensure_ascii=False, sort_keys=True, indent=2) + chr(10)
