"""Command line entry point for the offline health score evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import plots, report
from .data import DataError, load_records
from .segments import DEFAULT_MIN_SEGMENT_SAMPLE


def build_parser():
    parser = argparse.ArgumentParser(
        prog="cal-eval-health",
        description="Evaluate health score discrimination against the 90 day churn label on a fictional or de-identified snapshot.",
    )
    parser.add_argument("--input", required=True, help="scoring snapshot in csv or json")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--seed", type=int, default=report.DEFAULT_SEED, help="bootstrap seed")
    parser.add_argument("--bootstrap", type=int, default=report.DEFAULT_RESAMPLES, dest="n_resamples", help="grouped bootstrap draws")
    parser.add_argument("--alpha", type=float, default=report.DEFAULT_ALPHA, help="one minus the confidence level")
    parser.add_argument("--min-segment-sample", type=int, default=DEFAULT_MIN_SEGMENT_SAMPLE, dest="min_segment_sample", help="segments below this size report the row count only")
    parser.add_argument("--no-figures", action="store_true", help="skip the png figures")
    return parser


def main(argv=None):
    arguments = build_parser().parse_args(argv)
    try:
        records = load_records(arguments.input)
        result = report.evaluate(
            records,
            seed=arguments.seed,
            n_resamples=arguments.n_resamples,
            alpha=arguments.alpha,
            min_segment_sample=arguments.min_segment_sample,
        )
    except (DataError, report.EvaluationError) as exc:
        print("evaluation aborted: " + str(exc))
        return 2

    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(report.dumps_report(result), encoding="utf-8", newline="\n")
    (out / "calibration-run-record.json").write_text(report.dumps_run_record(result), encoding="utf-8", newline="\n")
    if not arguments.no_figures:
        plots.write_all(records, result, out / "figures")

    metrics_block = result["metrics"]
    print("rows=" + str(result["input"]["rows"]) + " enterprises=" + str(result["input"]["enterprises"]))
    for name in ("auc", "pr_auc", "ks"):
        entry = metrics_block[name]
        print(name + "=" + format(entry["value"], ".6f") + " ci95=" + json.dumps(entry["ci95"]))
    print("min_segment_sample=" + str(result["config"]["min_segment_sample"]))
    print("report=" + str(out / "report.json"))
    print("record=" + str(out / "calibration-run-record.json"))
    if not arguments.no_figures:
        print("figures=" + str(out / "figures"))
    return 0
