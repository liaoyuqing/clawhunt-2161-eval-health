"""Numeric evidence for the three acceptance criteria.

Usage: python scripts/check_ac.py ac1 | ac2 | ac3 | all
Each check prints the measured values and exits non zero when the criterion
is not met, so the same command can be pasted into an evidence log.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cal_eval_health import cli, metrics, report  # noqa: E402
from cal_eval_health.data import Record, load_records  # noqa: E402

FIXTURE = ROOT / "fixtures" / "health_eval_sample.csv"


def arrays(records):
    return (
        -np.asarray([record.health_score for record in records], dtype=float),
        np.asarray([record.churn_90d for record in records], dtype=int),
    )


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def check_ac1():
    records = load_records(FIXTURE)
    risk, labels = arrays(records)
    cases = [("fixture", metrics.roc_auc(risk, labels), roc_auc_score(labels, risk))]
    generator = np.random.default_rng(20240101)
    for trial in range(5):
        size = 500
        scores = np.round(generator.normal(size=size), 1)
        chance = 1.0 / (1.0 + np.exp(-1.2 * scores))
        target = (generator.random(size) < chance).astype(int)
        target[0] = 1
        target[1] = 0
        cases.append(("random-" + str(trial + 1), metrics.roc_auc(scores, target), roc_auc_score(target, scores)))
    print("case|ours|sklearn|abs_diff")
    worst = 0.0
    for name, ours, reference in cases:
        difference = abs(ours - reference)
        worst = max(worst, difference)
        print(name + "|" + format(ours, ".17g") + "|" + format(reference, ".17g") + "|" + format(difference, ".3e"))
    print("max_abs_diff=" + format(worst, ".17g"))
    passed = worst < 1e-9
    print("RESULT " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


def check_ac2():
    generator = np.random.default_rng(99)

    def draw(site, rows, groups):
        out = []
        for index in range(rows):
            health = float(generator.uniform(0.0, 100.0))
            chance = 1.0 / (1.0 + np.exp(-(0.07 * (55.0 - health))))
            out.append(Record("ent-" + site + "-" + str(index % groups), site, "Tier-Basic", "Stage-Launch", health, int(generator.random() < chance)))
        return out

    records = draw("Venue-Small", 37, 2) + draw("Venue-Large", 140, 7)
    result = report.evaluate(records, seed=13, n_resamples=25)
    small = result["segments"]["site"]["Venue-Small"]
    large = result["segments"]["site"]["Venue-Large"]
    print("small_segment_keys=" + ",".join(sorted(small)))
    print("small_segment_json=" + json.dumps(small, sort_keys=True))
    print("large_segment_keys=" + ",".join(sorted(large)))
    print("large_segment_auc=" + format(large["auc"], ".6f"))
    passed = set(small) == {"n"} and small["n"] == 37 and "auc" in large
    print("RESULT " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


def check_ac3():
    with tempfile.TemporaryDirectory() as workspace:
        first = Path(workspace) / "run-a"
        second = Path(workspace) / "run-b"
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code_a = cli.main(["--input", str(FIXTURE), "--out", str(first), "--bootstrap", "1000", "--no-figures"])
            code_b = cli.main(["--input", str(FIXTURE), "--out", str(second), "--bootstrap", "1000", "--no-figures"])
        left = (first / "report.json").read_bytes()
        right = (second / "report.json").read_bytes()
        report_a = json.loads(left.decode("utf-8"))
        report_b = json.loads(right.decode("utf-8"))
        intervals_a = [report_a["metrics"][name]["ci95"] for name in ("auc", "pr_auc", "ks")]
        intervals_b = [report_b["metrics"][name]["ci95"] for name in ("auc", "pr_auc", "ks")]
        print("run_a_exit=" + str(code_a) + " run_b_exit=" + str(code_b))
        print("run_a_bytes=" + str(len(left)) + " run_b_bytes=" + str(len(right)))
        print("run_a_digest32=" + digest(left.decode("utf-8")))
        print("run_b_digest32=" + digest(right.decode("utf-8")))
        offset = next((index for index in range(min(len(left), len(right))) if left[index] != right[index]), None)
        print("bytes_identical=" + str(left == right))
        print("first_differing_offset=" + ("none" if offset is None else str(offset)))
        print("ci_auc_a=" + json.dumps(intervals_a[0]) + " ci_auc_b=" + json.dumps(intervals_b[0]))
        print("ci_identical=" + str(intervals_a == intervals_b))
        passed = code_a == 0 and code_b == 0 and left == right and intervals_a == intervals_b
        print("RESULT " + ("PASS" if passed else "FAIL"))
        return 0 if passed else 1


CHECKS = {"ac1": check_ac1, "ac2": check_ac2, "ac3": check_ac3}


def main(argv):
    requested = argv[1:] or ["all"]
    if requested == ["all"]:
        requested = ["ac1", "ac2", "ac3"]
    status = 0
    for name in requested:
        check = CHECKS.get(name)
        if check is None:
            print("unknown check: " + name)
            return 2
        print("=== " + name + " ===")
        status = max(status, check())
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
