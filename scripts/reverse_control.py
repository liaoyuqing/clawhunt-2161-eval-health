"""Reverse control: break the implementation on purpose and watch the tests fail.

Each mutation is applied to the working tree, the targeted test file is run,
the tree is restored from the in-memory copy, and the restoration is verified
by comparing digests. The final line proves the suite is green again.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_raw(path):
    """Read text without newline translation so a restore is byte exact."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return handle.read()

MUTATIONS = [
    {
        "id": "M1",
        "name": "auc_sign_flipped",
        "path": "src/cal_eval_health/metrics.py",
        "old": "    ranks = average_ranks(risk)",
        "new": "    ranks = average_ranks(-risk)",
        "tests": ["tests/test_auc_parity.py"],
        "why": "risk direction reversed, AUC becomes 1 - AUC",
    },
    {
        "id": "M2",
        "name": "min_segment_sample_lowered",
        "path": "src/cal_eval_health/segments.py",
        "old": "DEFAULT_MIN_SEGMENT_SAMPLE = 50",
        "new": "DEFAULT_MIN_SEGMENT_SAMPLE = 10",
        "tests": ["tests/test_segments.py"],
        "why": "small segments would start reporting an AUC",
    },
    {
        "id": "M3",
        "name": "fixed_seed_removed",
        "path": "src/cal_eval_health/bootstrap.py",
        "old": "    generator = np.random.default_rng(seed)",
        "new": "    generator = np.random.default_rng()",
        "tests": ["tests/test_bootstrap.py::test_same_seed_reproduces_every_number"],
        "why": "every run draws different intervals",
    },
    {
        "id": "M4",
        "name": "decile_order_reversed",
        "path": "src/cal_eval_health/binning.py",
        "old": "    return np.clip(index, 0, DECILES - 1).astype(int)",
        "new": "    return np.clip(DECILES - 1 - index, 0, DECILES - 1).astype(int)",
        "tests": ["tests/test_binning.py"],
        "why": "D1 would hold the highest scores instead of the lowest",
    },
]


def purge_pycache():
    """删除 ROOT 下的 __pycache__，避免同长度字符串还原后被陈旧 .pyc 骗过。"""
    removed = 0
    for cache_dir in ROOT.rglob("__pycache__"):
        if ".git" in cache_dir.parts:
            continue
        for item in cache_dir.iterdir():
            item.unlink()
        cache_dir.rmdir()
        removed += 1
    return removed


def run_tests(targets):
    purge_pycache()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"] + list(targets)
    completed = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    output = (completed.stdout or "") + (completed.stderr or "")
    lines = [line for line in output.splitlines() if line.strip()]
    summary = lines[-1] if lines else "no output"
    failures = [line for line in lines if line.startswith("FAILED")]
    return completed.returncode, summary, failures


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(ROOT / "docs" / "checks" / "reverse-control.log"))
    arguments = parser.parse_args(argv[1:])
    log_lines = ["# reverse control: deliberately break the code, expect red tests, restore"]

    code, summary, _ = run_tests(["tests"])
    log_lines.append("BASELINE|full_suite|exit=" + str(code) + "|" + summary)
    if code != 0:
        Path(arguments.log).write_text(chr(10).join(log_lines) + chr(10), encoding="utf-8", newline="")
        print("baseline suite is not green, aborting")
        return 1

    for mutation in MUTATIONS:
        target = ROOT / mutation["path"]
        backup = target.with_suffix(target.suffix + ".orig")
        if backup.exists():
            target.write_text(read_raw(backup), encoding="utf-8", newline="")
            backup.unlink()
            log_lines.append(mutation["id"] + "|" + mutation["name"] + "|recovered|stale backup restored before running")
        original = read_raw(target)
        original_digest = hashlib.sha256(original.encode("utf-8")).hexdigest()[:32]
        if original.count(mutation["old"]) != 1:
            log_lines.append(mutation["id"] + "|" + mutation["name"] + "|SKIPPED|anchor not unique")
            continue
        backup.write_text(original, encoding="utf-8", newline="")
        try:
            target.write_text(original.replace(mutation["old"], mutation["new"]), encoding="utf-8", newline="")
            code, summary, failures = run_tests(mutation["tests"])
        finally:
            target.write_text(original, encoding="utf-8", newline="")
            backup.unlink()
            purged = purge_pycache()
        restored = hashlib.sha256(read_raw(target).encode("utf-8")).hexdigest()[:32]
        log_lines.append(
            mutation["id"] + "|" + mutation["name"] + "|" + " ".join(mutation["tests"]) + "|exit=" + str(code)
            + "|" + summary + "|restored=" + ("ok" if restored == original_digest else "MISMATCH")
            + "|pycache_purged=" + str(purged)
            + "|why=" + mutation["why"]
        )
        for failure in failures[:6]:
            log_lines.append("  " + failure)
        print(mutation["id"] + " " + mutation["name"] + " exit=" + str(code) + " " + summary)

    code, summary, _ = run_tests(["tests"])
    log_lines.append("RESTORED|full_suite|exit=" + str(code) + "|" + summary)
    print("restored full suite exit=" + str(code) + " " + summary)

    Path(arguments.log).parent.mkdir(parents=True, exist_ok=True)
    Path(arguments.log).write_text(chr(10).join(log_lines) + chr(10), encoding="utf-8", newline="")
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
