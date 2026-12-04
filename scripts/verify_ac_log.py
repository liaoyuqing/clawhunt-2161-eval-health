"""Check the shape of docs/checks/ac-states.log.

Every row must carry five pipe separated fields and the expected value must
equal the measured value.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv):
    target = Path(argv[1]) if len(argv) > 1 else ROOT / "docs" / "checks" / "ac-states.log"
    rows = 0
    problems = []
    for number, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("|")
        if len(fields) != 5:
            problems.append("line " + str(number) + ": expected 5 fields, got " + str(len(fields)))
            continue
        rows += 1
        if fields[2] != fields[3]:
            problems.append("line " + str(number) + ": expected " + fields[2] + " measured " + fields[3])
    print("rows=" + str(rows))
    for problem in problems:
        print("PROBLEM " + problem)
    passed = rows > 0 and not problems
    print("RESULT " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
