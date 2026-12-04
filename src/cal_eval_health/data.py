"""Input loading and validation for the offline evaluation."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

REQUIRED_COLUMNS = ("enterprise_id", "site", "tier", "stage", "health_score", "churn_90d")
SEGMENT_COLUMNS = ("site", "tier", "stage")


class DataError(ValueError):
    """Raised when the scoring snapshot is missing or malformed."""


@dataclass(frozen=True)
class Record:
    enterprise_id: str
    site: str
    tier: str
    stage: str
    health_score: float
    churn_90d: int


def load_records(path):
    """Read a csv or json scoring snapshot and return validated records."""
    target = Path(path)
    if not target.exists():
        raise DataError("input not found: " + str(target))
    suffix = target.suffix.lower()
    if suffix == ".csv":
        rows = _read_csv(target)
    elif suffix == ".json":
        rows = _read_json(target)
    else:
        raise DataError("unsupported input type: " + suffix + " (use .csv or .json)")
    return validate(rows)


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise DataError("input csv has no header row")
        missing = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise DataError("input csv is missing columns: " + ", ".join(missing))
        return [dict(row) for row in reader]


def _read_json(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("records")
    if not isinstance(payload, list):
        raise DataError("json input must be a list of records or an object with a records list")
    return payload


def validate(rows):
    records = []
    problems = []
    for position, row in enumerate(rows):
        where = "row " + str(position + 1)
        try:
            enterprise_id = str(row["enterprise_id"]).strip()
            site = str(row["site"]).strip()
            tier = str(row["tier"]).strip()
            stage = str(row["stage"]).strip()
            score = float(row["health_score"])
            label = int(str(row["churn_90d"]).strip())
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(where + ": " + str(exc))
            continue
        if not enterprise_id:
            problems.append(where + ": empty enterprise_id")
        if not site or not tier or not stage:
            problems.append(where + ": empty segment value")
        if not 0.0 <= score <= 100.0:
            problems.append(where + ": health_score outside 0..100")
        if label not in (0, 1):
            problems.append(where + ": churn_90d must be 0 or 1")
        records.append(Record(enterprise_id, site, tier, stage, score, label))
    if problems:
        raise DataError("invalid input: " + "; ".join(problems[:5]))
    if not records:
        raise DataError("input contains no records")
    return records


def columns(records):
    """Column oriented view used by the metric code."""
    return {
        "enterprise_id": [record.enterprise_id for record in records],
        "site": [record.site for record in records],
        "tier": [record.tier for record in records],
        "stage": [record.stage for record in records],
        "health_score": [record.health_score for record in records],
        "churn_90d": [record.churn_90d for record in records],
    }
