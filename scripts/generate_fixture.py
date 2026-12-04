"""Generate the fictional scoring snapshot used by the examples and tests.

Every identifier, venue, tier and stage below is invented. The file holds no
real enterprise, no person and no contact detail, and the labels are drawn
from a logistic model of the invented health score.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parents[1] / "fixtures" / "health_eval_sample.csv"
CONFIG_SEED = 20240101
SAMPLE_SEED = 20240102
SITES = ("Venue-Alpha", "Venue-Beta", "Venue-Gamma", "Venue-Delta", "Venue-Epsilon")
TIERS = ("Tier-Basic", "Tier-Standard", "Tier-Premium")
STAGES = ("Stage-Launch", "Stage-Growth", "Stage-Scale")


def build_enterprises():
    generator = np.random.default_rng(CONFIG_SEED)
    planned = []
    index = 0
    for site in SITES:
        count = 2 if site == "Venue-Epsilon" else 10
        for _ in range(count):
            index += 1
            planned.append({
                "enterprise_id": "ent-" + str(index).zfill(3),
                "site": site,
                "tier": TIERS[index % len(TIERS)],
                "stage": STAGES[(index // len(TIERS)) % len(STAGES)],
                "members": int(generator.integers(16, 20)) if site == "Venue-Epsilon" else int(generator.integers(22, 46)),
                "center": float(generator.normal(56.0, 13.0)),
                "effect": float(generator.normal(0.0, 0.5)),
            })
    return planned


def build_rows(planned):
    generator = np.random.default_rng(SAMPLE_SEED)
    rows = []
    for enterprise in planned:
        for _ in range(enterprise["members"]):
            health = float(np.clip(enterprise["center"] + float(generator.normal(0.0, 12.0)), 0.0, 100.0))
            logit = -0.72 + 0.078 * (52.0 - health) + enterprise["effect"]
            chance = 1.0 / (1.0 + np.exp(-logit))
            label = int(generator.random() < chance)
            rows.append((
                enterprise["enterprise_id"],
                enterprise["site"],
                enterprise["tier"],
                enterprise["stage"],
                round(health, 2),
                label,
            ))
    return rows


def main():
    rows = build_rows(build_enterprises())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["enterprise_id", "site", "tier", "stage", "health_score", "churn_90d"])
        writer.writerows(rows)
    churn = sum(row[5] for row in rows)
    print("rows=" + str(len(rows)) + " churned=" + str(churn) + " churn_rate=" + format(churn / len(rows), ".4f"))
    print("written to " + str(OUTPUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
