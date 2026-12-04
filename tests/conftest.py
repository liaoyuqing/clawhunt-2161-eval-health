"""Shared fixtures for the unit tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cal_eval_health.data import Record, columns, load_records

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "health_eval_sample.csv"
SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "report.sample.json"


@pytest.fixture(scope="session")
def fixture_path():
    return FIXTURE


@pytest.fixture(scope="session")
def sample_path():
    return SAMPLE


@pytest.fixture(scope="session")
def fixture_records():
    return load_records(FIXTURE)


@pytest.fixture(scope="session")
def fixture_arrays(fixture_records):
    values = columns(fixture_records)
    risk = -np.asarray(values["health_score"], dtype=float)
    labels = np.asarray(values["churn_90d"], dtype=int)
    return risk, labels


@pytest.fixture(scope="session")
def make_block():
    """Build a fictional segment with a fixed seed and a real churn signal."""

    def build(site, rows, enterprises, seed, tier="Tier-Basic", stage="Stage-Launch"):
        generator = np.random.default_rng(seed)
        out = []
        for index in range(rows):
            health = float(generator.uniform(0.0, 100.0))
            chance = 1.0 / (1.0 + np.exp(-(0.07 * (55.0 - health))))
            label = int(generator.random() < chance)
            out.append(Record("ent-" + site + "-" + str(index % enterprises), site, tier, stage, health, label))
        return out

    return build
