"""Check app totals against independently computed processed CSV values."""

import ast
from pathlib import Path

import pandas as pd
import pytest

from app.app import _filter_jobs, _headline_metrics
from scripts.data_loader import APP_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TECH_CSV = PROJECT_ROOT / "data" / "processed" / "tech_jobs_cleaned.csv"


@pytest.fixture(scope="module")
def tech_jobs():
    """Read the same tech-only app columns once for these checks."""
    return pd.read_csv(TECH_CSV, usecols=APP_COLUMNS, low_memory=False)


def _independent_skill_label_count(values):
    """Count trimmed, case-insensitive labels without using the app helper."""
    labels = set()
    for value in values.fillna(""):
        try:
            parsed = ast.literal_eval(str(value))
            parts = parsed if isinstance(parsed, list) else str(value).split(",")
        except (ValueError, SyntaxError):
            parts = str(value).split(",")
        labels.update(str(part).strip().casefold() for part in parts if str(part).strip())
    return len(labels)


def test_home_kpis_match_independent_processed_data(tech_jobs):
    """All four Home KPI values must agree with direct CSV calculations."""
    displayed = _headline_metrics(tech_jobs)
    assert displayed["Tech postings"] == len(tech_jobs) == 32_438
    assert displayed["Tech postings"] > 0
    assert displayed["Unique skills"] == _independent_skill_label_count(tech_jobs["skills_list"]) == 18_740
    assert displayed["Cities"] == tech_jobs["primary_city"].nunique() == 428
    assert displayed["Companies"] == tech_jobs["companyName"].nunique() == 6_482


def test_default_market_explorer_count_is_positive(tech_jobs):
    """The default All filters retain the full, nonempty tech-only dataset."""
    displayed_count = len(_filter_jobs(tech_jobs))
    independently_counted = len(pd.read_csv(TECH_CSV, usecols=["jobId"], low_memory=False))
    assert displayed_count > 0
    assert displayed_count == independently_counted == 32_438
