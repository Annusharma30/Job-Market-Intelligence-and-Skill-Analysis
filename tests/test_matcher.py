"""Tests that text and skill overlap rank a relevant job first."""

import pandas as pd
from scripts.matcher import match_jobs


def test_relevant_data_analyst_ranks_above_unrelated_job():
    """Python, SQL, and Pandas experience should match an analyst posting."""
    jobs = pd.DataFrame([
        {"title": "Data Analyst", "tagsAndSkills": "Python SQL Pandas", "jobDescription": "Analyze data with Python and SQL"},
        {"title": "Civil Site Engineer", "tagsAndSkills": "Construction Surveying", "jobDescription": "Manage building site work"},
    ])
    matches, _ = match_jobs("Data analyst with Python SQL Pandas experience", jobs)
    assert matches.iloc[0]["title"] == "Data Analyst"
