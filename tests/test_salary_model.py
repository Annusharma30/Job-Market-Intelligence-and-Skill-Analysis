"""Tests that a fitted salary model can predict a positive value."""

import pandas as pd
from scripts.salary_model import _feature_frame, predict_salary, train_lightweight_salary_model


class FixedModel:
    """Tiny estimator used to check the prediction interface."""
    def predict(self, frame):
        """Return a positive fixture prediction."""
        return [2.0]


def test_predict_returns_positive_number():
    """Valid input should pass through the salary prediction helper."""
    bundle = {"model": FixedModel(), "top_skills": ["Python"], "use_log": False, "city_counts": {"Pune": 0.1}, "city_threshold": 0.01}
    result = predict_salary(bundle, "Data Analyst", 1, "Pune", ["Python"])
    assert result > 0


def test_lightweight_fallback_trains_without_grid_search():
    """The app fallback should fit a small forest and predict a positive salary."""
    jobs = pd.DataFrame({
        "role_category": ["Data Analyst"] * 30,
        "primary_city": ["Pune"] * 30,
        "work_mode": ["Hybrid"] * 30,
        "minimumExperience": [1] * 30,
        "maximumExperience": [2] * 30,
        "skills_list": [["Python", "SQL"]] * 30,
        "jobDescription": ["Analyze data with Python and SQL"] * 30,
        "salary_lpa": [6 + (index % 5) for index in range(30)],
    })
    bundle = train_lightweight_salary_model(jobs)
    estimate = predict_salary(bundle, "Data Analyst", 1, "Pune", ["Python", "SQL"], "Hybrid")
    assert estimate > 0
