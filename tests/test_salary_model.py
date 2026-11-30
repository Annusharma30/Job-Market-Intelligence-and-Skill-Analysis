"""Tests that a fitted salary model can predict a positive value."""

import pandas as pd
from scripts.salary_model import _feature_frame, predict_salary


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
