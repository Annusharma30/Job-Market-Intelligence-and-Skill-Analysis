"""Train and evaluate simple salary baselines and a tuned random forest."""

from pathlib import Path
import ast

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.data_loader import PROJECT_ROOT, load_jobs
from scripts.skills import extract_skills

RANDOM_STATE = 42
TOP_SKILL_COUNT = 30


def _parse_list(value):
    """Read the CSV's stringified skill list safely."""
    if isinstance(value, list):
        return value
    try:
        parsed = ast.literal_eval(str(value))
        return parsed if isinstance(parsed, list) else [str(parsed)]
    except (ValueError, SyntaxError):
        return [part.strip() for part in str(value).split(",") if part.strip()]


def _feature_frame(jobs, top_skills=None):
    """Build model features from role, experience, city, mode, and skills."""
    frame = pd.DataFrame(index=jobs.index)
    for col in ("role_category", "primary_city", "work_mode"):
        frame[col] = jobs[col].astype("object").fillna("Unknown").astype(str) if col in jobs else "Unknown"
    low = pd.to_numeric(jobs.get("minimumExperience", pd.Series(np.nan, index=jobs.index)), errors="coerce")
    high = pd.to_numeric(jobs.get("maximumExperience", pd.Series(np.nan, index=jobs.index)), errors="coerce")
    frame["experience_years"] = pd.concat([low, high], axis=1).mean(axis=1).fillna(0)
    skill_values = jobs.get("skills_list", pd.Series("", index=jobs.index))
    descriptions = jobs.get("jobDescription", pd.Series("", index=jobs.index))
    found_by_row = [set(extract_skills(" ".join(map(str, _parse_list(value))) + " " + str(desc))) for value, desc in zip(skill_values, descriptions)]
    for skill in top_skills or []:
        frame["skill__" + skill] = [int(skill in found) for found in found_by_row]
    return frame


def _metrics(y_true, y_pred):
    """Calculate MAE, RMSE, and R2 for predictions."""
    return {"MAE": mean_absolute_error(y_true, y_pred), "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))), "R2": r2_score(y_true, y_pred)}


def train_lightweight_salary_model(jobs):
    """Fit a small fallback forest without grid search when the saved model fails."""
    target = pd.to_numeric(jobs["salary_lpa"], errors="coerce")
    valid = target.notna() & (target > 0)
    training_jobs, target = jobs.loc[valid].copy(), target.loc[valid]
    if len(training_jobs) < 20:
        raise ValueError("At least 20 disclosed salary rows are required for the fallback model.")
    skill_counts = {}
    skill_values = training_jobs.get("skills_list", pd.Series("", index=training_jobs.index))
    descriptions = training_jobs.get("jobDescription", pd.Series("", index=training_jobs.index))
    for value, description in zip(skill_values, descriptions):
        for skill in set(extract_skills(" ".join(map(str, _parse_list(value))) + " " + str(description))):
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
    top_skills = [name for name, _ in sorted(skill_counts.items(), key=lambda item: (-item[1], item[0]))[:TOP_SKILL_COUNT]]
    features = _feature_frame(training_jobs, top_skills)
    city_counts = features["primary_city"].value_counts(normalize=True)
    features.loc[features["primary_city"].map(city_counts).fillna(0) < 0.01, "primary_city"] = "Other"
    use_log = bool(target.skew() > 1.5)
    target_fit = np.log1p(target) if use_log else target
    categorical = ["role_category", "primary_city", "work_mode"]
    numeric = ["experience_years"] + ["skill__" + skill for skill in top_skills]
    preprocessing = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numbers", StandardScaler(), numeric),
    ])
    # Skip cross-validation here because this path is only for a time-limited app fallback.
    model = Pipeline([
        ("features", preprocessing),
        ("regressor", RandomForestRegressor(n_estimators=100, max_depth=18, min_samples_leaf=2, n_jobs=1, random_state=RANDOM_STATE)),
    ])
    model.fit(features, target_fit)
    return {
        "model": model,
        "top_skills": top_skills,
        "use_log": use_log,
        "city_threshold": 0.01,
        "city_counts": city_counts.to_dict(),
    }


def train_salary_model(jobs=None, output_dir=None):
    """Train the salary baselines and forest and save their evaluation files."""
    jobs = load_jobs() if jobs is None else jobs.copy()
    output_dir = Path(output_dir or PROJECT_ROOT)
    target = pd.to_numeric(jobs.get("salary_lpa"), errors="coerce")
    valid = target.notna() & (target > 0)
    jobs, target = jobs.loc[valid].copy(), target.loc[valid]
    if len(jobs) < 20:
        raise ValueError("At least 20 disclosed salary rows are required to train the model.")
    # Split before learning skill rankings or rare-city thresholds to avoid test leakage.
    train_jobs, test_jobs, y_train, y_test = train_test_split(jobs, target, test_size=0.2, random_state=RANDOM_STATE)
    skill_counts = {}
    for value, desc in zip(train_jobs.get("skills_list", pd.Series("", index=train_jobs.index)), train_jobs.get("jobDescription", pd.Series("", index=train_jobs.index))):
        for skill in set(extract_skills(" ".join(map(str, _parse_list(value))) + " " + str(desc))):
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
    top_skills = [name for name, _ in sorted(skill_counts.items(), key=lambda item: (-item[1], item[0]))[:TOP_SKILL_COUNT]]
    x_train = _feature_frame(train_jobs, top_skills)
    x_test = _feature_frame(test_jobs, top_skills)
    city_counts = x_train["primary_city"].value_counts(normalize=True)
    # Fit the grouping rule on training cities, then reuse it for test cities.
    x_train.loc[x_train["primary_city"].map(city_counts).fillna(0) < 0.01, "primary_city"] = "Other"
    x_test.loc[x_test["primary_city"].map(city_counts).fillna(0) < 0.01, "primary_city"] = "Other"
    # Log salary only when training-target skew is strong (skewness greater than 1.5).
    use_log = bool(y_train.skew() > 1.5)
    y_fit = np.log1p(y_train) if use_log else y_train
    categorical = ["role_category", "primary_city", "work_mode"]
    numeric = ["experience_years"] + ["skill__" + skill for skill in top_skills]
    preprocess = ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), categorical), ("numbers", StandardScaler(), numeric)])
    ridge = Pipeline([("features", preprocess), ("regressor", Ridge(alpha=1.0))]).fit(x_train, y_fit)
    forest_pipeline = Pipeline([("features", preprocess), ("regressor", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))])
    search = GridSearchCV(forest_pipeline, {"regressor__n_estimators": [100, 200], "regressor__max_depth": [None, 12], "regressor__min_samples_leaf": [2, 5]}, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1)
    search.fit(x_train, y_fit)
    forest = search.best_estimator_
    role_medians = y_train.groupby(x_train["role_category"]).median()
    predictions = {
        "Role median baseline": {
            "train": x_train["role_category"].map(role_medians).fillna(float(y_train.median())).to_numpy(),
            "test": x_test["role_category"].map(role_medians).fillna(float(y_train.median())).to_numpy(),
        }
    }
    for name, model in (("Ridge regression", ridge), ("Random forest", forest)):
        train_pred, test_pred = model.predict(x_train), model.predict(x_test)
        if use_log:
            train_pred, test_pred = np.expm1(train_pred).clip(min=0), np.expm1(test_pred).clip(min=0)
        else:
            train_pred, test_pred = np.maximum(train_pred, 0), np.maximum(test_pred, 0)
        predictions[name] = {"train": train_pred, "test": test_pred}
    metrics = pd.DataFrame([{"model": name, **_metrics(y_test, values["test"])} for name, values in predictions.items()])
    diagnostics = pd.DataFrame([
        {
            "model": name,
            **{f"train_{metric}": value for metric, value in _metrics(y_train, values["train"]).items()},
            **{f"test_{metric}": value for metric, value in _metrics(y_test, values["test"]).items()},
            "train_test_R2_gap": _metrics(y_train, values["train"])["R2"] - _metrics(y_test, values["test"])["R2"],
        }
        for name, values in predictions.items()
    ])
    tables = output_dir / "outputs" / "tables"; charts = output_dir / "outputs" / "charts"; models = output_dir / "models"
    for folder in (tables, charts, models):
        folder.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(tables / "salary_model_metrics.csv", index=False)
    diagnostics.to_csv(tables / "salary_model_diagnostics.csv", index=False)
    importance = permutation_importance(forest, x_test, np.log1p(y_test) if use_log else y_test, n_repeats=5, random_state=RANDOM_STATE, scoring="neg_mean_absolute_error", n_jobs=-1)
    imp = pd.Series(importance.importances_mean, index=x_test.columns).sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(9, 7)); imp.sort_values().plot.barh(ax=ax); ax.set_xlabel("Mean change in negative MAE"); ax.set_title("Salary model permutation importance"); fig.tight_layout(); fig.savefig(charts / "H2_salary_feature_importance.png", dpi=160); plt.close(fig)
    # Save the fitted preprocessing and estimator as one reusable bundle.
    joblib.dump({"model": forest, "top_skills": top_skills, "use_log": use_log, "city_threshold": 0.01, "city_counts": city_counts.to_dict()}, models / "salary_model.joblib")
    return metrics


def predict_salary(model_bundle, role, experience, city, skills, work_mode="Unknown"):
    """Return the model's estimated salary in LPA for one job profile."""
    bundle = joblib.load(model_bundle) if isinstance(model_bundle, (str, Path)) else model_bundle
    row = {"role_category": role, "primary_city": city, "work_mode": work_mode, "minimumExperience": experience, "maximumExperience": experience, "skills_list": list(skills), "jobDescription": ""}
    frame = _feature_frame(pd.DataFrame([row]), bundle["top_skills"])
    if city not in bundle["city_counts"] or bundle["city_counts"].get(city, 0) < bundle["city_threshold"]:
        frame.loc[:, "primary_city"] = "Other"
    prediction = float(bundle["model"].predict(frame)[0])
    return max(0.0, float(np.expm1(prediction) if bundle["use_log"] else prediction))


if __name__ == "__main__":
    print(train_salary_model().to_string(index=False))
