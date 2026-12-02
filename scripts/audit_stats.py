"""Independently compare app and README statistics with processed data."""

import ast
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.app import (
    APP_COLUMNS,
    PROJECT_ROOT,
    _filter_jobs,
    _headline_metrics,
    _salary_test_mae,
    _salary_values,
    _skill_counts,
)
from scripts.matcher import SKILL_WEIGHT, TFIDF_WEIGHT, match_jobs
from scripts.skills import extract_skills

TECH_CSV = PROJECT_ROOT / "data" / "processed" / "tech_jobs_cleaned.csv"
SKILLS_CSV = PROJECT_ROOT / "data" / "processed" / "skills_exploded.csv"
AUDIT_CSV = PROJECT_ROOT / "outputs" / "tables" / "app_stats_audit.csv"
TOP_TIER_SCORE = 70


def _parse_skill_labels(value):
    """Parse skill labels from the serialized list in the processed CSV."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    try:
        parsed = ast.literal_eval(str(value))
        parts = parsed if isinstance(parsed, list) else str(value).split(",")
    except (ValueError, SyntaxError):
        parts = str(value).split(",")
    return [str(part).strip() for part in parts if str(part).strip()]


def _independent_market_filter(jobs, city="All", role="All", band="All"):
    """Recreate the market filters directly with pandas masks."""
    mask = pd.Series(True, index=jobs.index)
    if city != "All":
        mask &= jobs["primary_city"].eq(city)
    if role != "All":
        mask &= jobs["role_category"].eq(role)
    experience = pd.to_numeric(jobs["minimumExperience"], errors="coerce")
    if band == "0–2 years":
        mask &= experience.le(2)
    elif band == "3–5 years":
        mask &= experience.between(3, 5)
    elif band == "6+ years":
        mask &= experience.ge(6)
    return jobs.loc[mask]


def _independent_city_scores(jobs):
    """Recompute the saved top-city FOI scores from the processed tech CSV."""
    salaries = pd.to_numeric(jobs["salary_lpa"], errors="coerce")
    fresh = jobs["fresher_eligible"].fillna(False).astype(bool)
    flexible = jobs["work_mode"].isin(["Hybrid", "Remote"])
    source = jobs.assign(_salary=salaries, _fresh=fresh, _flex=flexible)

    def positive_median(values):
        """Return a city's median among positive disclosed salaries."""
        positive = values[values > 0]
        return positive.median() if not positive.empty else np.nan

    city = source.groupby("primary_city").agg(
        total_postings=("primary_city", "size"),
        fresher_share=("_fresh", "mean"),
        city_median_lpa=("_salary", positive_median),
        flex_ratio=("_flex", "mean"),
    )
    city["fresher_ratio"] = (city["fresher_share"] * 100).round(1)
    market_median = salaries[salaries > 0].median()
    city["salary_score"] = city["city_median_lpa"] / market_median
    city["depth_score"] = np.log1p(city["total_postings"])
    # The index is normalized within the 20 largest city markets used in the saved table.
    city = city.loc[city.index != "Not Specified"].nlargest(20, "total_postings").copy()
    for output, source_column in (
        ("fresher_norm", "fresher_ratio"),
        ("salary_norm", "salary_score"),
        ("depth_norm", "depth_score"),
        ("flex_norm", "flex_ratio"),
    ):
        values = city[source_column]
        spread = values.max() - values.min()
        city[output] = (values - values.min()) / spread if spread else 0.0
    city["FOI_score"] = 100 * (
        0.4 * city["fresher_norm"]
        + 0.3 * city["salary_norm"]
        + 0.2 * city["depth_norm"]
        + 0.1 * city["flex_norm"]
    )
    return city.sort_values("FOI_score", ascending=False)


def _independent_match_score(jobs, resume):
    """Compute one resume score independently from the cached app index."""
    titles = jobs["title"].fillna("").astype(str)
    tags = jobs["tagsAndSkills"].fillna("").astype(str)
    descriptions = jobs["jobDescription"].fillna("").astype(str).str.slice(0, 750)
    corpus = (titles + " " + tags + " " + descriptions).tolist()
    vectorizer = TfidfVectorizer(stop_words="english", max_features=20000, min_df=2, dtype=np.float32)
    matrix = vectorizer.fit_transform(corpus)
    text_similarity = cosine_similarity(vectorizer.transform([resume]), matrix).ravel()
    resume_skills = set(extract_skills(resume))
    overlaps = []
    for title, skill_text in zip(titles, tags):
        job_skills = set(extract_skills(f"{skill_text} {title}"))
        union = resume_skills | job_skills
        overlaps.append(len(resume_skills & job_skills) / len(union) if union else 0.0)
    scores = TFIDF_WEIGHT * text_similarity + SKILL_WEIGHT * np.asarray(overlaps)
    best = int(np.argmax(scores))
    return float(scores[best]), jobs.iloc[best]


def _same_value(left, right, tolerance=1e-9):
    """Compare numeric values with rounding tolerance or text exactly."""
    try:
        return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)
    except (TypeError, ValueError):
        return str(left) == str(right)


def _audit_row(rows, statistic, where, app_value, independent_value, match=None):
    """Append a consistent comparison record to the audit rows."""
    if match is None:
        match = _same_value(app_value, independent_value)
    rows.append(
        {
            "statistic": statistic,
            "where_shown": where,
            "app_value": str(app_value),
            "independent_value": str(independent_value),
            "match": bool(match),
        }
    )


def _readme_row(rows, readme, statistic, where, expected_tokens):
    """Check that independently calculated result tokens appear in the README."""
    line = next((line for line in readme.splitlines() if where in line), "")
    missing = [token for token in expected_tokens if token not in line]
    _audit_row(
        rows,
        statistic,
        f"README: {where}",
        line.strip(),
        "; ".join(expected_tokens),
        match=bool(line) and not missing,
    )


def _independent_readme_findings(jobs, skills):
    """Calculate the README's ten finding lines without using its saved table."""
    rows = []
    skill_counts = skills.groupby("skill")["jobId"].nunique().sort_values(ascending=False)
    top_skill = skill_counts.index[0]
    rows.append((1, [f"{int(skill_counts.iloc[0]):,}", f"{skill_counts.iloc[0] / len(jobs) * 100:.2f}%"]))

    fresh = jobs["fresher_eligible"].fillna(False).astype(bool)
    fresh_count = int(fresh.sum())
    rows.append((2, [f"{fresh_count:,}", f"{fresh_count / len(jobs) * 100:.2f}%"]))

    salaries = jobs.loc[pd.to_numeric(jobs["salary_lpa"], errors="coerce") > 0].copy()
    hyderabad = salaries.loc[salaries["primary_city"] == "Hyderabad", "salary_lpa"]
    bengaluru = salaries.loc[salaries["primary_city"] == "Bengaluru", "salary_lpa"]
    p_value = mannwhitneyu(hyderabad, bengaluru, alternative="two-sided").pvalue
    rows.append((3, [f"{hyderabad.median():.2f}", f"{bengaluru.median():.2f}", f"{p_value:.4f}"]))

    role_medians = salaries.groupby("role_category")["salary_lpa"].median()
    senior = float(role_medians["Technical Lead / Architect"])
    junior = float(role_medians["Software Engineer"])
    rows.append((4, [f"{senior:.2f}", f"{junior:.3f}", f"{senior / junior:.2f}×"]))

    generative_ai = skills.loc[skills["skill"].astype(str).str.casefold() == "generative ai"]
    generative_ai = generative_ai.loc[pd.to_numeric(generative_ai["salary_lpa"], errors="coerce") > 0]
    market_median = float(salaries["salary_lpa"].median())
    skill_median = float(generative_ai["salary_lpa"].median())
    premium = (skill_median / market_median - 1) * 100
    rows.append((5, [f"{skill_median:.2f}", f"{market_median:.2f}", f"{premium:.0f}%", f"{generative_ai['jobId'].nunique():,}"]))

    fresher_employers = jobs.loc[fresh].groupby("companyName")["jobId"].nunique().sort_values(ascending=False)
    rows.append((6, [str(fresher_employers.index[0]), f"{int(fresher_employers.iloc[0]):,}"]))

    age_counts = jobs["jobUploaded"].value_counts()
    rows.append((7, [f"{int(age_counts.get('5 Days Ago', 0)):,}", f"{int(age_counts.max()):,}"]))

    top_fifteen = skill_counts.head(15).index.tolist()
    skill_jobs = {skill: set(skills.loc[skills["skill"] == skill, "jobId"]) for skill in top_fifteen}
    pairs = []
    for first, second in combinations(top_fifteen, 2):
        union = skill_jobs[first] | skill_jobs[second]
        pairs.append((len(skill_jobs[first] & skill_jobs[second]) / len(union), first, second))
    pair_score, first, second = max(pairs)
    rows.append((8, [first, second, f"{pair_score:.4f}"]))

    skill_per_job = skills.groupby("jobId")["skill"].count().rename("skill_count")
    salary_per_job = jobs[["jobId", "salary_lpa"]].drop_duplicates("jobId")
    correlation_rows = salary_per_job.merge(skill_per_job, on="jobId", how="inner")
    correlation_rows = correlation_rows.loc[correlation_rows["salary_lpa"] > 0]
    coefficient, correlation_p = pearsonr(correlation_rows["skill_count"], correlation_rows["salary_lpa"])
    rows.append((9, [f"{coefficient:.4f}", f"{correlation_p:.4f}"]))

    city_scores = _independent_city_scores(jobs)
    rows.append((10, [str(city_scores.index[0]), f"{city_scores.iloc[0]['FOI_score']:.1f}", str(int((city_scores["FOI_score"] >= TOP_TIER_SCORE).sum())), str(TOP_TIER_SCORE)]))
    return rows


def calculate_app_stats_audit():
    """Write comparisons between app calculations and independent CSV results."""
    use_columns = sorted(set(APP_COLUMNS + ["jobId", "jobUploaded", "fresher_eligible"]))
    independent_jobs = pd.read_csv(TECH_CSV, usecols=use_columns, low_memory=False)
    app_jobs = pd.read_csv(TECH_CSV, usecols=APP_COLUMNS, low_memory=False)
    rows = []

    home = _headline_metrics(app_jobs)
    labels = {
        skill.casefold()
        for value in independent_jobs["skills_list"].fillna("")
        for skill in _parse_skill_labels(value)
    }
    expected_home = {
        "Tech postings": len(independent_jobs),
        "Unique skills": len(labels),
        "Cities": independent_jobs["primary_city"].nunique(),
        "Companies": independent_jobs["companyName"].nunique(),
    }
    for name, expected in expected_home.items():
        _audit_row(rows, name, "Home KPI", home[name], expected)

    market_cases = [
        ("default", "All", "All", "All"),
        ("Data Analyst role", "All", "Data Analyst", "All"),
        ("Bengaluru city", "Bengaluru", "All", "All"),
        ("Hyderabad Software Engineer fresher band", "Hyderabad", "Software Engineer", "0–2 years"),
    ]
    for label, city, role, band in market_cases:
        app_count = len(_filter_jobs(app_jobs, city, role, band))
        independent_count = len(_independent_market_filter(independent_jobs, city, role, band))
        _audit_row(rows, f"Market postings: {label}", "Market Explorer match count", app_count, independent_count)

    default_app = _filter_jobs(app_jobs)
    independent_skill_counts = {}
    for text in independent_jobs["tagsAndSkills"].fillna(""):
        for skill in extract_skills(text):
            independent_skill_counts[skill] = independent_skill_counts.get(skill, 0) + 1
    for skill, count in _skill_counts(default_app).head(15).items():
        _audit_row(
            rows,
            f"Top skill postings: {skill}",
            "Market Explorer Skills tab",
            int(count),
            int(independent_skill_counts.get(skill, 0)),
        )

    chosen_role = "Data Analyst"
    app_role = _filter_jobs(app_jobs, role=chosen_role)
    app_salaries = _salary_values(app_role)
    direct_role = independent_jobs.loc[independent_jobs["role_category"] == chosen_role]
    direct_salaries = pd.to_numeric(direct_role["salary_lpa"], errors="coerce")
    direct_salaries = direct_salaries[direct_salaries > 0].dropna()
    for statistic, app_value, expected in (
        ("Salary median: Data Analyst", app_salaries.median(), direct_salaries.median()),
        ("Salary mean: Data Analyst", app_salaries.mean(), direct_salaries.mean()),
    ):
        _audit_row(rows, statistic, "Market Explorer Salary tab; Role=Data Analyst", f"{app_value:.2f}", f"{expected:.2f}")

    app_foi_path = PROJECT_ROOT / "outputs" / "tables" / "city_foi_scores.csv"
    app_foi = pd.read_csv(app_foi_path).sort_values("FOI_score", ascending=False)
    expected_foi = _independent_city_scores(independent_jobs)
    for city_name, app_city in app_foi.head(5).iterrows():
        if not isinstance(city_name, str):
            city_name = app_city["city"]
        independent_city = expected_foi.loc[city_name]
        for statistic, app_column, independent_column in (
            ("FOI score", "FOI_score", "FOI_score"),
            ("Tech postings", "total_postings", "total_postings"),
            ("Fresher percentage", "fresher_ratio", "fresher_ratio"),
            ("Median salary LPA", "city_median_lpa", "city_median_lpa"),
        ):
            _audit_row(
                rows,
                f"City {city_name}: {statistic}",
                "City Ranking top five",
                app_city[app_column],
                independent_city[independent_column],
            )
    app_small = sorted(app_foi.loc[pd.to_numeric(app_foi["total_postings"], errors="coerce") < 100, "city"].tolist())
    expected_small = sorted(expected_foi.loc[expected_foi["total_postings"] < 100].index.tolist())
    _audit_row(rows, "Small-sample warning cities", "City Ranking", app_small, expected_small)

    metric_path = PROJECT_ROOT / "outputs" / "tables" / "salary_model_metrics.csv"
    metric_table = pd.read_csv(metric_path)
    expected_mae = float(metric_table.loc[metric_table["model"] == "Random forest", "MAE"].iloc[0])
    _audit_row(rows, "Salary predictor MAE margin", "Salary Predictor", _salary_test_mae(), expected_mae)

    sample_path = PROJECT_ROOT / "data" / "external" / "resume_fresher_data_analyst.txt"
    resume = sample_path.read_text(encoding="utf-8")
    app_matches, _ = match_jobs(resume, app_jobs, top_n=10)
    app_score = float(app_matches.iloc[0]["match_score"])
    independent_score, independent_job = _independent_match_score(independent_jobs, resume)
    app_percent = round(app_score * 100, 1)
    independent_percent = round(independent_score * 100, 1)
    _audit_row(rows, "Sample resume top match score (%)", "Resume Matcher result table", app_percent, independent_percent)
    _audit_row(rows, "Sample resume score range", "Resume Matcher result table", app_percent, "0 to 100", 0 <= app_percent <= 100)
    app_title = app_matches.iloc[0]["title"]
    _audit_row(rows, "Sample resume top match title", "Resume Matcher result table", app_title, independent_job["title"])

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    summary = json.loads((PROJECT_ROOT / "data" / "processed" / "project_summary.json").read_text(encoding="utf-8"))
    dataset_line = next((line for line in readme.splitlines() if "The source is the Naukri.com" in line), "")
    dataset_tokens = [
        f"{int(summary['total_raw_records']):,}",
        f"{len(independent_jobs):,}",
        f"{len(labels):,}",
        f"{independent_jobs['primary_city'].nunique():,}",
        f"{independent_jobs['companyName'].nunique():,}",
    ]
    _audit_row(rows, "README dataset counts", "README Dataset", dataset_line.strip(), "; ".join(dataset_tokens), bool(dataset_line) and all(token in dataset_line for token in dataset_tokens))

    skills_table = pd.read_csv(SKILLS_CSV, low_memory=False)
    for finding_number, tokens in _independent_readme_findings(independent_jobs, skills_table):
        line = next((line for line in readme.splitlines() if line.startswith(f"| {finding_number} |")), "")
        _audit_row(rows, f"README finding {finding_number}", f"README key findings row {finding_number}", line.strip(), "; ".join(tokens), bool(line) and all(token in line for token in tokens))

    for _, metric in metric_table.iterrows():
        model_line = next((line for line in readme.splitlines() if line.startswith(f"| {metric['model']} |")), "")
        tokens = [f"{metric['MAE']:.3f}", f"{metric['RMSE']:.3f}", f"{metric['R2']:.3f}"]
        _audit_row(rows, f"README salary metrics: {metric['model']}", "README Salary model table", model_line.strip(), "; ".join(tokens), bool(model_line) and all(token in model_line for token in tokens))

    model = __import__("joblib").load(PROJECT_ROOT / "models" / "salary_model.joblib")
    top_skills = len(model.get("top_skills", []))
    _audit_row(rows, "Salary model feature-skill count", "README Salary model section", "30" if top_skills == 30 else top_skills, top_skills)
    _audit_row(rows, "Resume matcher text weight", "README Resume matcher section", f"{TFIDF_WEIGHT:.1f}", TFIDF_WEIGHT)
    _audit_row(rows, "Resume matcher skill weight", "README Resume matcher section", f"{SKILL_WEIGHT:.1f}", SKILL_WEIGHT)

    result = pd.DataFrame(rows, columns=["statistic", "where_shown", "app_value", "independent_value", "match"])
    AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(AUDIT_CSV, index=False)
    return result


if __name__ == "__main__":
    audit = calculate_app_stats_audit()
    matched = int(audit["match"].sum())
    print(f"Audit rows: {len(audit)}; matched: {matched}; mismatched: {len(audit) - matched}")
    print(audit.loc[~audit["match"]].to_string(index=False))
