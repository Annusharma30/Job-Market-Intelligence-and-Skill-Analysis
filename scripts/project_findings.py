"""Recalculate the README's original headline findings from processed tables."""

import ast
import json
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr

from scripts.data_loader import PROJECT_ROOT, load_jobs

FOI_TOP_TIER_SCORE = 70


def _row(name, primary, primary_value, primary_unit, secondary="", secondary_value="", secondary_unit="", note=""):
    """Build one documented finding row with its calculated values."""
    return {
        "finding": name,
        "primary_metric": primary,
        "primary_value": primary_value,
        "primary_unit": primary_unit,
        "secondary_metric": secondary,
        "secondary_value": secondary_value,
        "secondary_unit": secondary_unit,
        "method_note": note,
    }


def _unique_tech_skill_labels(jobs):
    """Count distinct case-insensitive labels in the app's tech-only CSV."""
    labels = set()
    for value in jobs["skills_list"].fillna(""):
        try:
            parsed = ast.literal_eval(str(value))
            parts = parsed if isinstance(parsed, list) else str(value).split(",")
        except (ValueError, SyntaxError):
            parts = str(value).split(",")
        labels.update(str(part).strip().casefold() for part in parts if str(part).strip())
    return len(labels)


def calculate_project_findings():
    """Recalculate the project summary and ten headline finding metrics."""
    jobs = load_jobs()
    skill_path = PROJECT_ROOT / "data" / "processed" / "skills_exploded.csv"
    skills = pd.read_csv(skill_path, low_memory=False)
    summary_path = PROJECT_ROOT / "data" / "processed" / "project_summary.json"
    source_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [
        _row("Source postings", "raw_postings", source_summary["total_raw_records"], "postings", "tech_postings", len(jobs), "postings", "Raw count is read from the tracked cleaning summary; tech count is counted in the processed tech CSV."),
        _row("Unique skill labels", "unique_skills", _unique_tech_skill_labels(jobs), "labels", note="Distinct trimmed case-insensitive labels in skills_list from the processed tech-only CSV; synonyms and spelling variants are not merged."),
        _row("Cities and companies", "cities", jobs["primary_city"].nunique(), "cities", "companies", jobs["companyName"].nunique(), "companies"),
    ]

    skill_counts = skills.groupby("skill")["jobId"].nunique().sort_values(ascending=False)
    top_skill = skill_counts.index[0]
    rows.append(_row("Top skill demand", f"{top_skill}_postings", int(skill_counts.iloc[0]), "postings", "penetration_pct", float(skill_counts.iloc[0] / len(jobs) * 100), "percent", "Counts unique posting IDs in the exploded skills table."))

    fresher_count = int(jobs["fresher_eligible"].fillna(False).astype(bool).sum())
    rows.append(_row("Fresher eligibility", "fresher_postings", fresher_count, "postings", "fresher_share_pct", float(fresher_count / len(jobs) * 100), "percent", "Uses the cleaned fresher_eligible column."))

    salaries = jobs.loc[pd.to_numeric(jobs["salary_lpa"], errors="coerce") > 0].copy()
    hyderabad = salaries.loc[salaries["primary_city"] == "Hyderabad", "salary_lpa"]
    bengaluru = salaries.loc[salaries["primary_city"] == "Bengaluru", "salary_lpa"]
    p_value = mannwhitneyu(hyderabad, bengaluru, alternative="two-sided").pvalue
    rows.append(_row("Hyderabad and Bengaluru salaries", "hyderabad_median_lpa", float(hyderabad.median()), "LPA", "bengaluru_median_lpa_and_p", f"{bengaluru.median():.2f}; {p_value:.4f}", "LPA; p-value", "Two-sided Mann-Whitney U test on positive disclosed salary_lpa values."))

    role_medians = salaries.groupby("role_category")["salary_lpa"].median()
    senior_median = float(role_medians.get("Technical Lead / Architect", float("nan")))
    junior_median = float(role_medians.get("Software Engineer", float("nan")))
    rows.append(_row("Role salary comparison", "lead_architect_median_lpa", senior_median, "LPA", "software_engineer_median_lpa_and_ratio", f"{junior_median:.3f}; {senior_median / junior_median:.2f}", "LPA; ratio", "Compares the median disclosed salary in the existing role categories."))

    generative_ai = skills.loc[skills["skill"].str.casefold() == "generative ai"].copy()
    generative_ai = generative_ai.loc[pd.to_numeric(generative_ai["salary_lpa"], errors="coerce") > 0]
    market_median = float(salaries["salary_lpa"].median())
    skill_median = float(generative_ai["salary_lpa"].median())
    premium = (skill_median / market_median - 1) * 100
    rows.append(_row("Generative AI salary premium", "generative_ai_median_lpa", skill_median, "LPA", "market_median_lpa_and_premium_pct", f"{market_median:.2f}; {premium:.1f}", "LPA; percent", f"Unadjusted medians; {generative_ai['jobId'].nunique()} postings with this skill have disclosed positive salary."))

    fresher_companies = jobs.loc[jobs["fresher_eligible"].fillna(False)].groupby("companyName")["jobId"].nunique().sort_values(ascending=False)
    rows.append(_row("Largest fresher employer", "company", fresher_companies.index[0], "name", "fresher_postings", int(fresher_companies.iloc[0]), "postings", "Counts unique postings flagged fresher_eligible."))

    age_counts = jobs["jobUploaded"].value_counts()
    low_age_bucket = "5 Days Ago"
    peak_age_bucket = str(age_counts.idxmax())
    rows.append(_row("Posting age-bucket variation", f"{low_age_bucket}_postings", int(age_counts.get(low_age_bucket, 0)), "postings", f"{peak_age_bucket}_postings", int(age_counts.max()), "postings", "jobUploaded is relative posting age, not a calendar day; this cannot support a weekend claim."))

    top_fifteen = skill_counts.head(15).index.tolist()
    job_sets = {skill: set(skills.loc[skills["skill"] == skill, "jobId"]) for skill in top_fifteen}
    pair_values = []
    for first, second in combinations(top_fifteen, 2):
        union_count = len(job_sets[first] | job_sets[second])
        pair_values.append((len(job_sets[first] & job_sets[second]) / union_count, first, second))
    pair_score, first_skill, second_skill = max(pair_values)
    rows.append(_row("Strongest top-skill pair", "skill_pair", f"{first_skill} + {second_skill}", "pair", "jaccard", pair_score, "score", "Jaccard comparison within the 15 most frequent skills, matching the notebook method."))

    skill_counts_by_job = skills.groupby("jobId")["skill"].count().rename("skill_count")
    salary_by_job = jobs[["jobId", "salary_lpa"]].drop_duplicates("jobId")
    correlation_data = salary_by_job.merge(skill_counts_by_job, on="jobId", how="inner")
    correlation_data = correlation_data.loc[correlation_data["salary_lpa"] > 0]
    correlation, correlation_p = pearsonr(correlation_data["skill_count"], correlation_data["salary_lpa"])
    rows.append(_row("Skill count and salary correlation", "pearson_r", float(correlation), "correlation", "p_value", float(correlation_p), "p-value", "Pearson correlation on postings with positive disclosed salary, using skill-row count as in notebook 04."))

    foi_path = PROJECT_ROOT / "outputs" / "tables" / "city_foi_scores.csv"
    foi = pd.read_csv(foi_path).sort_values("FOI_score", ascending=False)
    leader = foi.iloc[0]
    rows.append(_row("Fresher Opportunity Index", "leading_city", leader["city"], "name", "leader_score_and_cities_at_top_tier", f"{leader['FOI_score']:.1f}; {(foi['FOI_score'] >= FOI_TOP_TIER_SCORE).sum()}", "score / city count", f"Top-tier threshold is {FOI_TOP_TIER_SCORE}; scores and weights are from the saved FOI table."))

    result = pd.DataFrame(rows)
    output = PROJECT_ROOT / "outputs" / "tables" / "project_findings.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result


if __name__ == "__main__":
    print(calculate_project_findings().to_string(index=False))
