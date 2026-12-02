# Verification report

Checks run on December 1, 2026, using the tracked processed data and the pinned local environment.

## Salary feature and leakage review

The target is positive `salary_lpa`. It is used to select labeled rows and calculate the target only. The model feature frame uses role category, average of the listed minimum and maximum experience, primary city, work mode, and binary indicators for recognized skills found in `skills_list` and job-description text. It does not include `salary`, `minimumSalary`, `maximumSalary`, or `salary_midpoint`. The feature frame also does not include `fresher_eligible`, company ratings, upload age, or other salary-derived fields.

The split happens before ranking skills, estimating city frequency, and checking target skew. Those decisions use training rows only. Rare-city mapping learned on training rows is applied unchanged to test rows. Ridge and Random Forest preprocessing lives inside the estimator pipelines, and the forest grid search uses cross-validation within the training split. The model still has normal dataset limitations: salary disclosure is selective, a random split can share scrape-era patterns across train and test, and no later-period or external validation has been done.

## Held-out scores and overfitting check

The values below are calculated and saved in `outputs/tables/salary_model_metrics.csv` and `outputs/tables/salary_model_diagnostics.csv`.

| Model | Train R² | Test R² | Train MAE (LPA) | Test MAE (LPA) | Train-test R² gap |
|---|---:|---:|---:|---:|---:|
| Role median baseline | 0.062 | 0.080 | 6.261 | 6.279 | -0.019 |
| Ridge regression | 0.441 | 0.453 | 4.318 | 4.373 | -0.012 |
| Random forest | 0.750 | 0.570 | 2.486 | 3.823 | 0.181 |

The Random Forest test R² is below 0.9 and is plausible for noisy posted salary ranges. It beats both baselines on held-out MAE, RMSE, and R². Its R² gap is about 0.181 and its test MAE is higher than train MAE, which indicates some overfit. The held-out result remains stronger than the baseline results, but it is not evidence of performance on a future scrape.

## README number audit

The original headline results were recalculated into `outputs/tables/project_findings.csv`. The dataset counts, skill counts, salary comparisons, p-values, correlation, skill-pair score, and FOI leader in the README agree with that output after the displayed rounding. Salary model metrics agree with `salary_model_metrics.csv` after display rounding. FOI formula weights are design choices documented in `docs/DECISIONS.md`; they are not measured findings.

One earlier statement did not match what the field records: `jobUploaded` contains relative ages such as `5 Days Ago`, not calendar weekdays. The `5 Days Ago` bucket has 157 postings while `4 Days Ago` is the largest bucket with 5,712. The README now reports this as an age-bucket difference and removes the unsupported weekend interpretation. Other original headline values reproduce from the processed tables, including the city salary p-value, the skill-count correlation, and the top FOI score.

## Deployment file checks

| App file | Size | Result |
|---|---:|---|
| `data/processed/tech_jobs_cleaned.csv` | 35.99 MiB | Tracked; below 50 MiB |
| `models/salary_model.joblib` | 28.08 MiB | Tracked pre-trained model; below 50 MiB; loaded lazily on Salary Predictor |
| `outputs/tables/city_foi_scores.csv` | 0.0033 MiB | Tracked |
| `outputs/tables/salary_model_metrics.csv` | 0.0002 MiB | Tracked |

No app-required file exceeds 50 MiB, so a reduced app-only CSV is not needed. The processed tech CSV is tracked, and `data/raw/` remains ignored. The largest tracked file is `data/processed/india_jobs_cleaned.csv` at 83.49 MiB; it is below GitHub's 100 MB per-file limit but is not needed by the app.

All tracked files larger than 10 MiB at the time of the scan:

- `data/processed/india_jobs_cleaned.csv` — 83.49 MiB
- `data/processed/skills_exploded.csv` — 41.79 MiB
- `data/processed/tech_jobs_cleaned.csv` — 35.99 MiB
- `data/processed/skills_for_powerbi.csv` — 11.13 MiB

## App, test, and repository checks

- Ran `python -m scripts.salary_model`; it generated the tracked pre-trained model and wrote the metrics. The resulting model file is below 50 MiB.
- Preserved the existing `H1_salary_feature_importance.png`; the refreshed model importance chart is written as `H2_salary_feature_importance.png`.
- Opened every page in a fresh Streamlit `AppTest`; all pages completed without exceptions. Model loading occurred only after selecting Salary Predictor. With the model temporarily moved aside, the Salary Predictor's lightweight fallback trained successfully and returned no app exceptions; the tracked file was restored afterward.
- Started the Streamlit server and checked `/_stcore/health`; it returned `ok`.
- In the local AppTest process, startup/Home used about 136 MiB working set with a 186 MiB process peak. Salary Predictor used about 308 MiB with a 323 MiB peak after loading the model. Resume Matcher used about 339 MiB with a 367 MiB peak after building its cached sparse index; first index build took about 16 seconds.
- DataFrame memory was 60.30 MiB when reading the full CSV. Reading only the app's 11 required columns used 45.93 MiB before categorical conversion and 39.31 MiB after conversion.
- `pytest` passed locally. The GitHub Actions workflow is configured for pushes and pull requests with Python 3.11; that hosted workflow cannot run until the commit is pushed.
- Pinned requirements installed successfully in the local Python 3.13 environment. The local machine does not have Python 3.11 installed, so the workflow is the Python 3.11 verification.
- No Windows absolute paths were found in app, scripts, docs, README, or requirements.
- A broad credential-keyword scan returned ordinary text such as `token` in documentation/tests, the `asttokens` package name, job-description terms in data, and encoded notebook chart output. A targeted scan for credential assignments to API keys, access tokens, passwords, or secrets found no matches.

## App statistic audit (December 2, 2026)

The previously reported zero tech-postings KPI cannot be reproduced from the current tracked app and data. `scripts/data_loader.py` loads the tech-only `tech_jobs_cleaned.csv`; its 32,438 rows are the technology postings. The Home KPI uses `len(jobs)`. It does not read or filter a boolean `is_tech_role` field, and the app stops with a clear message if this processed file is empty. Independent pandas checks also confirm the four Home values: 32,438 postings, 18,740 distinct skill labels, 428 distinct city labels, and 6,482 companies.

The 18,740 versus 18,702 skill-label difference came from counting different processed fields. The app counts the current tech CSV's `skills_list` labels after trimming whitespace and case-folding; `project_findings.csv` previously counted case-sensitive labels in `skills_exploded.csv`, which has 241,109 rows from a different processing snapshot. The app and README now use the same explicit definition and number. The 428 city-label count includes the `Not Specified` placeholder, which is disclosed in the README.

`scripts/audit_stats.py` recomputes the UI values and README findings from the processed data, then compares them with app calculations and saved model metrics. It writes `outputs/tables/app_stats_audit.csv` with 67 comparisons: **67 matched, 0 mismatched**. The checks cover Home KPIs, the default and three Market Explorer filter counts, the top 15 skill counts, role salary median/mean, all four fields for the top five FOI cities, the small-sample warning, salary MAE, a sample resume score, README findings, and README model metrics.
