[![Tests](https://github.com/Annusharma30/Job-Market-Intelligence-and-Skill-Analysis/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Annusharma30/Job-Market-Intelligence-and-Skill-Analysis/actions/workflows/tests.yml)

# India Job Market Intelligence and Skill Analysis

An analysis of Naukri.com postings that summarizes skill demand, salary, city opportunity, and fresher access, with an interactive market explorer, salary estimator, and resume matcher.

## Problem statement

Job seekers and hiring teams need a clearer view of which skills appear in technology postings, how posted salary varies by role and city, and where entry-level openings are concentrated. This project analyzes cleaned job postings to explore those questions and make the results easier to inspect.

## Dataset

The source is the Naukri.com India Job Market 2025–26 dataset. The tracked `data/processed/tech_jobs_cleaned.csv` file contains 32,438 classified technology postings. The original summary reports 97,929 source postings. Those technology postings contain 18,740 distinct trimmed, case-insensitive skill labels, 428 distinct city labels, and 6,482 companies. Skill labels are not merged into canonical concepts; the city-label count includes the `Not Specified` placeholder. The raw CSV is ignored by Git; the processed file needed by the app is tracked. The cleaning notebooks and [data dictionary](docs/data_dictionary.md) describe the data.

## Key findings

The table below keeps the original ten themes. Values are recorded in [`project_findings.csv`](outputs/tables/project_findings.csv) from the tracked project summary and processed tables. Salary results describe disclosed posted ranges.

| # | Finding | Recalculated result | Caveat |
|---|---|---|---|
| 1 | Python is the most common skill label | 4,959 postings; 15.29% | Uses unique posting IDs in the exploded skills table. |
| 2 | Fresher-eligible postings are a minority | 6,556; 20.21% | Uses the cleaned indicator based on minimum experience. |
| 3 | Hyderabad and Bengaluru disclosed salaries are similar in this test | Median ₹13.50 vs ₹13.25 LPA; Mann–Whitney p = 0.4745 | A non-significant result does not prove equal distributions. |
| 4 | Technical Lead / Architect postings have a higher salary median than Software Engineer postings | ₹25.00 vs ₹5.875 LPA; 4.26× | Medians are from disclosed postings and are not adjusted for other differences. |
| 5 | Generative AI has a high unadjusted salary premium in this sample | ₹22.50 vs ₹9.00 LPA overall median; +150% | Only 60 skill-tagged postings had disclosed positive salary; association is not causation. |
| 6 | Accenture has the largest fresher-eligible posting count | 1,088 | Dataset and scrape coverage determine the count. |
| 7 | Posting counts vary across relative age buckets | `5 Days Ago`: 157; `4 Days Ago`: 5,712 | `jobUploaded` is relative age, not a calendar weekday; this does not support a weekend claim. |
| 8 | Spring Boot and Microservices are the strongest pair among the top skill labels | Jaccard 0.4053 | The search is limited to the 15 most frequent skill labels. |
| 9 | Skill count has a small, non-significant Pearson correlation with disclosed salary | r = 0.0201; p = 0.1088 | Correlation does not rule out role-specific patterns. |
| 10 | Bengaluru has the highest saved Fresher Opportunity Index score | 56.5/100; no city reaches 70 | FOI weights are analyst-selected priorities, not learned values. |

## Fresher Opportunity Index

The existing FOI combines fresher ratio (40%), salary competitiveness (30%), market depth (20%), and work flexibility (10%). City scores and posting counts are in [`city_foi_scores.csv`](outputs/tables/city_foi_scores.csv). The weights are selected priorities, not an objective or learned score.

## Salary model

The model predicts annual salary in LPA from role, experience, city, work mode, and indicators for the 30 most frequent recognized skills. It compares a role-median baseline, Ridge regression, and a small tuned Random Forest. Feature selection and rare-city grouping are learned from the training split only. The test metrics are saved in [`salary_model_metrics.csv`](outputs/tables/salary_model_metrics.csv); train/test scores and their gap are in [`salary_model_diagnostics.csv`](outputs/tables/salary_model_diagnostics.csv). The updated model's feature permutation importance is in `outputs/charts/H2_salary_feature_importance.png`; the previous chart remains unchanged.

| Model | Test MAE (LPA) | Test RMSE (LPA) | Test R² |
|---|---:|---:|---:|
| Role median baseline | 6.279 | 9.313 | 0.080 |
| Ridge regression | 4.373 | 7.184 | 0.453 |
| Random forest | 3.823 | 6.369 | 0.570 |

This model estimates posted salary ranges, not actual employee pay. Salary is disclosed selectively.

## Resume matcher

The matcher combines TF-IDF cosine similarity and skill Jaccard overlap with weights read from named code constants (0.6 and 0.4). It returns up to ten postings and skills absent from the resume that appear in at least 30% of those matches. The results are keyword-based suggestions, not a hiring decision.

## Streamlit app

The app includes Home, Market Explorer, City Ranking, Salary Predictor, Resume Matcher, and About pages. It reads only the columns it needs from the tracked processed CSV. The pre-trained model is tracked and loaded only when Salary Predictor opens; if the file is missing or unreadable, that page tries a small Random Forest fallback without grid search. The TF-IDF index is built and cached only when Resume Matcher opens.

- Live app Link: <!-- https://job-market-intelligence-and-skill-analysis-4qtlgy4udka8eaoupfc.streamlit.app/
- Dashboard screenshots: <!-- ![alt text](image-3.png) ![alt text](image-4.png)  ![alt text](image-5.png)
- App screenshots: <!-- ![alt text](image-1.png) add app screenshots --> ![alt text](image-2.png)

## Run locally on Windows

Use Python 3.11 or another version supported by the pinned packages. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m scripts.salary_model
streamlit run app/app.py
python -m pytest -q
```

The pre-trained model is included. The explicit training command regenerates it and writes updated evaluation files.

To fill the manual skill-extraction validation template, enter canonical skill labels in `data/external/skill_validation_template.csv`, then run:

```powershell
python -m scripts.evaluate_skills
```

## Deploy on Streamlit Community Cloud

Create a Streamlit app with:

- Repository: `Annusharma30/Job-Market-Intelligence-and-Skill-Analysis`
- Branch: `main`
- Main file path: `app/app.py`

The processed CSV and pre-trained model are tracked, and pinned requirements are included. The model loads lazily on the Salary Predictor page.

## Project structure

```text
.github/workflows/   GitHub Actions test workflow
.streamlit/          Streamlit theme settings
app/                 Streamlit application
data/external/       Fictional resumes and skill-label template
data/processed/      Cleaned datasets and analysis exports
data/raw/            Local source data; ignored by Git
docs/                Decisions, verification, interview notes, data dictionary
models/              Tracked pre-trained salary model
notebooks/           Original analysis notebooks
outputs/charts/      Existing charts and generated model importance chart
outputs/reports/     Existing analysis reports
outputs/tables/      FOI, project findings, salary metrics, and validation metrics
powerbi/             Power BI dashboard
scripts/             Loader, skills, salary model, matcher, and metric scripts
tests/               Small pytest checks
```

## Limitations

- This is a scraped snapshot, not a complete or continuously updated labor-market census.
- Salary is disclosed selectively and represents posted ranges, not verified offers or actual pay.
- Skill extraction uses a finite dictionary and can miss synonyms, context, and unfamiliar tools.
- The tech classifier and FOI inherit the original analysis' rules and assumptions.
- TF-IDF measures word overlap and does not assess candidate quality or equivalent experience.
- The salary model needs later-period or external data validation before use in decisions.

## Future work

Hand-label a skill validation sample, validate the role classifier, test against later postings, review FOI weights with users, and improve skill aliases based on observed errors.

## Author

Annu Sharma — BSc Data Science, Asansol Engineering College. Interested in data analytics, business analysis, and AI. [GitHub](https://github.com/Annusharma30)
