# India Job Market Intelligence and Skill Analysis

An analysis of Naukri.com postings that turns job descriptions into skill, salary, city, and fresher-opportunity signals, with a simple salary estimator and resume matcher.

## Problem statement

Job seekers and hiring teams need a clearer view of which skills appear in tech postings, how posted salary varies by role and city, and where entry-level openings are concentrated. This project explores those questions with cleaned job-posting data.

## Dataset

The source is the Naukri.com India Job Market 2025–26 dataset. The repository includes the processed tech-only file `data/processed/tech_jobs_cleaned.csv`. It contains **32,438 technology postings** from a source dataset of 97,929 postings. The cleaning notebooks and `docs/data_dictionary.md` describe the fields. Posted salary is disclosed for only a subset and represents a posted range, not verified pay.

## Key findings

These are the original analysis findings; interpretation depends on the underlying scrape and filtering choices.

| # | Finding | Reported result | Caveat |
|---|---|---|---|
| 1 | Python leads technology skill demand | 15.3% of postings | Based on the project's skill extraction and tech-posting subset. |
| 2 | About one in five tech roles is fresher-eligible | 20.21% (6,556 postings) | Eligibility is derived from the listed minimum experience. |
| 3 | Hyderabad and Bengaluru salaries were statistically similar | Mann–Whitney p = 0.474 | A non-significant test does not prove equal salary distributions. |
| 4 | Senior tech roles pay more than junior roles | ₹25 vs ₹5.9 LPA; 4.2× | Group definitions and disclosed-salary selection affect this comparison. |
| 5 | Generative AI has the highest reported skill salary premium | +150% above median | Small sample; not a causal estimate. |
| 6 | Accenture is the largest fresher employer in the sample | 1,088 fresher postings | Counts reflect this dataset and scrape period. |
| 7 | Weekend posting counts are far lower | 157 vs 5,712 on the peak day | Likely reflects scraping dates and coverage, not a reliable weekly hiring pattern. |
| 8 | Spring Boot + Microservices is the strongest reported skill pair | Jaccard 0.41 | Co-occurrence does not establish a required bundle. |
| 9 | Skill count had no significant salary correlation | r = 0.020, p = 0.109 | Correlation does not imply no relationship in every role or subgroup. |
| 10 | No city reached the analysis' top-tier FOI score | Bengaluru highest at 56.5/100 | FOI weights are analyst-selected; small city samples are less stable. |

## Fresher Opportunity Index

The existing FOI combines the fresher ratio (40%), salary competitiveness (30%), market depth (20%), and work flexibility (10%). The `outputs/tables/city_foi_scores.csv` file contains the city scores. The weights are chosen priorities, not an objective or learned score.

## Salary model

The model predicts annual LPA from role, experience, city, work mode, and the 30 most common recognized skills. It compares a role-median baseline, Ridge regression, and a small tuned Random Forest. Metrics are generated on a fixed held-out split and saved to `outputs/tables/salary_model_metrics.csv`; if absent, **to be filled after running**. Feature permutation importance is saved to `outputs/charts/H1_salary_feature_importance.png`.

This model learns from disclosed posted salary ranges, not actual employee pay. Disclosed postings may not represent all jobs.

Latest run on the fixed test split (LPA for MAE/RMSE):

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Role median baseline | 6.279 | 9.313 | 0.080 |
| Ridge regression | 4.368 | 7.158 | 0.457 |
| Random forest | 3.825 | 6.370 | 0.570 |

The full-precision computed values are in `outputs/tables/salary_model_metrics.csv`.

## Resume matcher

The matcher combines TF-IDF cosine similarity (0.6) and skill Jaccard overlap (0.4), then shows up to ten postings and skills missing from the resume that appear in at least 30% of the matches. These weights are transparent design choices, not learned preferences.

## Streamlit app

Run `streamlit run app/app.py` for Market Explorer, City Ranking, Salary Predictor, and Resume Matcher pages. Live app: **[add deployed app link]**. Dashboard screenshots: **[add screenshots here]**.

## How to run

Install the pinned libraries:

```bash
python -m pip install -r requirements.txt
```

The cleaned tech data is included, so model training can run directly:

```bash
python -m scripts.salary_model
```

Run the notebooks in order with Jupyter if you want to reproduce upstream cleaning and analyses. Their raw input is expected at `data/raw/indian-job-market-dataset-2025.csv`.

Launch the app and run the small tests:

```bash
streamlit run app/app.py
pytest -q
```

The skill validation CSV is a blank hand-labeling template. Fill its `my_labels` column with comma-separated canonical skill names, then run:

```bash
python -m scripts.evaluate_skills
```

## Project structure

```text
app/                 Streamlit application
data/external/       Fictional resumes and skill-label template
data/processed/      Cleaned datasets and analysis exports
data/raw/            Local source CSV (ignored by Git)
docs/                Decisions, methodology, interview notes, dictionary
models/              Trained salary model artifact (generated)
notebooks/           Original five analysis notebooks (unchanged)
outputs/charts/      Existing charts and model feature importance
outputs/reports/     Existing analysis reports
outputs/tables/      Existing FOI and generated model/validation metrics
powerbi/             Power BI dashboard
scripts/             Shared loader, skills, salary, and matcher code
tests/               Fast tests for the shared functions
```

## Limitations

- This is a scraped snapshot, not a complete or continuously updated labor-market census.
- Salary is disclosed selectively and is a posted range, not a verified offer or actual pay.
- Skill extraction uses a finite dictionary and can miss synonyms, context, and unfamiliar tools.
- The tech classifier and FOI inherit the original analysis' rules and assumptions.
- TF-IDF measures word overlap and does not assess candidate quality or equivalent experience.
- The salary model needs later-period or external data validation before it is used for decisions.

## Future work

Hand-label a skill validation sample, validate the role classifier, test against later postings, review FOI weights with users, and improve skill aliases based on real errors.

## Author

Annu Sharma — BSc Data Science, Asansol Engineering College. Interested in data analytics, business analysis, and AI.
