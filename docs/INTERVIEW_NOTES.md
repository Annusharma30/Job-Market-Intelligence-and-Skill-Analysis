# Interview notes

## Data loader and skills

The loader reads the tech-only cleaned CSV created by the cleaning notebook. The skill extractor checks a small dictionary of canonical skills and aliases using case-insensitive word boundaries. It is easy to inspect and avoids substring mistakes, but it cannot recognize a skill whose spelling is missing from the dictionary and it can still interpret context imperfectly.

## Salary model

The target is the posted annual salary midpoint in LPA, and only positive disclosed values are used. Features are role, average experience range, city, work mode, and indicators for the 30 most common recognized skills. A role median is the simple baseline; Ridge is a regularized linear baseline; a small grid tunes a Random Forest. A fixed split holds out data for final comparison. The model predicts posted ranges, not what a person actually earns, and the disclosed subset may be biased.

## Resume matcher

TF-IDF represents title, skills, and description as weighted word counts. Cosine similarity compares that vector with resume text. A Jaccard skill-overlap score adds a transparent skills signal. Final score is 0.6 times text similarity plus 0.4 times skill overlap. It matches words, not meaning, and cannot judge seniority, quality, or equivalent experience.

## Streamlit app and FOI

The app reads the same processed CSV and existing FOI output. It offers filters, charts, one model estimate, and top job matches. FOI combines the analysis' entry-level ratio (40%), salary competitiveness (30%), job-market depth (20%), and flexibility (10%); these are chosen priorities and should be tested with stakeholders rather than presented as objective truth.

## Likely questions

1. **Why use Mann–Whitney U?** It compares two independent groups without requiring normally distributed values. It tests rank distributions, so I would also inspect the shape and sample sizes before interpreting it as a median comparison.
2. **How did you choose FOI weights?** The weights are explicit analyst choices: fresher access gets the largest share, then salary, market depth, and flexibility. They are not learned from labels, so sensitivity analysis and stakeholder feedback would be appropriate next steps.
3. **How do you know the salary model is not overfitting?** The grid search uses five folds within the training split, and the final metrics are measured on a separate held-out test split. A test-set score gap or poor baseline comparison would signal limited generalization; external time-based validation is still needed.
4. **What does TF-IDF miss?** It misses meaning and synonyms, and it can rank literal word overlap above relevant experience. It also relies on the limited skills dictionary for the overlap portion.
5. **Why permutation importance instead of SHAP?** Permutation importance is a compact model-agnostic check: shuffle one held-out feature and measure the score change. It is simpler to explain, though correlated features can share or hide importance.

## Other common questions

- **Why use a median baseline?** Salary values are skewed, and the median is robust to unusually large postings.
- **Why use a log target when needed?** A measured strong right tail can make model fitting dominated by high values; log1p compresses that tail. Predictions are converted back before reporting LPA.
- **What is a limitation of the salary results?** Salaries are posting ranges and disclosure is selective. They are not verified compensation outcomes.
- **Why group rare cities?** A model cannot estimate stable patterns for cities with very few disclosed salaries. The model groups those cities into `Other`.
- **How is matcher missing-skill output defined?** It lists recognized skills absent from the resume and found in at least 30% of the top ten postings. It is a cue for review, not a guaranteed requirement.
