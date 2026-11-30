# Processed data dictionary

Primary file: `data/processed/tech_jobs_cleaned.csv` (one row per classified technology posting). The list below documents fields used by the project; the file also preserves the source data's remaining columns.

| Column | Meaning |
|---|---|
| `jobId` | Posting identifier from the source dataset |
| `title` | Job title as posted |
| `companyName` | Employer name |
| `tagsAndSkills` | Skills text supplied with the posting |
| `skills_list` | Parsed list of skills from the posting |
| `jobDescription` | Job description text |
| `experience` | Original experience range text |
| `minimumExperience` | Lower end of experience range, in years |
| `maximumExperience` | Upper end of experience range, in years |
| `role_category` | Notebook-assigned job role group |
| `primary_city` | Normalized primary city for the posting |
| `location` | Original location text |
| `work_mode` | Onsite, hybrid, remote, or source-derived value |
| `salary` | Original salary text, including disclosure status |
| `minimumSalary` | Parsed lower salary bound in INR before annual LPA conversion |
| `maximumSalary` | Parsed upper salary bound in INR before annual LPA conversion |
| `salary_midpoint` | Midpoint of parsed salary bounds in INR |
| `salary_lpa` | Annual salary midpoint in lakh rupees; 0 or missing indicates undisclosed/unusable |
| `fresher_eligible` | Notebook-derived indicator based on minimum experience up to two years |
| `is_tech_role` | Notebook's tech-role classification flag |
| `city_tier_group` | City grouping used in analysis |
| `metro_region` | Normalized metropolitan region |
| `currency` | Source currency value |
| `jobUploaded` | Source posting age/date text |
| `companyId` | Source company identifier |
| `ReviewsCount` | Company review count when available |
| `AggregateRating` | Company rating when available |
| `has_company_rating` | Whether a company rating is recorded |
