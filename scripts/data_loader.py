"""Load and lightly normalize the project's processed job data."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed" / "tech_jobs_cleaned.csv"
APP_COLUMNS = [
    "title", "companyName", "tagsAndSkills", "jobDescription", "skills_list",
    "role_category", "primary_city", "work_mode", "minimumExperience",
    "maximumExperience", "salary_lpa",
]


def load_jobs(path=PROCESSED_CSV, usecols=None):
    """Load the cleaned tech postings, optionally reading only selected columns."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Processed jobs CSV not found: {file_path}")
    return pd.read_csv(file_path, usecols=usecols, low_memory=False)
