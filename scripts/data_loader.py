"""Load and lightly normalize the project's processed job data."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed" / "tech_jobs_cleaned.csv"


def load_jobs(path=PROCESSED_CSV):
    """Load the cleaned tech postings and keep the source column names."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Processed jobs CSV not found: {file_path}")
    return pd.read_csv(file_path, low_memory=False)
