"""Evaluate extracted skills against a hand-labeled validation CSV."""

import ast
from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
from scripts.data_loader import PROJECT_ROOT
from scripts.skills import extract_skills

VALIDATION_FILE = PROJECT_ROOT / "data" / "external" / "skill_validation_template.csv"


def evaluate_skills(path=VALIDATION_FILE):
    """Compute micro precision, recall, and F1 from filled-in skill labels."""
    frame = pd.read_csv(path)
    labels = frame["my_labels"].fillna("").astype(str).str.strip()
    if labels.eq("").all():
        raise ValueError("my_labels is empty. Fill the my_labels column by hand, then run this command again.")
    truth, predicted = [], []
    for _, row in frame.loc[labels.ne("")].iterrows():
        true_skills = ast.literal_eval(row["my_labels"]) if str(row["my_labels"]).lstrip().startswith("[") else [part.strip() for part in str(row["my_labels"]).split(",")]
        guessed = ast.literal_eval(row["extracted_skills"])
        universe = set(true_skills) | set(guessed)
        truth.extend(int(skill in true_skills) for skill in universe)
        predicted.extend(int(skill in guessed) for skill in universe)
    result = pd.DataFrame([{"precision": precision_score(truth, predicted, zero_division=0), "recall": recall_score(truth, predicted, zero_division=0), "F1": f1_score(truth, predicted, zero_division=0)}])
    output = PROJECT_ROOT / "outputs" / "tables" / "skill_extraction_metrics.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result


if __name__ == "__main__":
    try:
        print(evaluate_skills().to_string(index=False))
    except ValueError as error:
        raise SystemExit(str(error)) from error
