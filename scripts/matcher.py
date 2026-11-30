"""Match resume text to jobs using TF-IDF similarity and skill overlap."""

from collections import Counter
import ast
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scripts.skills import extract_skills

TFIDF_WEIGHT = 0.6
SKILL_WEIGHT = 0.4


def _job_skills(row):
    """Combine declared job skills and skills found in its text."""
    raw = row.get("skills_list", "")
    try:
        declared = ast.literal_eval(raw) if isinstance(raw, str) else (raw or [])
    except (ValueError, SyntaxError):
        declared = [part.strip() for part in str(raw).split(",")]
    text = " ".join(str(row.get(col, "")) for col in ("tagsAndSkills", "jobDescription", "title"))
    return set(extract_skills(" ".join(map(str, declared)) + " " + text))


def match_jobs(resume_text, jobs, top_n=10):
    """Return the best matching rows and skills common among those matches."""
    if jobs.empty:
        return jobs.copy(), []
    title = jobs.get("title", pd.Series("", index=jobs.index)).fillna("").astype(str)
    skills = jobs.get("tagsAndSkills", pd.Series("", index=jobs.index)).fillna("").astype(str)
    desc = jobs.get("jobDescription", pd.Series("", index=jobs.index)).fillna("").astype(str)
    corpus = (title + " " + skills + " " + desc).tolist()
    vectorizer = TfidfVectorizer(stop_words="english", max_features=30000)
    matrix = vectorizer.fit_transform(corpus + [str(resume_text)])
    text_scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    resume_skills = set(extract_skills(resume_text))
    job_skill_sets = [_job_skills(row) for _, row in jobs.iterrows()]
    overlap_scores = [len(resume_skills & found) / len(resume_skills | found) if resume_skills | found else 0.0 for found in job_skill_sets]
    result = jobs.copy()
    result["tfidf_similarity"] = text_scores
    result["skill_overlap"] = overlap_scores
    result["match_score"] = TFIDF_WEIGHT * text_scores + SKILL_WEIGHT * np.asarray(overlap_scores)
    result = result.sort_values("match_score", ascending=False).head(top_n).copy()
    common_cutoff = max(1, int(np.ceil(0.30 * len(result))))
    selected_positions = {position: set_skills for position, set_skills in enumerate(job_skill_sets) if jobs.index[position] in result.index}
    counts = Counter(skill for skills_found in selected_positions.values() for skill in skills_found if skill not in resume_skills)
    missing = sorted(skill for skill, count in counts.items() if count >= common_cutoff)
    return result, missing
