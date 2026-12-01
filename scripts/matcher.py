"""Match resume text to jobs using TF-IDF similarity and skill overlap."""

from collections import Counter
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scripts.skills import SKILL_PATTERNS, extract_skills

TFIDF_WEIGHT = 0.6
SKILL_WEIGHT = 0.4


def _job_skill_sets(jobs):
    """Find tagged skills across all jobs with vectorized regular expressions."""
    tags = jobs.get("tagsAndSkills", pd.Series("", index=jobs.index)).fillna("").astype(str)
    titles = jobs.get("title", pd.Series("", index=jobs.index)).fillna("").astype(str)
    text = tags + " " + titles
    found_by_job = [set() for _ in range(len(jobs))]
    for skill, patterns in SKILL_PATTERNS.items():
        combined = re.compile("|".join(f"(?:{pattern.pattern})" for pattern in patterns), flags=re.IGNORECASE)
        positions = text.str.contains(combined, na=False).to_numpy().nonzero()[0]
        for position in positions:
            found_by_job[position].add(skill)
    return found_by_job


def build_matcher_index(jobs, max_features=20000, description_chars=750):
    """Build and return a reusable TF-IDF matrix and job skill lists."""
    if jobs.empty:
        return {"vectorizer": None, "matrix": None, "job_skill_sets": []}
    title = jobs.get("title", pd.Series("", index=jobs.index)).fillna("").astype(str)
    skills = jobs.get("tagsAndSkills", pd.Series("", index=jobs.index)).fillna("").astype(str)
    # A short description excerpt keeps the sparse index fast without dropping description text.
    desc = jobs.get("jobDescription", pd.Series("", index=jobs.index)).fillna("").astype(str).str.slice(0, description_chars)
    corpus = (title + " " + skills + " " + desc).tolist()
    # Small fake or filtered tables keep single-document words so the vocabulary stays nonempty.
    minimum_documents = 2 if len(corpus) >= 10 else 1
    vectorizer = TfidfVectorizer(stop_words="english", max_features=max_features, min_df=minimum_documents, dtype=np.float32)
    matrix = vectorizer.fit_transform(corpus)
    # Tagged skills avoid a second slow scan of all description prose.
    job_skill_sets = _job_skill_sets(jobs)
    return {"vectorizer": vectorizer, "matrix": matrix, "job_skill_sets": job_skill_sets}


def match_jobs(resume_text, jobs, top_n=10, matcher_index=None):
    """Return the best matching rows and skills common among those matches."""
    if jobs.empty:
        return jobs.copy(), []
    index = matcher_index or build_matcher_index(jobs)
    if index["matrix"] is None:
        return jobs.iloc[0:0].copy(), []
    resume_vector = index["vectorizer"].transform([str(resume_text)])
    text_scores = cosine_similarity(resume_vector, index["matrix"]).ravel()
    resume_skills = set(extract_skills(resume_text))
    job_skill_sets = index["job_skill_sets"]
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
