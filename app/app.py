"""Simple Streamlit pages for exploring job demand and model outputs."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.data_loader import load_jobs
from scripts.matcher import match_jobs
from scripts.salary_model import predict_salary
from scripts.skills import extract_skills


@st.cache_data
def get_jobs():
    """Load the processed postings once per app session."""
    return load_jobs()


def show_market(jobs):
    """Render city, role, and experience filters with simple charts."""
    st.header("Market Explorer")
    cities = sorted(jobs["primary_city"].dropna().unique())
    roles = sorted(jobs["role_category"].dropna().unique())
    city = st.selectbox("City", ["All"] + cities)
    role = st.selectbox("Role", ["All"] + roles)
    band = st.selectbox("Experience band", ["All", "0–2 years", "3–5 years", "6+ years"])
    data = jobs.copy()
    if city != "All": data = data[data["primary_city"] == city]
    if role != "All": data = data[data["role_category"] == role]
    exp = pd.to_numeric(data["minimumExperience"], errors="coerce")
    if band == "0–2 years": data = data[exp <= 2]
    elif band == "3–5 years": data = data[exp.between(3, 5)]
    elif band == "6+ years": data = data[exp >= 6]
    counts = {}
    for text in data["tagsAndSkills"].fillna(""):
        for skill in extract_skills(text): counts[skill] = counts.get(skill, 0) + 1
    left, right = st.columns(2)
    with left:
        st.subheader("Most mentioned skills")
        if counts: st.bar_chart(pd.Series(counts).sort_values(ascending=False).head(10))
        else: st.info("No recognized skills in this selection.")
    with right:
        st.subheader("Disclosed salary distribution (LPA)")
        salaries = pd.to_numeric(data["salary_lpa"], errors="coerce")
        salaries = salaries[salaries > 0]
        if not salaries.empty: st.bar_chart(salaries.value_counts(bins=20).sort_index())
        else: st.info("No disclosed salaries in this selection.")


def show_city_ranking():
    """Display saved FOI city scores and explain the existing weights."""
    st.header("City Ranking")
    st.write("FOI = 40% fresher ratio + 30% salary competitiveness + 20% market depth + 10% work flexibility. Component normalization is the method documented in the original analysis.")
    path = PROJECT_ROOT / "outputs" / "tables" / "city_foi_scores.csv"
    if not path.exists(): st.error("FOI results are missing. Run the analysis notebooks first."); return
    foi = pd.read_csv(path).sort_values("FOI_score", ascending=False)
    st.dataframe(foi, use_container_width=True)
    st.bar_chart(foi.set_index("city")["FOI_score"].head(15))


def show_predictor(jobs):
    """Collect a simple profile and show the trained model estimate."""
    st.header("Salary Predictor")
    model_path = PROJECT_ROOT / "models" / "salary_model.joblib"
    if not model_path.exists(): st.info("Train the model first with `python -m scripts.salary_model`."); return
    roles = sorted(jobs["role_category"].dropna().unique())
    cities = sorted(jobs["primary_city"].dropna().unique())
    with st.form("salary_form"):
        role = st.selectbox("Role", roles)
        experience = st.number_input("Experience (years)", min_value=0.0, max_value=40.0, value=1.0)
        city = st.selectbox("City", cities)
        skills_text = st.text_input("Skills, separated by commas", "Python, SQL")
        submitted = st.form_submit_button("Estimate salary")
    if submitted:
        prediction = predict_salary(model_path, role, experience, city, extract_skills(skills_text))
        st.metric("Estimated annual salary", f"₹{prediction:.2f} LPA")
        st.caption("This is a model estimate from posted salary ranges, not a promise of actual pay.")


def show_matcher(jobs):
    """Match pasted resume text and explain the likely skill gaps."""
    st.header("Resume Matcher")
    resume = st.text_area("Paste resume text", height=220)
    if st.button("Find matching jobs") and resume.strip():
        matches, missing = match_jobs(resume, jobs, top_n=10)
        show_columns = [col for col in ("title", "role_category", "primary_city", "match_score") if col in matches]
        st.dataframe(matches[show_columns], use_container_width=True)
        st.write("Missing skills seen in at least 30% of these jobs:", ", ".join(missing) if missing else "None identified")


def main():
    """Start the four-page app and show friendly file errors."""
    st.set_page_config(page_title="Job Market Intelligence", layout="wide")
    st.title("India Job Market Intelligence")
    try: jobs = get_jobs()
    except FileNotFoundError as error: st.error(f"Job data is unavailable: {error}"); st.stop()
    page = st.sidebar.radio("Page", ["Market Explorer", "City Ranking", "Salary Predictor", "Resume Matcher"])
    if page == "Market Explorer": show_market(jobs)
    elif page == "City Ranking": show_city_ranking()
    elif page == "Salary Predictor": show_predictor(jobs)
    else: show_matcher(jobs)


if __name__ == "__main__":
    main()
