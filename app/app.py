"""Streamlit pages for exploring the India tech job market."""

import ast
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.data_loader import APP_COLUMNS, load_jobs
from scripts.skills import extract_skills


@st.cache_data
def get_jobs():
    """Load only app columns and compact repeated labels into categories."""
    jobs = load_jobs(usecols=APP_COLUMNS)
    memory_before = int(jobs.memory_usage(deep=True).sum())
    for column in ("companyName", "role_category", "primary_city", "work_mode"):
        if column in jobs:
            jobs[column] = jobs[column].astype("category")
    memory_after = int(jobs.memory_usage(deep=True).sum())
    print(
        f"[app] data loaded rows={len(jobs):,} "
        f"memory_before={memory_before / 1024**2:.2f} MB "
        f"memory_after={memory_after / 1024**2:.2f} MB",
        flush=True,
    )
    return jobs


def _skill_values(value):
    """Read a list of skill names stored in the processed CSV."""
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, list):
            return [str(skill).strip() for skill in parsed if str(skill).strip()]
    except (ValueError, SyntaxError):
        pass
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _headline_metrics(jobs):
    """Calculate the four home page counts from the loaded postings."""
    unique_skills = {
        skill.casefold()
        for value in jobs.get("skills_list", pd.Series("", index=jobs.index))
        for skill in _skill_values(value)
    }
    return {
        "Tech postings": len(jobs),
        "Unique skills": len(unique_skills),
        "Cities": jobs.get("primary_city", pd.Series(dtype=str)).nunique(),
        "Companies": jobs.get("companyName", pd.Series(dtype=str)).nunique(),
    }


@st.cache_resource
def get_salary_model(_jobs):
    """Load the saved salary model or fit a small fallback only when needed."""
    import joblib

    model_path = PROJECT_ROOT / "models" / "salary_model.joblib"
    try:
        model = joblib.load(model_path)
        file_size = model_path.stat().st_size
        print(f"[app] salary model loaded size={file_size / 1024**2:.2f} MB", flush=True)
        return model
    except Exception as load_error:
        print(f"[app] saved salary model unavailable ({type(load_error).__name__}); trying lightweight fallback", flush=True)
        try:
            from scripts.salary_model import train_lightweight_salary_model

            model = train_lightweight_salary_model(_jobs)
            print("[app] lightweight salary fallback trained", flush=True)
            return model
        except Exception as fallback_error:
            raise RuntimeError(
                "The saved salary model could not be loaded and the lightweight fallback failed. "
                f"Saved model: {load_error}; fallback: {fallback_error}"
            ) from fallback_error


@st.cache_resource
def get_matcher_index(_jobs):
    """Build and cache the capped TF-IDF index when the matcher page opens."""
    import time
    from scripts.matcher import build_matcher_index

    start_time = time.perf_counter()
    index = build_matcher_index(_jobs, max_features=20000)
    print(f"[app] resume matcher index ready seconds={time.perf_counter() - start_time:.1f}", flush=True)
    return index


def _show_home(jobs):
    """Show the project overview and data-derived headline counts."""
    st.header("India Job Market Intelligence")
    st.write(
        "Job seekers and hiring teams need a clearer view of which skills appear in technology postings, "
        "how posted salary varies by role and city, and where entry-level opportunities are concentrated. "
        "This project analyzes cleaned Naukri.com postings and provides a salary estimate and resume-to-job matches."
    )
    metrics = _headline_metrics(jobs)
    columns = st.columns(4)
    for column, (label, value) in zip(columns, metrics.items()):
        column.metric(label, f"{value:,}")
    st.subheader("How to use this app")
    st.markdown(
        "1. Explore postings by city, role, and experience.\n"
        "2. Compare city scores using the existing Fresher Opportunity Index.\n"
        "3. Estimate a posted salary range from a role profile.\n"
        "4. Paste a resume or load a fictional sample to find related postings and skill gaps."
    )


def _show_market(jobs):
    """Filter postings, summarize skills and salaries, and show up to 50 rows."""
    st.header("Market Explorer")
    cities = sorted(jobs["primary_city"].dropna().astype(str).unique())
    roles = sorted(jobs["role_category"].dropna().astype(str).unique())
    city = st.selectbox("City", ["All"] + cities)
    role = st.selectbox("Role", ["All"] + roles)
    band = st.selectbox("Experience band", ["All", "0–2 years", "3–5 years", "6+ years"])
    data = jobs.copy()
    if city != "All":
        data = data[data["primary_city"] == city]
    if role != "All":
        data = data[data["role_category"] == role]
    experience = pd.to_numeric(data["minimumExperience"], errors="coerce")
    if band == "0–2 years":
        data = data[experience <= 2]
    elif band == "3–5 years":
        data = data[experience.between(3, 5)]
    elif band == "6+ years":
        data = data[experience >= 6]
    st.write(f"{len(data):,} postings match these filters.")
    if data.empty:
        st.info("No postings match this selection. Try a different city, role, or experience band.")
        return
    skill_counts = {}
    for text in data["tagsAndSkills"].fillna(""):
        for skill in extract_skills(text):
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
    left, right = st.columns(2)
    with left:
        st.subheader("Top recognized skills")
        if skill_counts:
            st.bar_chart(pd.Series(skill_counts).sort_values(ascending=False).head(15))
        else:
            st.info("No skills from the app dictionary were found in these postings.")
    with right:
        st.subheader("Disclosed salary distribution (LPA)")
        salaries = pd.to_numeric(data["salary_lpa"], errors="coerce")
        salaries = salaries[salaries > 0]
        if not salaries.empty:
            salary_bands = salaries.value_counts(bins=20).sort_index()
            salary_bands.index = salary_bands.index.astype(str)
            st.bar_chart(salary_bands)
        else:
            st.info("These postings have no disclosed salary values.")
    st.subheader("Filtered postings")
    columns = [name for name in ("title", "companyName", "role_category", "primary_city", "work_mode", "minimumExperience", "salary_lpa") if name in data]
    st.dataframe(data[columns].head(50), use_container_width=True)


def _show_city_ranking():
    """Display FOI results, formula weights, and small-sample notes."""
    st.header("City Ranking")
    st.write(
        "FOI = 40% fresher ratio + 30% salary competitiveness + 20% market depth + "
        "10% work flexibility. The components use the normalization described in the original analysis; "
        "the weights are analyst-selected priorities."
    )
    path = PROJECT_ROOT / "outputs" / "tables" / "city_foi_scores.csv"
    if not path.exists():
        st.error("FOI results are missing. Run the analysis notebooks first.")
        return
    foi = pd.read_csv(path).sort_values("FOI_score", ascending=False)
    if "total_postings" in foi:
        small_sample = pd.to_numeric(foi["total_postings"], errors="coerce") < 100
        foi["sample_note"] = ""
        foi.loc[small_sample, "sample_note"] = "Small sample: fewer than 100 tech postings"
        if small_sample.any():
            st.caption("Cities with fewer than 100 tech postings are marked because their scores use a small sample.")
    st.dataframe(foi, use_container_width=True)
    st.subheader("Highest FOI scores")
    st.bar_chart(foi.set_index("city")["FOI_score"].head(15))


def _salary_test_mae():
    """Read the Random Forest test MAE from the saved model metrics table."""
    path = PROJECT_ROOT / "outputs" / "tables" / "salary_model_metrics.csv"
    if not path.exists():
        return None
    metrics = pd.read_csv(path)
    forest = metrics.loc[metrics["model"] == "Random forest", "MAE"]
    return float(forest.iloc[0]) if not forest.empty else None


def _show_predictor(jobs, model_bundle):
    """Collect a role profile and show the model estimate and test MAE."""
    from scripts.salary_model import predict_salary

    st.header("Salary Predictor")
    st.caption("The model estimates posted salary ranges; postings do not confirm actual pay.")
    roles = sorted(jobs["role_category"].dropna().astype(str).unique())
    cities = sorted(jobs["primary_city"].dropna().astype(str).unique())
    with st.form("salary_form"):
        role = st.selectbox("Role", roles)
        experience = st.number_input("Experience (years)", min_value=0.0, max_value=40.0, value=1.0)
        city = st.selectbox("City", cities)
        work_mode = st.selectbox("Work mode", ["Unknown", "Onsite", "Hybrid", "Remote"])
        skills_text = st.text_input("Skills, separated by commas", "Python, SQL")
        submitted = st.form_submit_button("Estimate salary")
    if submitted:
        recognized_skills = extract_skills(skills_text)
        estimate = predict_salary(model_bundle, role, experience, city, recognized_skills, work_mode)
        st.metric("Estimated annual salary", f"₹{estimate:.2f} LPA")
        test_mae = _salary_test_mae()
        if test_mae is not None:
            st.caption(f"Approximate error reference: ±₹{test_mae:.2f} LPA held-out MAE. This is an average error, not an individual prediction interval.")
        if recognized_skills:
            st.write("Recognized skills:", ", ".join(recognized_skills))
        else:
            st.info("No skills from the app dictionary were recognized; the estimate uses the other inputs.")
        st.warning("Salary values are posted ranges, not verified actual pay. Treat this result as an estimate.")


def _show_matcher(jobs):
    """Load sample resumes, show recognized skills, and rank job postings."""
    st.header("Resume Matcher")
    try:
        with st.spinner("Preparing resume matcher..."):
            matcher_index = get_matcher_index(jobs)
    except Exception as error:
        st.error(f"Resume Matcher could not prepare its text index: {error}")
        return
    data_folder = PROJECT_ROOT / "data" / "external"
    sample_files = {
        "Fresher data analyst": data_folder / "resume_fresher_data_analyst.txt",
        "Backend developer": data_folder / "resume_backend_developer.txt",
    }
    left, right = st.columns(2)
    for column, (label, path) in zip((left, right), sample_files.items()):
        if column.button(f"Load {label} sample"):
            if path.exists():
                st.session_state["resume_text"] = path.read_text(encoding="utf-8")
            else:
                st.error(f"Sample resume is missing: {path.name}")
    resume = st.text_area("Paste or edit resume text", key="resume_text", height=220)
    if st.button("Find matching jobs"):
        if not resume.strip():
            st.info("Paste resume text or load a sample resume first.")
            return
        found_skills = extract_skills(resume)
        st.write("Skills found:", ", ".join(found_skills) if found_skills else "No dictionary skills recognized")
        from scripts.matcher import match_jobs

        matches, missing = match_jobs(resume, jobs, top_n=10, matcher_index=matcher_index)
        if matches.empty:
            st.info("No job postings were available to compare.")
            return
        columns = [name for name in ("title", "role_category", "primary_city", "match_score") if name in matches]
        st.subheader("Top matching postings")
        st.dataframe(matches[columns], use_container_width=True)
        st.write("Missing skills found in at least 30% of matches:", ", ".join(missing) if missing else "None identified")
    st.caption("This matcher uses TF-IDF keyword similarity and a skill-overlap score; it does not understand meaning or assess candidate quality.")


def _show_about():
    """Describe the data source, project limitations, and author."""
    st.header("About")
    st.write("Dataset source: [Naukri.com India Job Market 2025–26 on Kaggle](https://www.kaggle.com/datasets/shivamshrivastava21/indian-job-market-dataset-2025-2026).")
    st.write("The data is a scraped snapshot. Salary is disclosed selectively and describes posted ranges, not verified pay. Skill extraction uses a finite dictionary, the role classifier inherits the notebook's keyword rules, and TF-IDF compares words rather than meaning. FOI weights are analyst-selected, and model estimates need validation on later or external data.")
    st.write("Author: Annu Sharma — [GitHub](https://github.com/Annusharma30).")


def main():
    """Load app data and show a selected page with friendly setup errors."""
    print("[app] start", flush=True)
    st.set_page_config(page_title="India Job Market Intelligence", layout="wide")
    st.title("India Job Market Intelligence")
    try:
        jobs = get_jobs()
    except FileNotFoundError as error:
        st.error(f"Processed job data is unavailable: {error}")
        st.stop()
    st.sidebar.caption("A page's first visit may take a few seconds while its data, text index, or model loads.")
    page = st.sidebar.radio("Page", ["Home", "Market Explorer", "City Ranking", "Salary Predictor", "Resume Matcher", "About"])
    if page == "Home":
        _show_home(jobs)
    elif page == "Market Explorer":
        _show_market(jobs)
    elif page == "City Ranking":
        _show_city_ranking()
    elif page == "Salary Predictor":
        try:
            with st.spinner("Loading salary model..."):
                salary_model = get_salary_model(jobs)
            _show_predictor(jobs, salary_model)
        except Exception as error:
            st.error(f"Salary Predictor could not load a model or train its lightweight fallback: {error}")
    elif page == "Resume Matcher":
        _show_matcher(jobs)
    else:
        _show_about()


if __name__ == "__main__":
    main()
