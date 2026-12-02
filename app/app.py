"""Streamlit pages for exploring the India tech job market."""

import ast
from html import escape
import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(APP_DIR))
from scripts.data_loader import APP_COLUMNS, load_jobs
from scripts.skills import extract_skills
from styles import inject_css, render_badge, render_skill_chips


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
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, list):
            return [
                str(skill).strip()
                for skill in parsed
                if skill is not None and not (isinstance(skill, float) and pd.isna(skill)) and str(skill).strip()
            ]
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
    # WHY: this file is already tech-only; counting rows avoids fragile boolean filters.
    return {
        "Tech postings": len(jobs),
        "Unique skills": len(unique_skills),
        "Cities": jobs.get("primary_city", pd.Series(dtype=str)).nunique(),
        "Companies": jobs.get("companyName", pd.Series(dtype=str)).nunique(),
    }


def _filter_jobs(jobs, city="All", role="All", band="All"):
    """Apply the same three Market Explorer filters used by the page."""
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
    return data


def _skill_counts(data):
    """Count postings containing each recognized skill label."""
    counts = {}
    for text in data["tagsAndSkills"].fillna(""):
        for skill in extract_skills(text):
            counts[skill] = counts.get(skill, 0) + 1
    return pd.Series(counts, dtype="int64").sort_values(ascending=False)


def _salary_values(data):
    """Return positive disclosed salary values for the selected postings."""
    salaries = pd.to_numeric(data["salary_lpa"], errors="coerce")
    return salaries[salaries > 0].dropna()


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
    with st.container(border=True):
        st.header("India Job Market Intelligence")
        st.caption("Explore technology roles, salary signals, and city opportunities in one place.")
    metrics = _headline_metrics(jobs)
    columns = st.columns(4)
    for column, (label, value) in zip(columns, metrics.items()):
        if value > 0:
            column.metric(label, f"{value:,}")
        else:
            column.info(f"{label} unavailable in the processed data.")
    st.caption("Skill count uses distinct trimmed labels and does not merge spelling variants or synonyms.")
    st.subheader("What you can do")
    descriptions = [
        ("Explore market", "Filter postings by city, role, and experience, then compare skills and disclosed salary."),
        ("Predict salary", "Estimate a posted salary range from a role profile and recognized skills."),
        ("Match resume", "Compare resume wording with relevant postings and review common skill gaps."),
    ]
    columns = st.columns(3)
    for column, (title, description) in zip(columns, descriptions):
        with column:
            with st.container(border=True):
                st.subheader(title)
                st.write(description)


def _show_market(jobs):
    """Filter postings, summarize skills and salaries, and show up to 50 rows."""
    st.header("Market Explorer")
    st.caption("Filter the technology postings and compare skills, salary, and job details.")
    cities = sorted(jobs["primary_city"].dropna().astype(str).unique())
    roles = sorted(jobs["role_category"].dropna().astype(str).unique())
    with st.container(border=True):
        city_column, role_column, band_column = st.columns(3)
        city = city_column.selectbox("City", ["All"] + cities)
        role = role_column.selectbox("Role", ["All"] + roles)
        band = band_column.selectbox("Experience band", ["All", "0–2 years", "3–5 years", "6+ years"])
    data = _filter_jobs(jobs, city, role, band)
    if data.empty:
        st.info("No postings match these filters. Try a different city, role, or experience band.")
        return
    render_badge(f"{len(data):,} postings match", kind="good", icon="✓")
    skill_counts = _skill_counts(data)
    skills_tab, salary_tab, postings_tab = st.tabs(["Skills", "Salary", "Postings"])
    with skills_tab:
        st.subheader("Top recognized skills")
        if not skill_counts.empty:
            st.bar_chart(skill_counts.head(15))
        else:
            st.info("No skills from the app dictionary were found in these postings.")
    with salary_tab:
        st.subheader("Disclosed salary distribution (LPA)")
        salaries = _salary_values(data)
        if not salaries.empty:
            salary_bands = salaries.value_counts(bins=20).sort_index()
            salary_bands.index = salary_bands.index.astype(str)
            st.bar_chart(salary_bands)
            median_column, mean_column = st.columns(2)
            median_column.metric("Median disclosed salary", f"₹{salaries.median():.2f} LPA")
            mean_column.metric("Mean disclosed salary", f"₹{salaries.mean():.2f} LPA")
        else:
            st.info("These postings have no disclosed salary values.")
    with postings_tab:
        st.subheader("Filtered postings")
        display_columns = [name for name in ("title", "companyName", "role_category", "primary_city", "work_mode", "minimumExperience", "salary_lpa") if name in data]
        display_data = data[display_columns].head(50).copy()
        st.dataframe(display_data.astype("string").fillna("Not available"), use_container_width=True)


def _show_city_ranking():
    """Display FOI results, formula weights, and small-sample notes."""
    st.header("City Ranking")
    st.caption("Compare the saved Fresher Opportunity Index and review each city's sample size.")
    path = PROJECT_ROOT / "outputs" / "tables" / "city_foi_scores.csv"
    if not path.exists():
        st.error("FOI results are missing. Run the analysis notebooks first.")
        return
    foi = pd.read_csv(path).sort_values("FOI_score", ascending=False)
    foi = foi.dropna(subset=["city", "FOI_score"])
    if foi.empty:
        st.info("City scores are unavailable in the saved results.")
        return
    if "total_postings" in foi:
        small_sample = pd.to_numeric(foi["total_postings"], errors="coerce") < 100
        foi["sample_note"] = ""
        foi.loc[small_sample, "sample_note"] = "Small sample: fewer than 100 tech postings"
        if small_sample.any():
            st.caption("Cities with fewer than 100 tech postings are marked because their scores use a small sample.")
            render_badge("Small sample city scores need caution", kind="caution", icon="⚠")
    st.subheader("Top opportunities")
    top_columns = st.columns(3)
    for rank, (column, (_, city_row)) in enumerate(zip(top_columns, foi.head(3).iterrows()), start=1):
        with column:
            with st.container(border=True):
                st.caption(f"RANK {rank}")
                st.subheader(str(city_row["city"]))
                st.metric("FOI score", f"{float(city_row['FOI_score']):.1f}")
                if "city_median_lpa" in city_row and pd.notna(city_row["city_median_lpa"]):
                    st.caption(f"Median disclosed salary: ₹{float(city_row['city_median_lpa']):.2f} LPA")
                else:
                    st.caption("Median disclosed salary: Not available")
                if "total_postings" in city_row and pd.notna(city_row["total_postings"]) and city_row["total_postings"] < 100:
                    render_badge("Fewer than 100 postings", kind="caution", icon="⚠")
    st.subheader("All city scores")
    display_columns = [name for name in ("city", "FOI_score", "total_postings", "fresher_ratio", "city_median_lpa", "sample_note") if name in foi]
    st.dataframe(foi[display_columns].fillna("Not available"), use_container_width=True)
    st.subheader("Highest FOI scores")
    st.bar_chart(foi.set_index("city")["FOI_score"].head(15))
    with st.expander("How the index is calculated"):
        st.write("FOI = 40% fresher ratio + 30% salary competitiveness + 20% market depth + 10% work flexibility. The components follow the original analysis; these weights are analyst-selected priorities.")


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
    st.caption("Estimate the posted salary range from a role profile; this is not actual pay.")
    render_badge("Posted salary range; not verified actual pay", kind="caution", icon="⚠")
    roles = sorted(jobs["role_category"].dropna().astype(str).unique())
    cities = sorted(jobs["primary_city"].dropna().astype(str).unique())
    with st.container(border=True):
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
        if not math.isfinite(float(estimate)) or estimate <= 0:
            st.info("The model could not produce a valid salary estimate for these inputs.")
            return
        with st.container(border=True):
            st.metric("Estimated annual salary", f"₹{estimate:.2f} LPA")
            test_mae = _salary_test_mae()
            if test_mae is not None:
                st.caption(f"Approximate error reference: ±₹{test_mae:.2f} LPA held-out MAE. This is an average error, not an individual prediction interval.")
            else:
                st.info("The held-out MAE reference is unavailable in the saved model metrics.")
            if recognized_skills:
                st.write("Recognized skills:", ", ".join(recognized_skills))
            else:
                st.info("No skills from the app dictionary were recognized; the estimate uses the other inputs.")
            render_badge("Treat this estimate as a posted range, not actual pay", kind="caution", icon="⚠")


def _show_matcher(jobs):
    """Load sample resumes, show recognized skills, and rank job postings."""
    st.header("Resume Matcher")
    render_badge("Text and skills are compared, not candidate quality", kind="caution", icon="⚠")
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
    with left:
        with st.container(border=True):
            st.subheader("Your resume")
            for label, path in sample_files.items():
                if st.button(f"Load {label} sample"):
                    if path.exists():
                        st.session_state["resume_text"] = path.read_text(encoding="utf-8")
                    else:
                        st.error(f"Sample resume is missing: {path.name}")
            resume = st.text_area("Paste or edit resume text", key="resume_text", height=220)
            submitted = st.button("Find matching jobs")
    with right:
        with st.container(border=True):
            st.subheader("Matching postings")
            if submitted:
                if not resume.strip():
                    st.info("Paste resume text or load a sample resume first.")
                    return
                found_skills = extract_skills(resume)
                st.caption("Skills found in the resume")
                render_skill_chips(found_skills)
                if not found_skills:
                    st.info("No dictionary skills recognized in this resume.")
                from scripts.matcher import match_jobs

                matches, missing = match_jobs(resume, jobs, top_n=10, matcher_index=matcher_index)
                if matches.empty:
                    st.info("No job postings were available to compare.")
                    return
                display_matches = matches[[name for name in ("title", "role_category", "primary_city", "match_score") if name in matches]].copy()
                if "match_score" in display_matches:
                    scores = pd.to_numeric(display_matches.pop("match_score"), errors="coerce")
                    if scores.isna().any() or not scores.between(0, 1).all():
                        st.info("The matcher could not calculate a valid score for these results.")
                        return
                    display_matches["Match score (%)"] = (scores * 100).round(1)
                st.caption("Missing skills found in at least 30% of the top matches")
                render_skill_chips(missing, missing=True)
                if not missing:
                    st.caption("No common missing skills were found.")
                for _, match in display_matches.iterrows():
                    with st.container(border=True):
                        title = match.get("title", "Posting")
                        role = match.get("role_category", "Role not specified")
                        city = match.get("primary_city", "City not specified")
                        score = float(match.get("Match score (%)", 0))
                        st.markdown(f'<div class="airally-match-title">{escape(str(title))}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="airally-match-meta">{escape(str(role))} · {escape(str(city))} · {score:.1f}%</div>', unsafe_allow_html=True)
                        st.progress(score / 100)
            else:
                st.info("Load a sample or paste resume text, then find matching jobs.")
    st.caption("Matching uses TF-IDF keyword similarity and skill overlap; it does not assess meaning or candidate quality.")


def _show_about():
    """Describe the data source, project limitations, and author."""
    st.header("About")
    st.caption("Data source, project scope, and limitations.")
    with st.container(border=True):
        st.write("Dataset source: [Naukri.com India Job Market 2025–26 on Kaggle](https://www.kaggle.com/datasets/shivamshrivastava21/indian-job-market-dataset-2025-2026).")
        st.write("The data is a scraped snapshot. Salary is disclosed selectively and describes posted ranges, not verified pay. Skill extraction uses a finite dictionary, the role classifier inherits the notebook's keyword rules, and TF-IDF compares words rather than meaning. FOI weights are analyst-selected, and model estimates need validation on later or external data.")
        st.write("Author: Annu Sharma — [GitHub](https://github.com/Annusharma30).")


def main():
    """Load app data and show a selected page with friendly setup errors."""
    print("[app] start", flush=True)
    st.set_page_config(page_title="India Job Market Intelligence", layout="wide")
    inject_css()
    try:
        jobs = get_jobs()
    except FileNotFoundError as error:
        st.error(f"Processed job data is unavailable: {error}")
        st.stop()
    if jobs.empty:
        st.error("The processed technology postings file loaded but contains no rows. Check the file before using the app.")
        st.stop()
    st.sidebar.markdown(
        '<div class="airally-brand">India Job Market Intelligence</div>'
        '<div class="airally-tagline">Explore roles, salary signals, and city opportunity.</div>',
        unsafe_allow_html=True,
    )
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
    st.markdown('<div class="airally-footer">Built by Annu Sharma | <a href="https://github.com/Annusharma30">github.com/Annusharma30</a></div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
