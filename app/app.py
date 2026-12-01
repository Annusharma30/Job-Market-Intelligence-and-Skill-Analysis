"""Streamlit pages for exploring the India tech job market."""

import ast
import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
# Keep sibling UI imports and the repository's shared scripts resolvable when run as a script.
sys.path.insert(0, str(APP_DIR))
sys.path.insert(1, str(PROJECT_ROOT))
from ui import (  # noqa: E402
    PLOTLY_COLORS,
    feature_card,
    hero_banner,
    kpi_card,
    load_styles,
    page_footer,
    result_card,
    skill_chip,
)
from scripts.data_loader import APP_COLUMNS, load_jobs  # noqa: E402
from scripts.skills import extract_skills  # noqa: E402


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


def _plotly_layout(figure, height=390):
    """Apply consistent transparent layout and palette to a Plotly chart."""
    figure.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": PLOTLY_COLORS["muted"], "size": 12},
        margin={"l": 12, "r": 16, "t": 42, "b": 12},
        title_font={"family": "Poppins, sans-serif", "color": PLOTLY_COLORS["indigo"], "size": 17},
        showlegend=False,
    )
    figure.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(100,116,139,.22)")
    figure.update_yaxes(showgrid=False, zeroline=False, linecolor="rgba(100,116,139,.22)")
    return figure


def _show_home(jobs):
    """Show the project overview and data-derived headline counts."""
    metrics = _headline_metrics(jobs)
    badges = [f"{len(jobs):,} technology postings", f"{metrics['Cities']:,} cities represented"]
    hero_banner(
        "India Job Market Intelligence",
        "Explore technology job demand, posted salaries, city opportunity, and resume matches.",
        badges,
    )
    if jobs.empty:
        st.markdown('<div class="muted-note">Job data is empty, so headline metrics are unavailable.</div>', unsafe_allow_html=True)
    else:
        columns = st.columns(4)
        icons = ("▤", "✦", "⌖", "◉")
        for column, (label, value), icon in zip(columns, metrics.items(), icons):
            with column:
                kpi_card(label, value, icon)
    st.subheader("What you can do here")
    card_columns = st.columns(3)
    cards = (
        ("📊", "Explore the market", "Filter postings and compare recognized skills and disclosed salaries."),
        ("🌆", "Compare cities", "Review the established Fresher Opportunity Index and its sample sizes."),
        ("🧭", "Match a resume", "Find related roles and review recognized skill overlap and gaps."),
    )
    for column, card in zip(card_columns, cards):
        with column:
            feature_card(*card)
    st.subheader("How to use this app")
    st.markdown("Choose a page from the sidebar. Market Explorer filters the same postings used for the headline counts; Salary Predictor estimates a posted range from a role profile; Resume Matcher compares the resume with job text and skill tags.")


def _show_market(jobs):
    """Filter postings, summarize skills and salaries, and show up to 50 rows."""
    st.header("Market Explorer")
    with st.container(border=True):
        st.markdown("#### Refine the market view")
        cities = sorted(jobs["primary_city"].dropna().astype(str).unique())
        roles = sorted(jobs["role_category"].dropna().astype(str).unique())
        first, second, third = st.columns(3)
        with first:
            city = st.selectbox("City", ["All"] + cities)
        with second:
            role = st.selectbox("Role", ["All"] + roles)
        with third:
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
    st.markdown(f'<span class="match-pill">{len(data):,} postings match</span>', unsafe_allow_html=True)
    if data.empty:
        st.markdown('<div class="muted-note">No postings match these filters. Try another city, role, or experience band.</div>', unsafe_allow_html=True)
        return
    skill_counts = {}
    for text in data["tagsAndSkills"].fillna(""):
        for skill in extract_skills(text):
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
    skills_tab, salary_tab, postings_tab = st.tabs(["Skills", "Salary", "Postings"])
    with skills_tab:
        st.subheader("Most common recognized skills")
        if skill_counts:
            import plotly.express as px

            top_skills = pd.Series(skill_counts).sort_values(ascending=False).head(15).sort_values()
            figure = px.bar(
                x=top_skills.values,
                y=top_skills.index,
                orientation="h",
                labels={"x": "Postings", "y": "Skill"},
                color=top_skills.values,
                color_continuous_scale=[PLOTLY_COLORS["indigo"], PLOTLY_COLORS["teal"]],
            )
            figure.update_layout(coloraxis_showscale=False, title="Top 15 skills by posting count")
            st.plotly_chart(_plotly_layout(figure, 440), use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown('<div class="muted-note">No skills from the app dictionary were found in these postings.</div>', unsafe_allow_html=True)
    with salary_tab:
        st.subheader("Disclosed salary distribution")
        salaries = pd.to_numeric(data["salary_lpa"], errors="coerce")
        salaries = salaries[salaries > 0]
        if not salaries.empty:
            import plotly.express as px

            salary_frame = pd.DataFrame({"Salary (LPA)": salaries})
            figure = px.histogram(
                salary_frame,
                x="Salary (LPA)",
                nbins=20,
                marginal="violin",
                color_discrete_sequence=[PLOTLY_COLORS["teal"]],
                title="Posted salary ranges (disclosed postings)",
            )
            figure.add_vline(x=float(salaries.median()), line_dash="dash", line_color=PLOTLY_COLORS["amber"], annotation_text="Median")
            st.plotly_chart(_plotly_layout(figure, 430), use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown('<div class="muted-note">These postings have no disclosed salary values.</div>', unsafe_allow_html=True)
    with postings_tab:
        st.subheader("Filtered postings")
        columns = [name for name in ("title", "companyName", "role_category", "primary_city", "work_mode", "minimumExperience", "salary_lpa") if name in data]
        st.dataframe(data[columns].head(50), use_container_width=True, hide_index=True)


def _show_city_ranking():
    """Display FOI results, formula weights, and small-sample notes."""
    st.header("City Ranking")
    path = PROJECT_ROOT / "outputs" / "tables" / "city_foi_scores.csv"
    if not path.exists():
        st.markdown('<div class="muted-note">FOI results are missing. Run the analysis notebooks first.</div>', unsafe_allow_html=True)
        return
    foi = pd.read_csv(path).sort_values("FOI_score", ascending=False)
    if foi.empty:
        st.markdown('<div class="muted-note">There are no city scores to display.</div>', unsafe_allow_html=True)
        return
    if "total_postings" in foi:
        small_sample = pd.to_numeric(foi["total_postings"], errors="coerce") < 100
        foi["sample_note"] = ""
        foi.loc[small_sample, "sample_note"] = "Small sample: fewer than 100 tech postings"
        if small_sample.any():
            st.markdown('<div class="notice">Cities with fewer than 100 technology postings have scores based on a small sample.</div>', unsafe_allow_html=True)
    st.subheader("Top three cities")
    podium = st.columns(3)
    accents = ("#F59E0B", "#94A3B8", "#B7794A")
    for rank, (column, (_, row), accent) in enumerate(zip(podium, foi.head(3).iterrows(), accents), start=1):
        median = row.get("city_median_lpa")
        median_text = f"₹{median:.2f} LPA median salary" if pd.notna(median) else "Median salary unavailable"
        with column:
            st.markdown(
                f'<div class="podium-card" style="--podium:{accent}"><div class="podium-rank">#{rank}</div>'
                f'<div class="podium-city">{row["city"]}</div><div class="podium-score">{row["FOI_score"]:.1f}</div>'
                f'<div class="result-meta">FOI score · {median_text}</div></div>',
                unsafe_allow_html=True,
            )
    import plotly.express as px

    chart_data = foi.copy()
    chart_data["rank_group"] = ["Top city" if position == 0 else "Other cities" for position in range(len(chart_data))]
    figure = px.bar(
        chart_data,
        x="FOI_score",
        y="city",
        orientation="h",
        color="rank_group",
        color_discrete_map={"Top city": PLOTLY_COLORS["teal"], "Other cities": PLOTLY_COLORS["indigo"]},
        labels={"FOI_score": "FOI score", "city": "City", "rank_group": ""},
        title="Fresher Opportunity Index by city",
    )
    figure.update_layout(yaxis={"categoryorder": "array", "categoryarray": chart_data["city"].tolist()})
    st.plotly_chart(_plotly_layout(figure, max(390, min(720, len(chart_data) * 30))), use_container_width=True, config={"displayModeBar": False})
    with st.expander("How the index is calculated"):
        st.write("FOI = 40% fresher ratio + 30% salary competitiveness + 20% market depth + 10% work flexibility. Each component follows the normalization from the original analysis. These weights are analyst-selected priorities, not learned values.")
    st.dataframe(foi, use_container_width=True, hide_index=True)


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
    with st.container(border=True):
        st.markdown("#### Tell us about the role profile")
        st.caption("The estimate uses the same inputs as the existing salary model.")
        roles = sorted(jobs["role_category"].dropna().astype(str).unique())
        cities = sorted(jobs["primary_city"].dropna().astype(str).unique())
        with st.form("salary_form"):
            role = st.selectbox("Role", roles)
            col_a, col_b = st.columns(2)
            with col_a:
                experience = st.number_input("Experience (years)", min_value=0.0, max_value=40.0, value=1.0)
            with col_b:
                city = st.selectbox("City", cities)
            work_mode = st.selectbox("Work mode", ["Unknown", "Onsite", "Hybrid", "Remote"])
            skills_text = st.text_input("Skills, separated by commas", "Python, SQL")
            submitted = st.form_submit_button("Estimate salary", type="primary", use_container_width=True)
    if submitted:
        recognized_skills = extract_skills(skills_text)
        estimate = predict_salary(model_bundle, role, experience, city, recognized_skills, work_mode)
        test_mae = _salary_test_mae()
        with st.container(border=True):
            st.markdown("### Estimated posted salary")
            st.markdown(f'<div class="salary-gradient">₹{estimate:.2f} LPA</div>', unsafe_allow_html=True)
            if test_mae is not None:
                st.caption(f"Approximate error reference: ±₹{test_mae:.2f} LPA held-out MAE. This is an average error, not an individual prediction interval.")
                import plotly.graph_objects as go

                lower = max(0.0, estimate - test_mae)
                upper = estimate + test_mae
                width = upper - lower
                figure = go.Figure()
                figure.add_trace(go.Bar(x=[width], y=["Approximate MAE range"], base=[lower], orientation="h", customdata=[[lower, upper]], marker_color=PLOTLY_COLORS["teal"], hovertemplate="Range: ₹%{customdata[0]:.2f}–₹%{customdata[1]:.2f} LPA<extra></extra>"))
                figure.add_vline(x=estimate, line_color=PLOTLY_COLORS["indigo"], line_width=3, annotation_text="Estimate")
                figure.update_layout(title="Estimate with the model's held-out MAE reference", xaxis_title="Annual salary (LPA)", showlegend=False)
                st.plotly_chart(_plotly_layout(figure, 210), use_container_width=True, config={"displayModeBar": False})
        if recognized_skills:
            st.caption("Recognized skills")
            for skill in recognized_skills:
                skill_chip(skill, "found")
        else:
            st.markdown('<div class="muted-note">No skills from the app dictionary were recognized; the estimate uses the other inputs.</div>', unsafe_allow_html=True)
        st.markdown('<div class="muted-note">Salary values are posted ranges, not verified actual pay. Treat this result as an estimate.</div>', unsafe_allow_html=True)
        st.toast("Salary estimate is ready", icon="✓")


def _show_matcher(jobs):
    """Load sample resumes, show recognized skills, and rank job postings."""
    st.header("Resume Matcher")
    try:
        with st.spinner("Finding the best text matches..."):
            matcher_index = get_matcher_index(jobs)
    except Exception as error:
        st.markdown(f'<div class="notice">Resume Matcher could not prepare its text index: {html.escape(str(error))}</div>', unsafe_allow_html=True)
        return
    data_folder = PROJECT_ROOT / "data" / "external"
    sample_files = {
        "Fresher data analyst": data_folder / "resume_fresher_data_analyst.txt",
        "Backend developer": data_folder / "resume_backend_developer.txt",
    }
    left, right = st.columns([.95, 1.05], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### Your resume")
            button_columns = st.columns(2)
            for column, (label, path) in zip(button_columns, sample_files.items()):
                with column:
                    if st.button(f"Load {label}", use_container_width=True):
                        if path.exists():
                            st.session_state["resume_text"] = path.read_text(encoding="utf-8")
                        else:
                            st.warning(f"Sample resume is missing: {path.name}")
            resume = st.text_area("Paste or edit resume text", key="resume_text", height=250, label_visibility="collapsed", placeholder="Add experience, skills, and projects…")
            match_clicked = st.button("Find matching jobs", type="primary", use_container_width=True)
        st.markdown('<div class="muted-note">TF-IDF compares words and recognized skills. It does not understand meaning or assess candidate quality.</div>', unsafe_allow_html=True)
    with right:
        st.markdown("#### Match results")
        if not match_clicked:
            st.markdown('<div class="muted-note">Add resume text or load a fictional sample, then find matching jobs.</div>', unsafe_allow_html=True)
            return
        if not resume.strip():
            st.markdown('<div class="muted-note">Paste resume text or load a sample resume first.</div>', unsafe_allow_html=True)
            return
        found_skills = extract_skills(resume)
        st.caption("Recognized skills")
        if found_skills:
            for skill in found_skills:
                skill_chip(skill, "found")
        else:
            st.caption("No dictionary skills recognized in this resume.")
        from scripts.matcher import match_jobs

        matches, missing = match_jobs(resume, jobs, top_n=10, matcher_index=matcher_index)
        if matches.empty:
            st.markdown('<div class="muted-note">No job postings were available to compare.</div>', unsafe_allow_html=True)
            return
        st.caption(f"Showing {len(matches):,} closest postings")
        for _, row in matches.iterrows():
            result_card(row.get("title", "Job posting"), row.get("companyName", "Company unavailable"), row.get("primary_city", "City unavailable"), row.get("match_score", 0))
        st.markdown("**Skills to explore from matching jobs**")
        if missing:
            for skill in missing:
                skill_chip(skill, "missing")
        else:
            st.caption("No additional dictionary skills stood out in these matches.")


def _show_about():
    """Describe the data source, project limitations, and author."""
    st.header("About this project")
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("### The dataset")
            st.write("A scraped snapshot of Naukri.com India job postings, prepared for analysis of technology skills, posted salary ranges, cities, and fresher access.")
            st.markdown("[Dataset source on Kaggle](https://www.kaggle.com/datasets/shivamshrivastava21/indian-job-market-dataset-2025-2026)")
            st.markdown("[Project repository](https://github.com/Annusharma30/Job-Market-Intelligence-and-Skill-Analysis)")
    with right:
        with st.container(border=True):
            st.markdown("### Limitations")
            st.write("Coverage reflects the scrape, salary disclosure is selective, and posted ranges are not verified pay. Skill extraction uses a finite dictionary; the resume matcher compares words; FOI weights are analyst-selected. Salary estimates need later or external validation.")
            st.markdown("### Built by Annu Sharma")
            st.markdown("[GitHub profile](https://github.com/Annusharma30)")


def main():
    """Load app data and show a selected page with friendly setup errors."""
    print("[app] start", flush=True)
    st.set_page_config(page_title="India Job Market Intelligence", page_icon="📊", layout="wide")
    load_styles()
    st.sidebar.markdown("## 📊 Market Intelligence")
    st.sidebar.caption("India technology jobs · Skills · Salary")
    try:
        jobs = get_jobs()
    except FileNotFoundError as error:
        st.markdown(f'<div class="notice">Processed job data is unavailable: {html.escape(str(error))}</div>', unsafe_allow_html=True)
        st.stop()
    st.sidebar.caption("A page's first visit may take a few seconds while its data, text index, or model loads.")
    icons = {"Home": "⌂  Home", "Market Explorer": "◉  Market Explorer", "City Ranking": "⌖  City Ranking", "Salary Predictor": "＄  Salary Predictor", "Resume Matcher": "✦  Resume Matcher", "About": "ⓘ  About"}
    page = st.sidebar.radio("Page", list(icons), format_func=lambda item: icons[item], label_visibility="collapsed")
    if page == "Home":
        _show_home(jobs)
    elif page == "Market Explorer":
        _show_market(jobs)
    elif page == "City Ranking":
        _show_city_ranking()
    elif page == "Salary Predictor":
        try:
            with st.spinner("Preparing your salary estimate..."):
                salary_model = get_salary_model(jobs)
            _show_predictor(jobs, salary_model)
        except Exception as error:
            st.markdown(f'<div class="notice">Salary Predictor could not load a model or its lightweight fallback: {html.escape(str(error))}</div>', unsafe_allow_html=True)
    elif page == "Resume Matcher":
        _show_matcher(jobs)
    else:
        _show_about()
    page_footer()


if __name__ == "__main__":
    main()
