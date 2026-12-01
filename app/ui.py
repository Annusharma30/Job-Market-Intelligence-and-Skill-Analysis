"""Small reusable HTML components for the Streamlit interface."""

import html
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLOTLY_COLORS = {
    "indigo": "#4F46E5",
    "indigo_deep": "#3730A3",
    "teal": "#14B8A6",
    "amber": "#F59E0B",
    "green": "#22C55E",
    "muted": "#64748B",
}


@st.cache_data
def _read_stylesheet():
    """Read the shared stylesheet once so reruns do not hit disk repeatedly."""
    return (Path(__file__).resolve().parent / "style.css").read_text(encoding="utf-8")


def load_styles():
    """Inject the shared style rules into the current app page."""
    # Keeping styling in one asset makes the Python page code easier to explain.
    st.markdown(f"<style>{_read_stylesheet()}</style>", unsafe_allow_html=True)


def hero_banner(title, pitch, badges=()):
    """Render a gradient page hero and optional short data badges."""
    # WHY: escaping prevents data-derived badge text from being interpreted as HTML.
    safe_title = html.escape(str(title))
    safe_pitch = html.escape(str(pitch))
    badge_html = "".join(f'<span class="hero-badge">{html.escape(str(badge))}</span>' for badge in badges)
    st.markdown(
        f'<section class="hero-banner"><h1>{safe_title}</h1><p>{safe_pitch}</p>'
        f'<div class="hero-badges">{badge_html}</div></section>',
        unsafe_allow_html=True,
    )


def kpi_card(label, value, icon="✦"):
    """Render a data-derived metric card with a static number fallback."""
    # WHY: ordinary text remains visible when animated CSS counters are unsupported.
    safe_label = html.escape(str(label))
    safe_icon = html.escape(str(icon))
    numeric = isinstance(value, (int, float))
    text = f"{value:,}" if numeric else str(value)
    count_attr = f' data-count="{int(value)}" style="--target:{int(value)}"' if numeric else ""
    # The plain text remains available if a browser cannot register CSS properties.
    st.markdown(
        f'<div class="kpi-card"><span class="kpi-icon">{safe_icon}</span>'
        f'<div class="kpi-label">{safe_label}</div>'
        f'<div class="kpi-value"{count_attr}>{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


def skill_chip(label, kind="found"):
    """Render one recognized or missing skill as a compact colored chip."""
    # WHY: green and amber separate existing skills from suggestions at a glance.
    safe_label = html.escape(str(label))
    safe_kind = "missing" if kind == "missing" else "found"
    st.markdown(f'<span class="skill-chip {safe_kind}">{safe_label}</span>', unsafe_allow_html=True)


def result_card(title, company, city, score):
    """Render one job match with its unchanged matcher score."""
    # WHY: one shared card keeps match results easy to scan on narrow screens.
    title_text = html.escape(str(title))
    company_text = html.escape(str(company))
    city_text = html.escape(str(city))
    percent = max(0, min(100, round(float(score) * 100)))
    st.markdown(
        '<article class="result-card">'
        f'<div class="result-title">{title_text}</div>'
        f'<div class="result-meta">{company_text} · {city_text}</div>'
        f'<span class="match-pill">{percent}% match</span>'
        f'<div style="height:6px;border-radius:99px;background:var(--surface-soft);margin-top:.65rem;overflow:hidden">'
        f'<div style="height:100%;width:{percent}%;background:linear-gradient(90deg,{PLOTLY_COLORS["indigo"]},{PLOTLY_COLORS["teal"]})"></div>'
        '</div></article>',
        unsafe_allow_html=True,
    )


def feature_card(icon, title, description):
    """Show a short explanation card for one app tool."""
    # WHY: short descriptions make the app's main actions discoverable on Home.
    st.markdown(
        f'<div class="ui-card"><div class="ui-card-icon">{html.escape(str(icon))}</div>'
        f'<h3>{html.escape(str(title))}</h3><p>{html.escape(str(description))}</p></div>',
        unsafe_allow_html=True,
    )


def page_footer():
    """Render a slim footer shared by every page."""
    # WHY: consistent attribution stays present without taking space from content.
    st.markdown(
        '<div class="page-footer">India Job Market Intelligence · Built by Annu Sharma · '
        '<a href="https://github.com/Annusharma30/Job-Market-Intelligence-and-Skill-Analysis" target="_blank">GitHub</a></div>',
        unsafe_allow_html=True,
    )
