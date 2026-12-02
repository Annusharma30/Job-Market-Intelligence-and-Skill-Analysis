"""Small, CSS-only visual helpers for the Streamlit app."""

from html import escape

import streamlit as st


APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap');

:root {
  --airally-canvas: #eef4fb;
  --airally-card: #ffffff;
  --airally-border: rgba(15, 23, 42, 0.14);
  --airally-text: #0f172a;
  --airally-muted: #475569;
  --airally-accent: #0369a1;
  --airally-good: #047857;
  --airally-caution: #b45309;
  --airally-danger: #b91c1c;
  --airally-radius: 24px;
}

.stApp, [data-testid="stAppViewContainer"] { background: var(--airally-canvas); color: var(--airally-text); }
html, body, [class*="css"] { font-family: 'Inter', 'Plus Jakarta Sans', 'Noto Sans Devanagari', 'Noto Sans Bengali', system-ui, 'Segoe UI', Arial, sans-serif; }
section.main > div.block-container { max-width: 1100px; padding-top: 2rem; padding-bottom: 2rem; }
h1, h2, h3 { color: var(--airally-text); letter-spacing: -0.02em; }
h1 { font-size: 28px !important; font-weight: 700 !important; }
h2 { font-size: 20px !important; font-weight: 600 !important; }
p, label, [data-testid="stCaptionContainer"] { color: var(--airally-muted); }

[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--airally-card);
  border: 1px solid var(--airally-border);
  border-radius: var(--airally-radius);
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.055);
  transition: border-color 150ms ease, box-shadow 150ms ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover { border-color: rgba(3, 105, 161, 0.28); box-shadow: 0 5px 18px rgba(15, 23, 42, 0.075); }
[data-testid="stMetric"] {
  height: 100%; padding: 18px 20px; background: #fff;
  border: 1px solid var(--airally-border); border-radius: 18px;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.055);
  transition: border-color 150ms ease, box-shadow 150ms ease;
}
[data-testid="stMetric"]:hover { border-color: rgba(3, 105, 161, 0.28); box-shadow: 0 5px 18px rgba(15, 23, 42, 0.075); }
[data-testid="stMetricLabel"] p { color: var(--airally-muted); font-size: 0.82rem; font-weight: 500; }
[data-testid="stMetricValue"] { color: var(--airally-text); font-size: 1.8rem; font-weight: 700; }

[data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--airally-border); }
[data-testid="stSidebar"] [data-testid="stRadio"] label { min-height: 44px; border-radius: 10px; padding: 8px 10px; color: var(--airally-text); }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background: #e0f2fe; color: #075985; font-weight: 600; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:focus-visible) { outline: 3px solid rgba(3, 105, 161, 0.35); outline-offset: 1px; }

[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 1rem; border-bottom: 1px solid var(--airally-border); }
[data-testid="stTabs"] button[role="tab"] { min-height: 44px; border-bottom: 2px solid transparent; color: var(--airally-muted); }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { border-bottom-color: var(--airally-accent); color: #075985; font-weight: 600; }

.stButton > button, [data-testid="stFormSubmitButton"] button { min-height: 44px; padding: 0.55rem 1rem; border-radius: 10px; border: 1px solid #0369a1; background: #0369a1; color: #fff; font-weight: 600; transition: background-color 150ms ease, box-shadow 150ms ease; }
.stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover { background: #075985; border-color: #075985; color: #fff; box-shadow: 0 3px 10px rgba(3, 105, 161, 0.18); }
.stButton > button:focus-visible, [data-testid="stFormSubmitButton"] button:focus-visible { outline: 3px solid rgba(3, 105, 161, 0.35); outline-offset: 2px; }
input, textarea, [data-baseweb="select"] > div { border-radius: 10px !important; }
input:focus, textarea:focus, [data-baseweb="select"]:focus-within { border-color: #0369a1 !important; box-shadow: 0 0 0 3px rgba(3, 105, 161, 0.2) !important; }
[data-testid="stProgress"] > div > div { background: #0369a1; }
[data-testid="stDataFrame"] { border: 1px solid var(--airally-border); border-radius: 12px; overflow: hidden; }

.airally-brand { color: var(--airally-text); font-family: 'Plus Jakarta Sans', 'Inter', system-ui, sans-serif; font-size: 1.08rem; font-weight: 700; margin: 0 0 0.2rem; }
.airally-tagline { color: var(--airally-muted); font-size: 0.82rem; line-height: 1.45; margin: 0 0 1rem; }
.airally-badge { display: inline-flex; align-items: center; gap: 0.35rem; border-radius: 999px; padding: 0.28rem 0.65rem; font-size: 0.78rem; font-weight: 600; line-height: 1.35; }
.airally-badge-good { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
.airally-badge-caution { background: #fffbeb; color: #92400e; border: 1px solid #fcd34d; }
.airally-badge-danger { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
.airally-chip { display: inline-block; margin: 0.15rem 0.25rem 0.15rem 0; padding: 0.3rem 0.65rem; border: 1px solid #a7f3d0; border-radius: 999px; background: #ecfdf5; color: #047857; font-size: 0.8rem; font-weight: 500; }
.airally-chip-missing { border-color: #fcd34d; background: #fffbeb; color: #92400e; }
.airally-match-title { color: var(--airally-text); font-weight: 600; margin-bottom: 0.2rem; }
.airally-match-meta { color: var(--airally-muted); font-size: 0.85rem; }
.airally-footer { color: var(--airally-muted); font-size: 0.8rem; text-align: center; padding-top: 1rem; }

@media (max-width: 700px) {
  section.main > div.block-container { padding: 1rem 0.75rem 1.5rem; }
  div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 0.75rem; }
  div[data-testid="column"] { min-width: min(100%, 250px); flex: 1 1 100%; }
  [data-testid="stMetric"] { padding: 14px 16px; }
  .airally-badge, .airally-chip { min-height: 32px; }
}
"""


def inject_css():
    """Apply the app-wide theme once per Streamlit rerun."""
    st.markdown(f"<style>{APP_CSS}</style>", unsafe_allow_html=True)


def render_badge(label, kind="good", icon="✓"):
    """Show a colored badge with both an icon and readable label."""
    kinds = {"good": "airally-badge-good", "caution": "airally-badge-caution", "danger": "airally-badge-danger"}
    css_class = kinds.get(kind, kinds["good"])
    st.markdown(
        f'<span class="airally-badge {css_class}">{escape(str(icon))} {escape(str(label))}</span>',
        unsafe_allow_html=True,
    )


def render_skill_chips(skills, missing=False):
    """Show skill names as readable, color-coded chips."""
    if not skills:
        return
    css_class = "airally-chip airally-chip-missing" if missing else "airally-chip"
    chips = "".join(f'<span class="{css_class}">{escape(str(skill))}</span>' for skill in skills)
    st.markdown(chips, unsafe_allow_html=True)
