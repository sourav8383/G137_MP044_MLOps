"""Streamlit entry point: `streamlit run app/dashboard/main.py`."""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for import_path in (ROOT, ROOT / "src"):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from app.dashboard.views import (  # noqa: E402
    render_about,
    render_data_audit,
    render_drift,
    render_experiments,
    render_holdout,
    render_model_registry,
    render_overview,
    render_prediction,
    render_retraining,
    render_system_health,
)


PAGES = {
    "Overview Dashboard": ("◉", render_overview),
    "Data Quality & Audit": ("✓", render_data_audit),
    "Milk Collection Prediction": ("↗", render_prediction),
    "MLflow Experiment Tracking": ("⌁", render_experiments),
    "Model Registry": ("▣", render_model_registry),
    "Data Drift Monitoring": ("◌", render_drift),
    "Model Retraining": ("⟳", render_retraining),
    "Holdout Predictions": ("▤", render_holdout),
    "API & Deployment Health": ("⌖", render_system_health),
    "About Project": ("ⓘ", render_about),
}


def main() -> None:
    st.set_page_config(
        page_title="MILKINTEL | Village Milk Intelligence",
        page_icon="🥛",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        :root { --ink: #172a3a; --muted: #647585; --green: #1d7655; --line: #e4e9ec; }
        .stApp { background: #f5f7f8; color: var(--ink); }
        [data-testid="stHeader"] { background: rgba(245,247,248,.94); }
        [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }
        [data-testid="stSidebar"] h1 { color: var(--ink); font-size: 1.35rem; letter-spacing: -.03em; }
        [data-testid="stSidebar"] p { color: var(--muted); }
        .section-title { color: var(--ink); font-size: 1.1rem; font-weight: 650; margin: .55rem 0 .35rem; }
        [data-testid="stMetric"] {
            background: #ffffff; border: 1px solid var(--line); border-radius: 12px;
            padding: 14px 16px; box-shadow: 0 2px 8px rgba(20,40,55,.035);
        }
        [data-testid="stMetricLabel"] { color: var(--muted); }
        div[data-testid="stForm"] { background: #fff; padding: 1rem; border: 1px solid var(--line); border-radius: 12px; }
        div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; }
        h1, h2, h3 { color: var(--ink); letter-spacing: -.025em; }
        .stCaption { color: var(--muted); }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("# MILKINTEL")
    st.sidebar.caption("Village Milk Intelligence Platform")
    st.sidebar.markdown("---")
    selected = st.sidebar.radio("WORKSPACE", list(PAGES), label_visibility="collapsed")
    icon, render_page = PAGES[selected]
    st.sidebar.markdown("---")
    st.sidebar.caption("G137 · MP044 · SCSE3040 MLOps")
    st.sidebar.caption("Evidence is sourced from project artifacts or live services.")
    st.markdown(
        f'<div style="font-size:.76rem;color:#647585;letter-spacing:.08em;text-transform:uppercase">'
        f'{icon} &nbsp; MILKINTEL / {selected}</div>',
        unsafe_allow_html=True,
    )
    render_page()


if __name__ == "__main__":
    main()
