"""Dual-mode WealthTech Platform entrypoint using Streamlit st.navigation (top nav)."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="IPS Governance & Portfolio Construction Workbench",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: rgba(148, 163, 184, 0.07);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 8px;
            padding: 0.70rem 0.95rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

ips_page = st.Page(
    "pages/ips_workbench.py",
    title="IPS Governance & Advisory Suite",
    icon="🏛️",
    url_path="ips",
    default=True,
)

optimizer_page = st.Page(
    "pages/quant_sandbox.py",
    title="Quantitative Optimizer Sandbox",
    icon="📈",
    url_path="optimizer",
)

navigation = st.navigation([ips_page, optimizer_page], position="top")
navigation.run()
