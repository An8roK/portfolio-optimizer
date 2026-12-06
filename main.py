"""4-Stage Glass-Box WealthTech Platform entrypoint using Streamlit st.navigation (top nav)."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="IPS Studio & Signal Bus Portfolio Workbench",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.15rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: rgba(148, 163, 184, 0.07);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 8px;
            padding: 0.65rem 0.90rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

ips_page = st.Page(
    "pages/ips_workbench.py",
    title="1. IPS Studio",
    icon="🏛️",
    url_path="ips",
    default=True,
)

signal_bus_page = st.Page(
    "pages/signal_bus.py",
    title="2. Signal Bus",
    icon="📡",
    url_path="signals",
)

optimizer_page = st.Page(
    "pages/quant_sandbox.py",
    title="3. Quant Optimizer",
    icon="📈",
    url_path="optimizer",
)

navigation = st.navigation([ips_page, signal_bus_page, optimizer_page], position="top")
navigation.run()
