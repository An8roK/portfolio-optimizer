"""Shared Glass-Box 4-Stage UI components and cross-page mandate session state."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from core.ips.intake import RRTTLLUProfile
from core.signals.contracts import SignalBusSnapshot

STAGES: tuple[tuple[int, str, str], ...] = (
    (1, "1. Investor Policy & Funnel", "Active IPS"),
    (2, "2. 4-Spoke Signal Bus", "Glass-Box Data"),
    (3, "3. Tactical Optimization", "Quant Solver"),
    (4, "4. Decision Ledger & Replay", "Phase 3"),
)

_CTX_KEY = "hub_active_mandate_ctx"


def set_active_mandate_context(
    *,
    client_id: int | None,
    client_name: str,
    persona_tag: str,
    ips_version_id: int | None,
    version_num: int | None,
    profile: RRTTLLUProfile,
    active_tickers: list[str] | None = None,
    customized: bool = False,
) -> None:
    """Persist active client mandate & live slider profile across the 4-stage pages."""
    st.session_state[_CTX_KEY] = {
        "client_id": client_id,
        "client_name": client_name,
        "persona_tag": persona_tag,
        "ips_version_id": ips_version_id,
        "version_num": version_num,
        "profile_json": profile.model_dump(mode="json"),
        "active_tickers": list(active_tickers or []),
        "customized": customized,
    }


def get_active_mandate_context() -> dict[str, Any] | None:
    """Return active mandate context from session state, if populated."""
    raw = st.session_state.get(_CTX_KEY)
    return dict(raw) if isinstance(raw, dict) else None


def clear_handoff_tickers() -> None:
    """Remove funnel-handed-off tickers when resetting Quant Sandbox to freeform mode."""
    ctx = st.session_state.get(_CTX_KEY)
    if isinstance(ctx, dict):
        ctx["active_tickers"] = []
        st.session_state[_CTX_KEY] = ctx


def render_process_ribbon(
    active_stage: int,
    mandate_label: str | None = None,
    funnel_summary: str | None = None,
) -> None:
    """Render a sleek horizontal 4-Stage Process Ribbon highlighting active lifecycle stage."""
    cards_html: list[str] = []
    for idx, label, subtitle in STAGES:
        is_active = idx == active_stage
        is_done = idx < active_stage
        is_future = idx == 4

        if is_active:
            border = "1.5px solid rgba(59, 130, 246, 0.85)"
            bg = "rgba(59, 130, 246, 0.14)"
            title_color = "#60A5FA"
            badge = "ACTIVE"
            badge_bg = "rgba(59, 130, 246, 0.25)"
            badge_color = "#93C5FD"
        elif is_done:
            border = "1px solid rgba(34, 197, 94, 0.45)"
            bg = "rgba(34, 197, 94, 0.08)"
            title_color = "#4ADE80"
            badge = "READY"
            badge_bg = "rgba(34, 197, 94, 0.18)"
            badge_color = "#86EFAC"
        elif is_future:
            border = "1px dashed rgba(148, 163, 184, 0.35)"
            bg = "rgba(148, 163, 184, 0.04)"
            title_color = "#94A3B8"
            badge = "PHASE 3"
            badge_bg = "rgba(148, 163, 184, 0.14)"
            badge_color = "#94A3B8"
        else:
            border = "1px solid rgba(148, 163, 184, 0.26)"
            bg = "rgba(148, 163, 184, 0.06)"
            title_color = "inherit"
            badge = subtitle.upper()
            badge_bg = "rgba(148, 163, 184, 0.14)"
            badge_color = "#94A3B8"

        cards_html.append(
            f'<div style="flex:1; min-width:170px; box-sizing:border-box; border:{border}; background:{bg}; '
            f'border-radius:10px; padding:0.58rem 0.80rem; display:flex; flex-direction:column; gap:0.24rem; '
            f'line-height:1.35; font-family:Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif;">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem;">'
            f'<span style="font-weight:650; font-size:0.83rem; line-height:1.3; color:{title_color};">{html.escape(label)}</span>'
            f'<span style="font-size:0.64rem; font-weight:700; letter-spacing:0.04em; padding:0.12rem 0.44rem; '
            f'line-height:1.2; border-radius:999px; background:{badge_bg}; color:{badge_color}; white-space:nowrap;">{html.escape(badge)}</span>'
            f'</div>'
            f'<span style="font-size:0.74rem; line-height:1.3; opacity:0.76;">{html.escape(subtitle)}</span>'
            f'</div>'
        )

    mandate_bar = ""
    if mandate_label:
        funnel_part = (
            f" &nbsp;&middot;&nbsp; <span style='opacity:0.85;'>{html.escape(funnel_summary)}</span>"
            if funnel_summary
            else ""
        )
        mandate_bar = (
            '<div style="margin-top:0.50rem; font-size:0.80rem; line-height:1.35; box-sizing:border-box; '
            'display:flex; flex-wrap:wrap; align-items:center; gap:0.45rem; opacity:0.92; '
            'font-family:Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif;">'
            '<span style="padding:0.14rem 0.54rem; border-radius:999px; font-weight:650; line-height:1.2; '
            'background:rgba(20, 184, 166, 0.16); border:1px solid rgba(20, 184, 166, 0.38); '
            'color:#2DD4BF;">ACTIVE MANDATE</span>'
            f'<span><strong>{html.escape(mandate_label)}</strong>{funnel_part}</span>'
            '</div>'
        )

    ribbon_html = (
        '<div style="margin-top:0.35rem; margin-bottom:0.65rem; padding-top:0.15rem; '
        'box-sizing:border-box; line-height:1.35;">'
        '<div style="display:flex; flex-wrap:wrap; gap:0.55rem; align-items:stretch; box-sizing:border-box;">'
        f'{"".join(cards_html)}'
        '</div>'
        f'{mandate_bar}'
        '</div>'
    )
    st.html(ribbon_html)


def render_signal_bus_pill(snapshot: SignalBusSnapshot) -> None:
    """Render a compact single-row Signal Bus telemetry status pill."""
    live = snapshot.live_spoke_count
    total_spokes = len(snapshot.health) or 4
    as_of = snapshot.latest_as_of_date.isoformat() if snapshot.latest_as_of_date else "N/A"

    if snapshot.source_mode == "LIVE":
        dot = "#22C55E"
        bg = "rgba(34, 197, 94, 0.10)"
        border = "rgba(34, 197, 94, 0.35)"
        status_txt = f"{live}/{total_spokes} Spokes Live"
    elif snapshot.source_mode == "DEGRADED":
        dot = "#F59E0B"
        bg = "rgba(245, 158, 11, 0.10)"
        border = "rgba(245, 158, 11, 0.38)"
        status_txt = f"{live}/{total_spokes} Spokes Live (Degraded)"
    else:
        dot = "#EF4444"
        bg = "rgba(239, 68, 68, 0.10)"
        border = "rgba(239, 68, 68, 0.38)"
        status_txt = "Signal Bus Offline (Graceful Fallback)"

    spoke_summary = (
        f"Macro ({len(snapshot.macro_regions)} regions) / "
        f"Equity ({len(snapshot.equities)}) / "
        f"Credit ({len(snapshot.credit_issuers)} issuers) / "
        f"ETFs ({len(snapshot.etfs)})"
    )

    pill_html = (
        f'<div style="display:inline-flex; flex-wrap:wrap; align-items:center; gap:0.50rem; '
        f'padding:0.32rem 0.78rem; border-radius:999px; margin-bottom:0.45rem; '
        f'background:{bg}; border:1px solid {border}; font-size:0.79rem; '
        f'font-family:Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif;">'
        f'<span style="width:8px; height:8px; border-radius:50%; background:{dot}; display:inline-block;"></span>'
        f'<strong>{html.escape(status_txt)}</strong>'
        f'<span style="opacity:0.55;">&middot;</span>'
        f'<span><strong>{snapshot.total_bus_assets}</strong> Bus Assets</span>'
        f'<span style="opacity:0.55;">&middot;</span>'
        f'<span style="opacity:0.88;">{html.escape(spoke_summary)}</span>'
        f'<span style="opacity:0.55;">&middot;</span>'
        f'<span style="opacity:0.82;">Fresh as of <code>{html.escape(as_of)}</code></span>'
        f'</div>'
    )
    st.html(pill_html)
