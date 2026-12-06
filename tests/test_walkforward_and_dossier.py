"""Unit & governance tests for Causal Walk-Forward Replay and 4-Page Executive Dossier PDF."""

from __future__ import annotations

import re
import zlib
from datetime import date

import numpy as np
import pandas as pd

from core.backtest.walkforward import WalkForwardConfig, run_causal_walkforward
from core.ips.compiler import compile_ips_to_constraints
from core.ips.pdf_export import (
    build_complete_executive_dossier_pdf,
    generate_executive_dossier_pdf,
)
from core.ips.presets import get_preset_by_name
from core.ledger.contracts import ShadowNavMetrics
from core.signals.funnel import evaluate_universe_funnel
from core.solver.contracts import OptimizationRequest, SolverMethod
from core.solver.runner import build_asset_metadata_from_snapshot, run_solver_horse_race
from tests.test_signals_and_funnel import _build_synthetic_snapshot


def _synthetic_walkforward_inputs(seed: int = 42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", "2024-12-31")
    tickers = ["VTI", "VXUS", "IEF", "HYG", "GLD", "SHV", "SPY"]
    # Realistic differentiated asset-class drifts and vols
    mus = np.array([0.00045, 0.00030, 0.00010, 0.00022, 0.00028, 0.00015, 0.00046])
    vols = np.array([0.012, 0.011, 0.005, 0.006, 0.009, 0.001, 0.0115])
    corr = np.eye(len(tickers))
    corr[0, 1] = corr[1, 0] = 0.72
    corr[0, 6] = corr[6, 0] = 0.92
    corr[1, 6] = corr[6, 1] = 0.70
    corr[0, 3] = corr[3, 0] = 0.50
    corr[3, 6] = corr[6, 3] = 0.48
    corr[0, 2] = corr[2, 0] = -0.10
    corr[2, 6] = corr[6, 2] = -0.10
    cov = np.outer(vols, vols) * corr
    # Guarantee exact numerical PSD before sampling
    eigvals, eigvecs = np.linalg.eigh(cov)
    cov = (eigvecs * np.maximum(eigvals, 1e-8)) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)
    rets = rng.multivariate_normal(mus, cov, size=len(dates))
    prices = pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=tickers)

    # Monthly macro panel with clear phase shift in 2022
    m_dates = pd.date_range("2019-06-01", "2024-12-01", freq="MS")
    m_rows = []
    for dt in m_dates:
        is_bear = dt.year == 2022
        for code, name, etf in (("USA", "United States", "VTI"), ("G20", "Global Ex-US", "VXUS")):
            m_rows.append(
                {
                    "region_code": code,
                    "region_name": name,
                    "date": dt,
                    "cycle_phase": "Accelerating Contraction" if is_bear else "Mid Expansion",
                    "cycle_level": -0.9 if is_bear else 0.6,
                    "cycle_momentum": -0.6 if is_bear else 0.35,
                    "phase_angle_deg": 220.0 if is_bear else 50.0,
                    "amplitude": 1.2,
                    "inflation_z": 1.8 if is_bear else 0.2,
                    "kalman_var": 0.05,
                    "recession_prob_12m": 0.62 if is_bear else 0.10,
                    "benchmark_etf": etf,
                }
            )
    macro_df = pd.DataFrame(m_rows)

    # Daily credit spread panel with widening regime in 2022
    spread_df = pd.DataFrame(
        {
            "trade_date": dates,
            "hy_oas_bps": [540.0 if d.year == 2022 else 310.0 for d in dates],
            "ig_oas_bps": [165.0 if d.year == 2022 else 95.0 for d in dates],
            "hy_oas_z_3y": [1.65 if d.year == 2022 else -0.45 for d in dates],
            "spread_regime": ["STRESSED" if d.year == 2022 else "TIGHT" for d in dates],
            "moodys_baa10y_bps": [240.0 if d.year == 2022 else 170.0 for d in dates],
        }
    )

    asset_meta = {
        "VTI": {"asset_type": "ETF", "ips_asset_class": "Equities", "region_code": "USA", "is_satellite": False, "is_liquid": False},
        "VXUS": {"asset_type": "ETF", "ips_asset_class": "Equities", "region_code": "G20", "is_satellite": False, "is_liquid": False},
        "IEF": {"asset_type": "ETF", "ips_asset_class": "Sovereign Bonds", "region_code": "USA", "is_satellite": False, "is_liquid": True},
        "HYG": {"asset_type": "ETF", "ips_asset_class": "Credit", "region_code": "USA", "is_satellite": False, "is_liquid": False},
        "GLD": {"asset_type": "ETF", "ips_asset_class": "Real Assets", "region_code": "USA", "is_satellite": False, "is_liquid": False},
        "SHV": {"asset_type": "ETF", "ips_asset_class": "Cash", "region_code": "USA", "is_satellite": False, "is_liquid": True},
    }
    return prices, macro_df, spread_df, asset_meta


def test_causal_walkforward_strict_causality_bit_identical_weights() -> None:
    """Mutating prices, macro, or spreads strictly after rebalance date t_k must yield bit-identical weights at t_k."""
    prices, macro_df, spread_df, asset_meta = _synthetic_walkforward_inputs()
    preset = get_preset_by_name("Maya Chen")
    assert preset is not None
    spec, _ = compile_ips_to_constraints(preset.profile)

    cfg = WalkForwardConfig(
        start_date=date(2021, 1, 4),
        end_date=date(2024, 12, 31),
        rebalance_freq="QE",
        solver_method=SolverMethod.BL_MVO,
        taa_tilt_budget_pct=12.0,
        slippage_bps=10.0,
        macro_pub_lag_days=30,
        trailing_vol_window_days=252,
    )

    core_tickers = ["VTI", "VXUS", "IEF", "HYG", "GLD", "SHV"]
    base_res = run_causal_walkforward(
        tickers=core_tickers,
        asset_metadata=asset_meta,
        prices_df=prices,
        spy_series=prices["SPY"],
        macro_history_df=macro_df,
        spread_history_df=spread_df,
        spec=spec,
        config=cfg,
    )

    assert len(base_res.rebalance_logs) >= 12
    # Pick mid-sample rebalance date t_k
    k = 6
    t_k = pd.Timestamp(base_res.rebalance_logs[k].rebalance_date)

    # Drastically perturb ALL data strictly after t_k (AND macro rows within the 30-day publication lag window!)
    mut_prices = prices.copy()
    mut_prices.loc[mut_prices.index > t_k, "VTI"] *= 3.5
    mut_prices.loc[mut_prices.index > t_k, "IEF"] *= 0.25

    mut_macro = macro_df.copy()
    # Any macro row > (t_k - 30 days) must NOT influence the solve at t_k!
    lag_cutoff = t_k - pd.Timedelta(days=30)
    mut_macro.loc[mut_macro["date"] > lag_cutoff, "cycle_phase"] = "Deep Contraction / Trough"
    mut_macro.loc[mut_macro["date"] > lag_cutoff, "recession_prob_12m"] = 0.99
    mut_macro.loc[mut_macro["date"] > lag_cutoff, "cycle_momentum"] = -1.0

    mut_spread = spread_df.copy()
    mut_spread.loc[mut_spread["trade_date"] > t_k, "spread_regime"] = "STRESSED"
    mut_spread.loc[mut_spread["trade_date"] > t_k, "hy_oas_z_3y"] = 4.5

    mut_res = run_causal_walkforward(
        tickers=core_tickers,
        asset_metadata=asset_meta,
        prices_df=mut_prices,
        spy_series=mut_prices["SPY"],
        macro_history_df=mut_macro,
        spread_history_df=mut_spread,
        spec=spec,
        config=cfg,
    )

    # Every rebalance at or before t_k must have BIT-IDENTICAL weights and audit dates.
    for i in range(k + 1):
        assert mut_res.rebalance_logs[i].rebalance_date == base_res.rebalance_logs[i].rebalance_date
        assert mut_res.rebalance_logs[i].macro_as_of_date == base_res.rebalance_logs[i].macro_as_of_date
        assert mut_res.rebalance_logs[i].spread_as_of_date == base_res.rebalance_logs[i].spread_as_of_date
        assert mut_res.rebalance_logs[i].weights == base_res.rebalance_logs[i].weights


def test_causal_walkforward_slippage_monotonicity() -> None:
    """Higher slippage_bps strictly reduces ending tactical NAV whenever turnover > 0."""
    prices, macro_df, spread_df, asset_meta = _synthetic_walkforward_inputs(seed=99)
    preset = get_preset_by_name("Devon Brooks")
    assert preset is not None
    spec, _ = compile_ips_to_constraints(preset.profile)
    core_tickers = ["VTI", "VXUS", "IEF", "HYG", "GLD", "SHV"]

    cfg_zero = WalkForwardConfig(
        start_date=date(2021, 1, 4),
        end_date=date(2024, 12, 31),
        rebalance_freq="QE",
        solver_method=SolverMethod.BL_MVO,
        taa_tilt_budget_pct=15.0,
        slippage_bps=0.0,
    )
    cfg_high = cfg_zero.model_copy(update={"slippage_bps": 25.0})

    res_zero = run_causal_walkforward(
        tickers=core_tickers,
        asset_metadata=asset_meta,
        prices_df=prices,
        spy_series=prices["SPY"],
        macro_history_df=macro_df,
        spread_history_df=spread_df,
        spec=spec,
        config=cfg_zero,
    )
    res_high = run_causal_walkforward(
        tickers=core_tickers,
        asset_metadata=asset_meta,
        prices_df=prices,
        spy_series=prices["SPY"],
        macro_history_df=macro_df,
        spread_history_df=spread_df,
        spec=spec,
        config=cfg_high,
    )

    assert res_high.summary_metrics["avg_one_way_turnover"] > 0.0
    assert res_high.summary_metrics["cum_friction_bps"] > 0.0
    assert res_zero.summary_metrics["cum_friction_bps"] == 0.0
    assert res_high.nav_df["Causal Tactical"].iloc[-1] < res_zero.nav_df["Causal Tactical"].iloc[-1]


def _extract_pdf_text_bytes(pdf_bytes: bytes) -> str:
    """Decompress FlateDecode streams inside raw PDF bytes to inspect rendered text."""
    chunks: list[str] = [pdf_bytes.decode("latin-1", errors="ignore")]
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, flags=re.DOTALL):
        raw_stream = match.group(1)
        try:
            chunks.append(zlib.decompress(raw_stream).decode("latin-1", errors="ignore"))
        except zlib.error:
            chunks.append(raw_stream.decode("latin-1", errors="ignore"))
    return "\n".join(chunks).replace(r"\(", "(").replace(r"\)", ")")


def test_executive_dossier_pdf_structure_and_zero_cfa() -> None:
    """Executive Dossier PDF must be valid multi-page (>=4 pages), >5KB, and contain zero 'CFA' text."""
    snap = _build_synthetic_snapshot()
    prices, macro_df, spread_df, asset_meta = _synthetic_walkforward_inputs(seed=7)
    preset = get_preset_by_name("Maya Chen")
    assert preset is not None
    spec, conflicts = compile_ips_to_constraints(preset.profile)

    funnel = evaluate_universe_funnel(
        snapshot=snap,
        eligible_asset_classes=preset.profile.eligible_asset_classes,
        eligible_markets=preset.profile.eligible_markets,
        min_factor_coverage_pct=preset.profile.min_factor_coverage_pct,
        credit_veto_tier=preset.profile.credit_veto_tier,
        excluded_tickers=preset.profile.excluded_tickers,
        max_satellite_holdings=preset.profile.max_satellite_holdings,
        satellite_sleeve_cap_pct=preset.profile.satellite_sleeve_cap_pct,
    )

    core_tickers = ["VTI", "VXUS", "IEF", "HYG", "GLD", "SHV"]
    ret_df = prices[core_tickers].pct_change().dropna()
    hr = run_solver_horse_race(
        OptimizationRequest(
            tickers=core_tickers,
            asset_metadata=build_asset_metadata_from_snapshot(core_tickers, snap),
            returns_df=ret_df,
            risk_free_rate=0.0425,
            spec=spec,
            method=SolverMethod.BL_MVO,
            signal_snapshot=snap,
        )
    )
    wf = run_causal_walkforward(
        tickers=core_tickers,
        asset_metadata=asset_meta,
        prices_df=prices,
        spy_series=prices["SPY"],
        macro_history_df=macro_df,
        spread_history_df=spread_df,
        spec=spec,
        config=WalkForwardConfig(
            start_date=date(2022, 1, 3),
            end_date=date(2024, 12, 31),
            rebalance_freq="QE",
            solver_method=SolverMethod.BL_MVO,
        ),
    )

    shadow = ShadowNavMetrics(
        start_date=date(2025, 1, 2),
        end_date=date(2026, 12, 1),
        trading_days=252,
        policy_saa_return_pct=0.095,
        pure_system_return_pct=0.112,
        discretionary_return_pct=0.118,
        spy_return_pct=0.125,
        system_signal_alpha_bps=170.0,
        human_override_alpha_bps=60.0,
        total_active_alpha_bps=230.0,
        policy_max_dd_pct=-0.085,
        system_max_dd_pct=-0.078,
        discretionary_max_dd_pct=-0.075,
        spy_max_dd_pct=-0.132,
        cum_system_friction_bps=14.5,
        cum_discretionary_friction_bps=18.2,
        override_count=1,
        decision_count=4,
    )
    decisions = [
        {
            "decision_date": date(2026, 9, 15),
            "solver_method": "bl_mvo",
            "override_flag": True,
            "override_l1_delta": 0.045,
            "est_friction_bps": 6.4,
            "override_thesis": "Modest defensive Treasury tilt ahead of widening US HY OAS spreads.",
            "policy_saa_weights_json": {"VTI": 0.45, "VXUS": 0.20, "IEF": 0.20, "HYG": 0.05, "GLD": 0.05, "SHV": 0.05},
            "approved_weights_json": hr.results["bl_mvo"].weights,
        }
    ]

    pdf_bytes = generate_executive_dossier_pdf(
        client_name=preset.name,
        persona_tag=preset.persona_tag,
        version_num=2,
        status="active",
        profile=preset.profile,
        spec=spec,
        conflicts=conflicts,
        funnel_result=funnel,
        snapshot=snap,
        horse_race=hr,
        policy_weights=decisions[0]["policy_saa_weights_json"],
        target_weights=hr.results["bl_mvo"].weights,
        decisions=decisions,
        shadow_metrics=shadow,
        walkforward_result=wf,
    )

    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5_000
    # Count individual PDF page objects (/Type /Page not followed by 's')
    page_count = len(re.findall(rb"/Type\s*/Page(?!s)\b", pdf_bytes))
    assert page_count >= 4, f"Expected >= 4 pages in Executive Dossier PDF, got {page_count}"

    full_text = _extract_pdf_text_bytes(pdf_bytes).lower()
    assert "cfa" not in full_text, "Found forbidden 'CFA' reference inside Executive Dossier PDF"
    assert "bl_mvo" not in full_text, "Raw solver key 'BL_MVO' should be formatted cleanly as 'BL MVO'"
    assert "bl mvo" in full_text
    assert "run stage 4 -> tab 4" not in full_text


def test_complete_dossier_builder_auto_populates_horse_race_and_walkforward() -> None:
    """build_complete_executive_dossier_pdf auto-computes 6-method Horse Race & Walk-Forward when omitted."""
    snap = _build_synthetic_snapshot()
    prices, macro_df, spread_df, _ = _synthetic_walkforward_inputs(seed=19)
    preset = get_preset_by_name("Maya Chen")
    assert preset is not None
    spec, conflicts = compile_ips_to_constraints(preset.profile)

    funnel = evaluate_universe_funnel(
        snapshot=snap,
        eligible_asset_classes=preset.profile.eligible_asset_classes,
        eligible_markets=preset.profile.eligible_markets,
        min_factor_coverage_pct=preset.profile.min_factor_coverage_pct,
        credit_veto_tier=preset.profile.credit_veto_tier,
        excluded_tickers=preset.profile.excluded_tickers,
        max_satellite_holdings=preset.profile.max_satellite_holdings,
        satellite_sleeve_cap_pct=preset.profile.satellite_sleeve_cap_pct,
    )

    decisions = [
        {
            "decision_date": date(2026, 9, 15),
            "solver_method": "bl_mvo",
            "override_flag": False,
            "override_l1_delta": 0.0,
            "est_friction_bps": 4.2,
            "override_thesis": None,
            "policy_saa_weights_json": {"VTI": 0.45, "VXUS": 0.20, "IEF": 0.20, "HYG": 0.05, "GLD": 0.05, "SHV": 0.05},
            "approved_weights_json": {"VTI": 0.42, "VXUS": 0.21, "IEF": 0.22, "HYG": 0.04, "GLD": 0.06, "SHV": 0.05},
        }
    ]

    # Deliberately omit horse_race and walkforward_result so the builder auto-populates both.
    pdf_bytes = build_complete_executive_dossier_pdf(
        client_name=preset.name,
        persona_tag=preset.persona_tag,
        version_num=2,
        status="active",
        profile=preset.profile,
        spec=spec,
        conflicts=conflicts,
        funnel_result=funnel,
        snapshot=snap,
        prices_df=prices,
        spy_series=prices["SPY"],
        macro_history_df=macro_df,
        spread_history_df=spread_df,
        decisions=decisions,
        horse_race=None,
        walkforward_result=None,
    )

    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 6_000
    page_count = len(re.findall(rb"/Type\s*/Page(?!s)\b", pdf_bytes))
    assert page_count >= 4

    text_raw = _extract_pdf_text_bytes(pdf_bytes)
    text_lower = text_raw.lower()
    assert "cfa" not in text_lower
    assert "bl_mvo" not in text_lower
    assert "run stage 4 -> tab 4" not in text_lower
    # Confirm 6-Method Horse Race rows (with real non-zero turnover vs Policy SAA) and Causal Walk-Forward populated
    assert "black-litterman mvo" in text_lower
    assert "hierarchical risk parity" in text_lower
    assert "causal tactical (point-in-time)" in text_lower
    assert "active alpha vs policy saa" in text_lower
    # Horse Race turnover vs Policy SAA prior must be non-zero for active solvers (not all 0.0%)
    non_zero_pct = re.findall(r"\(([1-9]\d*\.\d%)\)", text_raw)
    assert len(non_zero_pct) >= 1, "Expected non-zero turnover percentages in Section 3.2 Horse Race table"
