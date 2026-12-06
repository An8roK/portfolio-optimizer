"""Comprehensive unit & invariant tests for core/solver (6 discrete solvers & 4-Spoke BL bridge)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from core.engine.contracts import ConstraintSpec
from core.ips.compiler import compile_ips_to_constraints
from core.ips.presets import PERSONA_PRESETS
from core.signals.contracts import (
    CreditIssuerSignal,
    CreditSpreadPoint,
    EquityFactorSignal,
    EtfSignal,
    MacroRegionSignal,
    SignalBusSnapshot,
)
from core.signals.funnel import evaluate_universe_funnel
from core.solver.contracts import OptimizationRequest, SolverMethod
from core.solver.runner import (
    build_asset_metadata_from_snapshot,
    build_friction_trade_sheet,
    run_solver_horse_race,
    select_mandate_solver_universe,
    solve_portfolio,
)
from core.solver.views import (
    build_policy_prior_weights,
    compute_black_litterman_posterior,
    compute_reverse_mvo_prior,
    translate_signals_to_views,
)


def _synthetic_returns_and_snapshot(seed: int = 23) -> tuple[pd.DataFrame, SignalBusSnapshot]:
    rng = np.random.default_rng(seed)
    tickers = ["VTI", "INDA", "IEF", "SHV", "HYG", "GLD", "AAPL", "MSFT"]
    n_days = 600
    dates = pd.bdate_range("2023-01-03", periods=n_days)

    # Structured PSD daily covariance: equities higher vol, bonds/cash low vol
    vols = np.array([0.011, 0.013, 0.0045, 0.0008, 0.006, 0.008, 0.015, 0.014])
    corr = np.array(
        [
            [1.00, 0.55, -0.10, 0.00, 0.60, 0.05, 0.72, 0.74],
            [0.55, 1.00, -0.05, 0.00, 0.40, 0.08, 0.45, 0.46],
            [-0.10, -0.05, 1.00, 0.15, 0.25, 0.22, -0.08, -0.06],
            [0.00, 0.00, 0.15, 1.00, 0.02, 0.01, 0.00, 0.00],
            [0.60, 0.40, 0.25, 0.02, 1.00, 0.10, 0.48, 0.50],
            [0.05, 0.08, 0.22, 0.01, 0.10, 1.00, 0.04, 0.06],
            [0.72, 0.45, -0.08, 0.00, 0.48, 0.04, 1.00, 0.68],
            [0.74, 0.46, -0.06, 0.00, 0.50, 0.06, 0.68, 1.00],
        ]
    )
    cov_daily = np.outer(vols, vols) * corr
    daily_mu = np.array([0.00045, 0.00042, 0.00018, 0.00017, 0.00028, 0.00030, 0.00065, 0.00058])
    rets = rng.multivariate_normal(daily_mu, cov_daily, size=n_days)
    returns_df = pd.DataFrame(rets, index=dates, columns=tickers)

    snap = SignalBusSnapshot(
        macro_regions=[
            MacroRegionSignal(
                as_of_date=date(2026, 10, 1),
                region_code="USA",
                region_name="United States",
                cycle_level=0.35,
                cycle_velocity=0.14,
                phase_angle_deg=45.0,
                amplitude=0.8,
                phase_label="Mid Expansion",
                rec_prob_12m=0.15,
            ),
            MacroRegionSignal(
                as_of_date=date(2026, 10, 1),
                region_code="IND",
                region_name="India",
                cycle_level=0.60,
                cycle_velocity=-0.12,
                phase_angle_deg=110.0,
                amplitude=1.0,
                phase_label="Early Slowdown",
                rec_prob_12m=0.42,
            ),
        ],
        etfs=[
            EtfSignal(as_of_date=date(2026, 12, 4), ticker="VTI", name="US Equity", asset_class="Equity", region_code="USA", sleeve="Core Equity"),
            EtfSignal(as_of_date=date(2026, 12, 4), ticker="INDA", name="India Equity", asset_class="Equity", region_code="IND", sleeve="Regional Emerging"),
            EtfSignal(as_of_date=date(2026, 12, 4), ticker="IEF", name="7-10Y Treasury", asset_class="Fixed Income", region_code="USA", sleeve="Intermediate Rates"),
            EtfSignal(as_of_date=date(2026, 12, 4), ticker="SHV", name="Short Treasury", asset_class="Fixed Income", region_code="USA", sleeve="Cash & Liquidity"),
            EtfSignal(as_of_date=date(2026, 12, 4), ticker="HYG", name="HY Credit", asset_class="Fixed Income", region_code="USA", sleeve="High Yield Credit"),
            EtfSignal(as_of_date=date(2026, 12, 4), ticker="GLD", name="Gold", asset_class="Real Assets", region_code="GLOBAL_SYNC", sleeve="Monetary Hedge"),
        ],
        equities=[
            EquityFactorSignal(
                as_of_date=date(2026, 11, 30),
                security_id="US:AAPL",
                ticker="AAPL",
                company_name="Apple Inc.",
                market="US",
                canonical_sector="Technology",
                composite_alpha_z=1.8,
                factor_coverage_pct=0.95,
                dq_passed=True,
            ),
            EquityFactorSignal(
                as_of_date=date(2026, 11, 30),
                security_id="US:MSFT",
                ticker="MSFT",
                company_name="Microsoft Corp.",
                market="US",
                canonical_sector="Technology",
                composite_alpha_z=1.8,
                factor_coverage_pct=0.35,  # Much sparser coverage -> larger Omega -> shrinks closer to Pi
                dq_passed=True,
            ),
        ],
        credit_issuers=[
            CreditIssuerSignal(as_of_date=date(2026, 11, 30), security_id="US:AAPL", ticker="AAPL", market="US", distress_tier="LOW", pd_12m=0.001, credit_risk_z=-0.5, dq_passed=True),
            CreditIssuerSignal(as_of_date=date(2026, 11, 30), security_id="US:MSFT", ticker="MSFT", market="US", distress_tier="LOW", pd_12m=0.001, credit_risk_z=-0.5, dq_passed=True),
        ],
        credit_spreads=[
            CreditSpreadPoint(
                trade_date=date(2026, 12, 3),
                hy_oas_bps=395.0,
                ig_oas_bps=118.0,
                hy_oas_z_3y=1.15,
                spread_regime="WIDENING",
            )
        ],
        source_mode="LIVE",
    )
    return returns_df, snap


def test_reverse_mvo_identity() -> None:
    returns_df, _ = _synthetic_returns_and_snapshot()
    cov_ann = returns_df.cov() * 252
    w_prior = {t: 1.0 / len(returns_df.columns) for t in returns_df.columns}
    delta = 2.75
    rf = 0.0425

    pi = compute_reverse_mvo_prior(cov_ann, w_prior, risk_aversion_delta=delta, rf=rf)
    expected = rf + delta * (cov_ann.to_numpy() @ np.full(len(w_prior), 1.0 / len(w_prior)))
    for t, exp_val in zip(returns_df.columns, expected):
        assert pi[t] == pytest.approx(float(exp_val), abs=1e-10)


def test_black_litterman_zero_views_identity_and_coverage_shrinkage() -> None:
    returns_df, snap = _synthetic_returns_and_snapshot()
    tickers = list(returns_df.columns)
    cov_ann = returns_df.cov() * 252
    meta = build_asset_metadata_from_snapshot(tickers, snap)
    spec_zero_taa = ConstraintSpec(tickers=tickers, taa_tilt_budget_pct=0.0)
    w_prior = build_policy_prior_weights(tickers, meta, spec_zero_taa)
    pi = compute_reverse_mvo_prior(cov_ann, w_prior, risk_aversion_delta=2.5, rf=0.0425)

    # 1. TAA=0 emits zero views and BL posterior equals exact Pi
    zero_views = translate_signals_to_views(tickers, meta, snap, spec_zero_taa, pi, cov_ann)
    assert zero_views == []
    post_mu_zero, _ = compute_black_litterman_posterior(cov_ann, pi, zero_views)
    for t in tickers:
        assert post_mu_zero[t] == pytest.approx(pi[t], abs=1e-12)

    # 2. Active views: positive alpha raises posterior return; lower factor_coverage_pct yields larger Omega
    spec_active = ConstraintSpec(tickers=tickers, taa_tilt_budget_pct=10.0)
    views = translate_signals_to_views(tickers, meta, snap, spec_active, pi, cov_ann)
    assert len(views) >= 3
    spokes_present = {v.source_spoke for v in views}
    assert {"MACRO", "CREDIT", "EQUITY"} <= spokes_present

    v_aapl = next(v for v in views if v.target_tickers == ["AAPL"])
    v_msft = next(v for v in views if v.target_tickers == ["MSFT"])
    # Identical alpha_z=1.8, but MSFT has 35% coverage vs AAPL 95% -> MSFT must have strictly larger Omega
    assert v_msft.omega_variance > v_aapl.omega_variance * 2.0

    # Verify directional monotonicity on isolated positive view + coverage shrinkage
    post_high_cov, _ = compute_black_litterman_posterior(cov_ann, pi, [v_aapl])
    post_low_cov, _ = compute_black_litterman_posterior(cov_ann, pi, [v_msft])
    assert post_high_cov["AAPL"] > pi["AAPL"]
    assert post_low_cov["MSFT"] > pi["MSFT"]
    assert (post_high_cov["AAPL"] - pi["AAPL"]) > (post_low_cov["MSFT"] - pi["MSFT"])


def test_all_six_solvers_enforce_simplex_bounds_vol_cap_liquidity_and_satellite_cap() -> None:
    returns_df, snap = _synthetic_returns_and_snapshot()
    tickers = list(returns_df.columns)
    meta = build_asset_metadata_from_snapshot(tickers, snap)
    spec = ConstraintSpec(
        tickers=tickers,
        default_min_weight=0.0,
        default_max_weight=0.40,
        max_volatility=0.11,
        min_liquidity_pct=0.20,
        satellite_sleeve_cap_pct=15.0,
        taa_tilt_budget_pct=10.0,
        est_slippage_bps=10.0,
        risk_free_rate=0.0425,
    )
    prior_w = build_policy_prior_weights(tickers, meta, spec)
    req = OptimizationRequest(
        tickers=tickers,
        asset_metadata=meta,
        returns_df=returns_df,
        risk_free_rate=0.0425,
        spec=spec,
        method=SolverMethod.BL_MVO,
        signal_snapshot=snap,
        current_weights=prior_w,
        policy_prior_weights=prior_w,
    )

    race = run_solver_horse_race(req)
    assert len(race.results) == 6
    assert len(race.comparison_table) == 6

    for method_key, res in race.results.items():
        w = np.array([res.weights[t] for t in tickers], dtype=float)
        assert float(np.sum(w)) == pytest.approx(1.0, abs=1e-4), f"{method_key} weights != 1"
        assert np.all(w >= -1e-5), f"{method_key} negative weight"
        assert np.all(w <= 0.40 + 1e-4), f"{method_key} violated max bound"
        assert np.isfinite(res.annualized_vol) and res.annualized_vol > 0.0
        assert res.effective_n >= 1.0

    # Strict convex SOCP volatility cap, liquidity floor, and satellite cap on convex solvers
    for convex_key in ("bl_mvo", "classic_mvo", "gmv"):
        res = race.results[convex_key]
        assert res.annualized_vol <= spec.max_volatility + 1e-4, f"{convex_key} exceeded vol cap"
        liq_sum = res.weights["IEF"] + res.weights["SHV"] + res.weights["GLD"]
        assert liq_sum >= spec.min_liquidity_pct - 1e-3, f"{convex_key} missed liquidity floor"
        sat_sum = res.weights["AAPL"] + res.weights["MSFT"]
        assert sat_sum <= 0.15 + 1e-3, f"{convex_key} violated satellite cap"


def test_risk_parity_achieves_equal_risk_contributions_unconstrained() -> None:
    returns_df, _ = _synthetic_returns_and_snapshot()
    tickers = ["VTI", "INDA", "IEF", "GLD"]
    spec = ConstraintSpec(
        tickers=tickers,
        default_min_weight=0.0,
        default_max_weight=1.0,
        max_volatility=None,
        min_liquidity_pct=0.0,
        satellite_sleeve_cap_pct=40.0,
    )
    req = OptimizationRequest(
        tickers=tickers,
        returns_df=returns_df[tickers],
        spec=spec,
        method=SolverMethod.RISK_PARITY,
    )
    res = solve_portfolio(req)
    rc_vals = np.array([res.risk_contributions[t] for t in tickers], dtype=float)
    assert float(np.sum(rc_vals)) == pytest.approx(1.0, abs=1e-3)
    # Each of the 4 assets must contribute ~25% of total portfolio risk
    assert float(np.max(rc_vals) - np.min(rc_vals)) < 5e-3


def test_l1_turnover_penalty_monotonically_reduces_turnover() -> None:
    returns_df, snap = _synthetic_returns_and_snapshot()
    tickers = list(returns_df.columns)
    meta = build_asset_metadata_from_snapshot(tickers, snap)
    curr_w = {t: 1.0 / len(tickers) for t in tickers}

    turnovers: list[float] = []
    for bps in (0.0, 15.0, 50.0):
        spec = ConstraintSpec(
            tickers=tickers,
            default_max_weight=0.50,
            max_volatility=0.14,
            min_liquidity_pct=0.0,
            satellite_sleeve_cap_pct=40.0,
            est_slippage_bps=bps,
        )
        req = OptimizationRequest(
            tickers=tickers,
            asset_metadata=meta,
            returns_df=returns_df,
            spec=spec,
            method=SolverMethod.CLASSIC_MVO,
            current_weights=curr_w,
        )
        res = solve_portfolio(req)
        turnovers.append(res.turnover_one_way)

    assert turnovers[0] >= turnovers[1] - 1e-4
    assert turnovers[1] >= turnovers[2] - 1e-4
    assert turnovers[0] > turnovers[2]


def test_friction_trade_sheet_respects_no_trade_buffer() -> None:
    policy = {"VTI": 0.40, "IEF": 0.30, "SHV": 0.20, "GLD": 0.10}
    target = {"VTI": 0.403, "IEF": 0.297, "SHV": 0.15, "GLD": 0.15}
    df = build_friction_trade_sheet(
        policy_weights=policy,
        target_weights=target,
        no_trade_buffer_pct=0.5,
        est_slippage_bps=10.0,
        portfolio_value=1_000_000.0,
    )
    by_t = df.set_index("Ticker")
    assert by_t.loc["VTI", "Action"] == "HOLD (In Buffer)"
    assert by_t.loc["IEF", "Action"] == "HOLD (In Buffer)"
    assert by_t.loc["GLD", "Action"] == "BUY"
    assert by_t.loc["SHV", "Action"] == "SELL"
    assert by_t.loc["GLD", "Trade Notional ($)"] == pytest.approx(50_000.0)


def test_select_mandate_solver_universe_preserves_defensive_and_satellites_for_all_seven_personas() -> None:
    """Regression test ensuring alphabetical slicing never drops defensive ETFs or satellites."""
    rng = np.random.default_rng(101)
    # Build a full 28-ETF + 14-equity synthetic bus mimicking live alphabetical ordering (18 Equity ETFs first).
    eq_etf_specs = [
        ("ACWI", "G20"), ("EWC", "CAN"), ("EWG", "DEU"), ("EWJ", "JPN"), ("EWQ", "FRA"),
        ("EWU", "GBR"), ("EWY", "KOR"), ("EWZ", "BRA"), ("EZU", "G4E"), ("INDA", "IND"),
        ("MCHI", "CHN"), ("QQQ", "USA"), ("SPY", "USA"), ("VEA", "DEV_EX_US"),
        ("VT", "GLOBAL_SYNC"), ("VTI", "USA"), ("VWO", "EM"), ("VXUS", "GLOBAL_EX_US"),
    ]
    def_etf_specs = [
        ("HYG", "Fixed Income", "USA", "High Yield Credit"),
        ("IEF", "Fixed Income", "USA", "Intermediate Rates"),
        ("LQD", "Fixed Income", "USA", "Investment Grade Credit"),
        ("SHV", "Fixed Income", "USA", "Cash & Liquidity"),
        ("SHY", "Fixed Income", "USA", "Short Duration Rates"),
        ("TIP", "Fixed Income", "USA", "Inflation Protection"),
        ("TLT", "Fixed Income", "USA", "Long Duration Rates"),
        ("GLD", "Real Assets", "GLOBAL_SYNC", "Monetary Hedge"),
        ("PDBC", "Real Assets", "GLOBAL_SYNC", "Inflation Hedge"),
        ("VNQ", "Real Assets", "USA", "Listed Real Estate"),
    ]
    etfs = [
        EtfSignal(as_of_date=date(2026, 12, 4), ticker=t, name=t, asset_class="Equity", region_code=rc, sleeve="Core Equity", dq_passed=True)
        for t, rc in eq_etf_specs
    ] + [
        EtfSignal(as_of_date=date(2026, 12, 4), ticker=t, name=t, asset_class=ac, region_code=rc, sleeve=sl, dq_passed=True)
        for t, ac, rc, sl in def_etf_specs
    ]

    sat_specs = [
        (f"US_S{i}", "US", 2.8 - i * 0.15) for i in range(10)
    ] + [
        (f"IN_S{i}.NS", "IN", 2.5 - i * 0.2) for i in range(4)
    ]
    equities = [
        EquityFactorSignal(
            as_of_date=date(2026, 11, 30),
            security_id=f"{mkt}:{t}",
            ticker=t,
            company_name=t,
            market=mkt,
            canonical_sector="Technology",
            composite_alpha_z=alpha,
            factor_coverage_pct=0.95,
            dq_passed=True,
        )
        for t, mkt, alpha in sat_specs
    ]
    credits = [
        CreditIssuerSignal(
            as_of_date=date(2026, 11, 30),
            security_id=f"{mkt}:{t}",
            ticker=t,
            company_name=t,
            market=mkt,
            distress_tier="LOW",
            pd_12m=0.001,
            credit_risk_z=-0.4,
            dq_passed=True,
        )
        for t, mkt, _ in sat_specs
    ]
    macro_regions = [
        MacroRegionSignal(
            as_of_date=date(2026, 10, 1),
            region_code=rc,
            region_name=rc,
            cycle_level=-0.3 if rc in {"G20", "JPN"} else 0.3,
            cycle_velocity=-0.2 if rc in {"G20", "JPN"} else 0.15,
            phase_angle_deg=90.0,
            amplitude=0.8,
            phase_label="Accelerating Contraction" if rc == "G20" else "Mid Expansion",
            rec_prob_12m=0.40 if rc == "G20" else 0.14,
        )
        for rc in ("USA", "IND", "G20", "G4E", "JPN", "DEU", "GLOBAL_SYNC")
    ]
    snap = SignalBusSnapshot(
        macro_regions=macro_regions,
        etfs=etfs,
        equities=equities,
        credit_issuers=credits,
        credit_spreads=[
            CreditSpreadPoint(
                trade_date=date(2026, 12, 3),
                hy_oas_bps=355.0,
                ig_oas_bps=110.0,
                hy_oas_z_3y=1.25,
                spread_regime="WIDENING",
            )
        ],
        source_mode="LIVE",
    )

    # Synthetic multi-asset daily returns with realistic vol structure (Cash ~1%, Bonds ~6%, Equities ~18%)
    all_tkrs = [e.ticker for e in etfs] + [q.ticker for q in equities]
    dates = pd.bdate_range("2023-01-03", periods=500)
    etf_map = {e.ticker: e for e in etfs}
    cols_data: dict[str, np.ndarray] = {}
    mkt_factor = rng.normal(0.0004, 0.009, size=len(dates))
    rate_factor = rng.normal(0.00015, 0.0035, size=len(dates))
    for t in all_tkrs:
        e = etf_map.get(t)
        if e is not None and e.ips_asset_class == "Cash":
            cols_data[t] = rng.normal(0.00018, 0.0004, size=len(dates))
        elif e is not None and e.ips_asset_class == "Sovereign Bonds":
            cols_data[t] = rate_factor + rng.normal(0.0, 0.002, size=len(dates))
        elif e is not None and e.ips_asset_class == "Credit":
            cols_data[t] = 0.35 * mkt_factor + 0.5 * rate_factor + rng.normal(0.0, 0.0025, size=len(dates))
        elif e is not None and e.ips_asset_class == "Real Assets":
            cols_data[t] = 0.25 * mkt_factor + rng.normal(0.0002, 0.007, size=len(dates))
        else:
            cols_data[t] = 0.9 * mkt_factor + rng.normal(0.0001, 0.008, size=len(dates))
    returns_df = pd.DataFrame(cols_data, index=dates)

    # Test all 7 canonical personas + a legacy Maya Chen with all 4 markets enabled (38 funnel assets).
    cases = [(p.name, p.profile) for p in PERSONA_PRESETS]
    maya_legacy = PERSONA_PRESETS[0].profile.model_copy(
        update={"eligible_markets": ["US", "India", "Dev Ex-US", "EM"]}
    )
    cases.append(("Maya Chen (Legacy 38-Asset)", maya_legacy))

    for label, prof in cases:
        spec, _ = compile_ips_to_constraints(prof)
        funnel = evaluate_universe_funnel(
            snapshot=snap,
            eligible_asset_classes=prof.eligible_asset_classes,
            eligible_markets=prof.eligible_markets,
            min_factor_coverage_pct=prof.min_factor_coverage_pct,
            credit_veto_tier=prof.credit_veto_tier,
            excluded_tickers=prof.excluded_tickers,
            max_satellite_holdings=prof.max_satellite_holdings,
            satellite_sleeve_cap_pct=prof.satellite_sleeve_cap_pct,
        )
        selected = select_mandate_solver_universe(funnel, max_assets=24)
        assert len(selected) <= 24

        # 1. Every surviving defensive/bond/credit/cash/real-asset ETF MUST be preserved
        expected_non_eq = {e.ticker for e in funnel.core_etfs if e.ips_asset_class != "Equities"}
        assert expected_non_eq <= set(selected), f"{label} dropped defensive ETFs: {expected_non_eq - set(selected)}"

        # 2. Satellites must be present whenever funnel selected satellites
        if funnel.selected_satellites:
            sat_set = {q.ticker for q in funnel.selected_satellites}
            assert len(sat_set & set(selected)) >= min(len(sat_set), 6), f"{label} dropped satellites"

        # 3. BL-MVO must satisfy liquidity floor & SOCP vol ceiling cleanly with zero RELAXED_TO_GMV
        meta = build_asset_metadata_from_snapshot(selected, snap)
        spec_run = spec.model_copy(update={"tickers": selected})
        prior_w = build_policy_prior_weights(selected, meta, spec_run)
        req = OptimizationRequest(
            tickers=selected,
            asset_metadata=meta,
            returns_df=returns_df[selected],
            risk_free_rate=spec_run.risk_free_rate,
            spec=spec_run,
            method=SolverMethod.BL_MVO,
            signal_snapshot=snap,
            current_weights=prior_w,
            policy_prior_weights=prior_w,
        )
        res = solve_portfolio(req)
        assert res.solver_status != "RELAXED_TO_GMV", f"{label} relaxed to GMV unexpectedly"
        if spec_run.max_volatility is not None:
            assert res.annualized_vol <= spec_run.max_volatility + 1e-4, f"{label} exceeded vol cap"
        if spec_run.min_liquidity_pct > 0:
            liq_w = sum(res.weights[t] for t in selected if meta[t]["is_liquid"])
            assert liq_w >= spec_run.min_liquidity_pct - 1e-3, f"{label} missed liquidity floor"

        # 4. Applicable Signal Bus spokes fire live
        if prof.taa_tilt_budget_pct > 0 and res.bl_diagnostics is not None:
            spokes = {v.source_spoke for v in res.bl_diagnostics.views}
            if "HYG" in selected:
                assert "CREDIT" in spokes, f"{label} missing CREDIT spoke view"
            if funnel.selected_satellites:
                assert "EQUITY" in spokes, f"{label} missing EQUITY spoke views"
            if any(e.ips_asset_class == "Equities" for e in funnel.core_etfs):
                assert "MACRO" in spokes, f"{label} missing MACRO spoke views"
