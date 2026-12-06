"""Deterministic offline & live tests for BigQuery Signal Bus, Subtractive Funnel, and 7 Presets."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from core.engine.data import fetch_price_history_with_source
from core.ips.intake import compute_risk_glidepath, create_default_max_universe_profile
from core.ips.presets import PERSONA_PRESETS
from core.signals.client import BigQuerySignalBusClient
from core.signals.contracts import (
    CreditIssuerSignal,
    CreditSpreadPoint,
    EquityFactorSignal,
    EtfSignal,
    MacroForecastPoint,
    MacroRegionSignal,
    SignalBusSnapshot,
    SpokeHealthStatus,
)
from core.signals.funnel import credit_tier_is_vetoed, evaluate_universe_funnel


class _FakeQueryJob:
    def __init__(self, df: pd.DataFrame, record_flags: list[bool]) -> None:
        self._df = df
        self._record_flags = record_flags

    def to_dataframe(self, *, create_bqstorage_client: bool = False) -> pd.DataFrame:
        self._record_flags.append(create_bqstorage_client)
        return self._df.copy()


class _FakeBQClient:
    """Offline injectable BigQuery client returning realistic multi-spoke DataFrames."""

    def __init__(self, fail_tables: set[str] | None = None) -> None:
        self.fail_tables = fail_tables or set()
        self.bqstorage_flags: list[bool] = []
        self.queries_seen: list[str] = []

    def query(self, query: str, *, location: str = "US") -> _FakeQueryJob:
        assert location == "US"
        self.queries_seen.append(query)
        for bad in self.fail_tables:
            if bad in query:
                raise RuntimeError(f"Simulated BigQuery outage on {bad}")

        if "v1_cycle_phase_monthly" in query:
            df = pd.DataFrame(
                [
                    {
                        "as_of_date": date(2026, 10, 1),
                        "region_code": "USA",
                        "region_name": "United States",
                        "is_aggregate": False,
                        "benchmark_etf": "SPY",
                        "cycle_level": 0.45,
                        "cycle_velocity": 0.12,
                        "phase_angle_deg": 45.0,
                        "amplitude": 0.9,
                        "phase_label": "Mid Expansion",
                        "inflation_z": 0.3,
                        "kalman_var": 0.05,
                        "recession_prob": 0.12,
                        "rec_prob_3m": 0.08,
                        "rec_prob_6m": 0.11,
                        "rec_prob_12m": 0.16,
                        "rec_prob_18m": 0.21,
                        "global_sync_index": 0.62,
                        "model_version": "v1",
                    },
                    {
                        "as_of_date": date(2026, 10, 1),
                        "region_code": "IND",
                        "region_name": "India",
                        "is_aggregate": False,
                        "benchmark_etf": "INDA",
                        "cycle_level": 0.72,
                        "cycle_velocity": 0.18,
                        "phase_angle_deg": 35.0,
                        "amplitude": 1.1,
                        "phase_label": "Early Upswing",
                        "inflation_z": 0.1,
                        "kalman_var": 0.06,
                        "recession_prob": 0.06,
                        "rec_prob_3m": 0.04,
                        "rec_prob_6m": 0.05,
                        "rec_prob_12m": 0.09,
                        "rec_prob_18m": 0.12,
                        "global_sync_index": 0.62,
                        "model_version": "v1",
                    },
                ]
            )
            return _FakeQueryJob(df, self.bqstorage_flags)

        if "v1_cycle_forecast_monthly" in query:
            df = pd.DataFrame(
                [
                    {
                        "forecast_origin_date": date(2026, 10, 1),
                        "target_date": date(2026, 11, 1),
                        "horizon_months": 1,
                        "region_code": "USA",
                        "cycle_level_pred": 0.50,
                        "cycle_velocity_pred": 0.10,
                        "phase_angle_pred": 50.0,
                        "amplitude_pred": 0.9,
                        "phase_label_pred": "Mid Expansion",
                        "forecast_std": 0.15,
                        "level_ci_low": 0.20,
                        "level_ci_high": 0.80,
                    }
                ]
            )
            return _FakeQueryJob(df, self.bqstorage_flags)

        if "v1_etf_universe" in query:
            df = pd.DataFrame(
                [
                    {
                        "as_of_date": date(2026, 12, 4),
                        "ticker": "VTI",
                        "name": "Vanguard Total Stock Market",
                        "asset_class": "Equity",
                        "sub_class": "US Total Market",
                        "region_code": "USA",
                        "benchmark_symbol": "SPY",
                        "sleeve": "Core Equity",
                        "vol_252d": 0.16,
                        "return_1y": 0.18,
                        "rate_beta_10y": -1.2,
                        "top_sector": float("nan"),  # Verify NaN string sanitization
                        "dq_passed": True,
                        "contract_version": "v1",
                    },
                    {
                        "as_of_date": date(2026, 12, 4),
                        "ticker": "SHV",
                        "name": "iShares Short Treasury",
                        "asset_class": "Fixed Income",
                        "sub_class": "Cash / T-Bills",
                        "region_code": "USA",
                        "benchmark_symbol": "SPY",
                        "sleeve": "Cash & Liquidity",
                        "vol_252d": 0.01,
                        "return_1y": 0.045,
                        "rate_beta_10y": -0.1,
                        "top_sector": None,
                        "dq_passed": True,
                        "contract_version": "v1",
                    },
                ]
            )
            return _FakeQueryJob(df, self.bqstorage_flags)

        if "v1_fundamental_factors" in query:
            df = pd.DataFrame(
                [
                    {
                        "as_of_date": date(2026, 11, 30),
                        "security_id": "US:AAPL",
                        "ticker": "AAPL",
                        "company_name": "Apple Inc.",
                        "market": "US",
                        "canonical_sector": "Technology",
                        "composite_alpha_z": 1.4,
                        "factor_coverage_pct": 0.90,  # 0..1 fraction scale normalized to 90%
                        "dq_passed": True,
                    }
                ]
            )
            return _FakeQueryJob(df, self.bqstorage_flags)

        if "v1_default_risk" in query:
            df = pd.DataFrame(
                [
                    {
                        "as_of_date": date(2026, 11, 30),
                        "security_id": "US:AAPL",
                        "ticker": "AAPL",
                        "company_name": "Apple Inc.",
                        "market": "US",
                        "pd_12m": 0.001,
                        "distance_to_default": 8.5,
                        "distress_tier": "LOW",
                        "dq_passed": True,
                    }
                ]
            )
            return _FakeQueryJob(df, self.bqstorage_flags)

        if "v1_market_spreads" in query:
            df = pd.DataFrame(
                [
                    {
                        "trade_date": date(2026, 12, 3),
                        "hy_oas_bps": 310.0,
                        "ig_oas_bps": 95.0,
                        "moodys_baa_10y_bps": 175.0,
                        "moodys_aaa_10y_bps": 80.0,
                        "spread_regime": "TIGHT",
                    }
                ]
            )
            return _FakeQueryJob(df, self.bqstorage_flags)

        if "v1_etf_prices_daily" in query:
            dates = pd.bdate_range("2024-01-02", periods=60)
            rows = []
            for idx, dt in enumerate(dates):
                rows.append({"trade_date": dt.date(), "ticker": "SPY", "adj_close": 500.0 + idx})
                rows.append({"trade_date": dt.date(), "ticker": "VTI", "adj_close": 250.0 + idx * 0.5})
            return _FakeQueryJob(pd.DataFrame(rows), self.bqstorage_flags)

        return _FakeQueryJob(pd.DataFrame(), self.bqstorage_flags)


def _build_synthetic_snapshot() -> SignalBusSnapshot:
    """Build a rich deterministic offline SignalBusSnapshot covering all asset classes, markets & veto tiers."""
    etfs = [
        EtfSignal(as_of_date=date(2026, 12, 4), ticker="VTI", name="US Total", asset_class="Equity", region_code="USA", sleeve="Core Equity", dq_passed=True),
        EtfSignal(as_of_date=date(2026, 12, 4), ticker="INDA", name="India Equity", asset_class="Equity", region_code="IND", sleeve="Regional Emerging", dq_passed=True),
        EtfSignal(as_of_date=date(2026, 12, 4), ticker="VEA", name="Dev ex-US", asset_class="Equity", region_code="DEV_EX_US", sleeve="Developed International", dq_passed=True),
        EtfSignal(as_of_date=date(2026, 12, 4), ticker="VWO", name="Emerging Mkts", asset_class="Equity", region_code="EM", sleeve="Emerging Markets", dq_passed=True),
        EtfSignal(as_of_date=date(2026, 12, 4), ticker="VT", name="Global All-Cap", asset_class="Equity", region_code="GLOBAL_SYNC", sleeve="Global Core", dq_passed=True),
        EtfSignal(as_of_date=date(2026, 12, 4), ticker="IEF", name="7-10Y Treasury", asset_class="Fixed Income", region_code="USA", sleeve="Intermediate Rates", dq_passed=True),
        EtfSignal(as_of_date=date(2026, 12, 4), ticker="LQD", name="IG Credit", asset_class="Fixed Income", region_code="USA", sleeve="Investment Grade Credit", dq_passed=True),
        EtfSignal(as_of_date=date(2026, 12, 4), ticker="SHV", name="Short T-Bill", asset_class="Fixed Income", region_code="USA", sleeve="Cash & Liquidity", dq_passed=True),
        EtfSignal(as_of_date=date(2026, 12, 4), ticker="GLD", name="Gold", asset_class="Real Assets", region_code="GLOBAL_SYNC", sleeve="Monetary Hedge", dq_passed=True),
        EtfSignal(as_of_date=date(2026, 12, 4), ticker="BADETF", name="Broken ETF", asset_class="Equity", region_code="USA", sleeve="Core Equity", dq_passed=False),
    ]

    # 12 equities testing every single funnel gate: market, DQ, coverage, credit tiers, exclusion, ranking.
    eq_specs = [
        ("US:AAA", "AAA", "US", 0.95, True, 2.1, "LOW", 0.001),
        ("US:BBB", "BBB", "US", 0.85, True, 1.8, "LOW", 0.002),
        ("US:CCC", "CCC", "US", 0.70, True, 1.5, "WATCH", 0.009),
        ("US:DDD", "DDD", "US", 0.80, True, 2.4, "ELEVATED", 0.030),
        ("US:EEE", "EEE", "US", 0.90, True, 2.9, "DISTRESSED", 0.110),
        ("US:UNSC", "UNSC", "US", 0.90, True, 2.0, None, None),
        ("US:LOWCOV", "LOWCOV", "US", 0.30, True, 1.9, "LOW", 0.001),
        ("US:DQFAIL", "DQFAIL", "US", 0.95, False, 2.5, "LOW", 0.001),
        ("US:XOM", "XOM", "US", 0.90, True, 1.2, "LOW", 0.002),
        ("IN:TCS.NS", "TCS.NS", "IN", 0.92, True, 1.7, "LOW", 0.001),
        ("IN:INFY.NS", "INFY.NS", "IN", 0.88, True, 1.3, "WATCH", 0.008),
        ("IN:RELIANCE.NS", "RELIANCE.NS", "IN", 0.75, True, 0.9, "LOW", 0.002),
    ]

    equities: list[EquityFactorSignal] = []
    credits: list[CreditIssuerSignal] = []
    for sid, tkr, mkt, cov, dq, alpha, tier, pd_val in eq_specs:
        equities.append(
            EquityFactorSignal(
                as_of_date=date(2026, 11, 30),
                security_id=sid,
                ticker=tkr,
                company_name=f"{tkr} Corp",
                market=mkt,
                canonical_sector="Technology",
                factor_coverage_pct=cov,
                composite_alpha_z=alpha,
                dq_passed=dq,
            )
        )
        credits.append(
            CreditIssuerSignal(
                as_of_date=date(2026, 11, 30),
                security_id=sid,
                ticker=tkr,
                company_name=f"{tkr} Corp",
                market=mkt,
                distress_tier=tier,
                pd_12m=pd_val,
                distance_to_default=5.0 if pd_val is not None else None,
                dq_passed=tier is not None,
            )
        )

    return SignalBusSnapshot(
        macro_regions=[
            MacroRegionSignal(
                as_of_date=date(2026, 10, 1),
                region_code="USA",
                region_name="United States",
                cycle_level=0.4,
                cycle_velocity=0.1,
                phase_angle_deg=45.0,
                amplitude=0.8,
                phase_label="Mid Expansion",
                rec_prob_12m=0.15,
                forecast_path=[
                    MacroForecastPoint(
                        forecast_origin_date=date(2026, 10, 1),
                        target_date=date(2026, 11, 1),
                        horizon_months=1,
                        cycle_level_pred=0.45,
                        cycle_velocity_pred=0.08,
                        phase_angle_pred=48.0,
                        amplitude_pred=0.8,
                        phase_label_pred="Mid Expansion",
                    )
                ],
            )
        ],
        etfs=etfs,
        equities=equities,
        credit_issuers=credits,
        credit_spreads=[
            CreditSpreadPoint(
                trade_date=date(2026, 12, 3),
                hy_oas_bps=320.0,
                ig_oas_bps=95.0,
                moodys_baa_10y_bps=175.0,
                moodys_aaa_10y_bps=80.0,
                spread_regime="NEUTRAL",
            )
        ],
        health=[
            SpokeHealthStatus(spoke_name="Macro", dataset_table="signals_macro.v1_cycle_phase_monthly", as_of_date=date(2026, 10, 1), row_count=1, dq_pass_count=1, status="LIVE"),
            SpokeHealthStatus(spoke_name="Equity", dataset_table="signals_equity.v1_fundamental_factors", as_of_date=date(2026, 11, 30), row_count=12, dq_pass_count=11, status="LIVE"),
            SpokeHealthStatus(spoke_name="Credit", dataset_table="signals_credit.v1_default_risk", as_of_date=date(2026, 11, 30), row_count=12, dq_pass_count=11, status="LIVE"),
            SpokeHealthStatus(spoke_name="ETFs", dataset_table="signals_market.v1_etf_universe", as_of_date=date(2026, 12, 4), row_count=10, dq_pass_count=9, status="LIVE"),
        ],
        source_mode="LIVE",
    )


def test_bq_client_offline_parsing_uses_create_bqstorage_false() -> None:
    fake_bq = _FakeBQClient()
    client = BigQuerySignalBusClient(project_id="an8rok-labs", bq_client=fake_bq)
    snap = client.fetch_snapshot()

    assert snap.source_mode == "LIVE"
    assert snap.live_spoke_count == 4
    assert len(snap.macro_regions) == 2
    assert len(snap.macro_regions[0].forecast_path) >= 0
    assert len(snap.etfs) == 2
    assert snap.etfs[0].top_sector is None  # NaN cleaned cleanly
    assert snap.equities[0].factor_coverage_pct == pytest.approx(90.0)
    assert len(fake_bq.bqstorage_flags) > 0
    assert all(flag is False for flag in fake_bq.bqstorage_flags)


def test_bq_client_degrades_gracefully_on_partial_and_full_failure() -> None:
    partial_bq = _FakeBQClient(fail_tables={"v1_etf_universe"})
    snap_partial = BigQuerySignalBusClient(bq_client=partial_bq).fetch_snapshot()
    assert snap_partial.source_mode == "DEGRADED"
    assert snap_partial.live_spoke_count == 3

    offline = SignalBusSnapshot.offline_fallback("Simulated outage")
    assert offline.source_mode == "OFFLINE"
    assert offline.live_spoke_count == 0
    assert offline.total_bus_assets == 0


def test_bq_etf_prices_and_engine_source_map() -> None:
    fake_bq = _FakeBQClient()
    prices, sources = fetch_price_history_with_source(
        tickers=("VTI",),
        max_years=2,
        use_bq_etf_cache=True,
        bq_client=fake_bq,
    )
    assert list(prices.columns) == ["VTI", "SPY"]
    assert len(prices) == 60
    assert sources == {"VTI": "bigquery", "SPY": "bigquery"}


def test_credit_veto_tiers_enforce_hierarchy_and_unscored_rule() -> None:
    assert credit_tier_is_vetoed("DISTRESSED", "NONE") is False
    assert credit_tier_is_vetoed("UNSCORED", "NONE") is False

    assert credit_tier_is_vetoed("DISTRESSED", "DISTRESSED") is True
    assert credit_tier_is_vetoed("UNSCORED", "DISTRESSED") is True
    assert credit_tier_is_vetoed("ELEVATED", "DISTRESSED") is False

    assert credit_tier_is_vetoed("ELEVATED", "ELEVATED") is True
    assert credit_tier_is_vetoed("WATCH", "ELEVATED") is False
    assert credit_tier_is_vetoed("UNSCORED", "ELEVATED") is True

    assert credit_tier_is_vetoed("WATCH", "WATCH") is True
    assert credit_tier_is_vetoed("LOW", "WATCH") is False


def test_subtractive_funnel_all_five_stages_and_pure_core_mode() -> None:
    snap = _build_synthetic_snapshot()

    # Full US + India funnel with ELEVATED veto, 50% coverage, XOM excluded, Top 2 satellites
    res = evaluate_universe_funnel(
        snapshot=snap,
        eligible_asset_classes=["Equities", "Sovereign Bonds", "Credit", "Real Assets", "Cash"],
        eligible_markets=["US", "India"],
        min_factor_coverage_pct=50.0,
        credit_veto_tier="ELEVATED",
        excluded_tickers=["XOM"],
        max_satellite_holdings=2,
        satellite_sleeve_cap_pct=20.0,
    )
    assert len(res.stages) == 5
    assert res.stages[0].total_count == 22  # 10 ETFs + 12 Equities
    assert res.stages[1].total_count >= res.stages[2].total_count >= res.stages[3].total_count >= res.stages[4].total_count

    audit = res.audit_by_ticker()
    assert audit["BADETF"].dropped_at_stage == "Stage 2: Data Integrity"
    assert audit["DQFAIL"].dropped_at_stage == "Stage 2: Data Integrity"
    assert audit["LOWCOV"].dropped_at_stage == "Stage 2: Data Integrity"
    assert audit["DDD"].dropped_at_stage == "Stage 3: Credit Distress Veto"
    assert audit["EEE"].dropped_at_stage == "Stage 3: Credit Distress Veto"
    assert audit["UNSC"].dropped_at_stage == "Stage 3: Credit Distress Veto"
    assert audit["XOM"].dropped_at_stage == "Stage 4: Exclusions & Sleeve Cap"
    assert len(res.selected_satellites) == 2
    assert [s.ticker for s in res.selected_satellites] == ["AAA", "BBB"]  # Top 2 by alpha_z
    assert len(res.eligible_bench_equities) > 0

    # Pure Core-ETF mode when max_satellite_holdings = 0
    pure_core = evaluate_universe_funnel(
        snapshot=snap,
        max_satellite_holdings=0,
        satellite_sleeve_cap_pct=20.0,
    )
    assert len(pure_core.selected_satellites) == 0
    assert len(pure_core.core_etfs) > 0


def test_seven_presets_and_max_universe_and_glidepath() -> None:
    snap = _build_synthetic_snapshot()
    assert len(PERSONA_PRESETS) == 7

    # Brand-new client max-universe profile starts completely unfiltered on Stage 1 & Stage 3
    max_prof = create_default_max_universe_profile()
    assert max_prof.credit_veto_tier == "NONE"
    assert max_prof.min_factor_coverage_pct == 0.0
    assert max_prof.max_satellite_holdings == 20
    assert len(max_prof.eligible_asset_classes) == 5
    assert len(max_prof.eligible_markets) == 4

    # All 7 presets produce valid funnels & glidepaths
    for preset in PERSONA_PRESETS:
        p = preset.profile
        funnel = evaluate_universe_funnel(
            snapshot=snap,
            eligible_asset_classes=p.eligible_asset_classes,
            eligible_markets=p.eligible_markets,
            min_factor_coverage_pct=p.min_factor_coverage_pct,
            credit_veto_tier=p.credit_veto_tier,
            excluded_tickers=p.excluded_tickers,
            max_satellite_holdings=p.max_satellite_holdings,
            satellite_sleeve_cap_pct=p.satellite_sleeve_cap_pct,
        )
        assert funnel.stages[0].total_count == snap.total_bus_assets
        assert len(funnel.core_etfs) >= 1

        gp = compute_risk_glidepath(p)
        assert not gp.empty
        if p.horizon_type == "PERPETUAL":
            # Flat perpetual ceiling
            assert np.allclose(gp["max_volatility_pct"].iloc[0], gp["max_volatility_pct"].iloc[-1])
        elif p.glidepath_enabled and p.horizon_years > 3:
            # Finite glidepath de-risks smoothly over time
            assert gp["max_volatility_pct"].iloc[-1] <= gp["max_volatility_pct"].iloc[0] + 1e-6


def test_live_bigquery_signal_bus_smoke() -> None:
    """Live BigQuery smoke check verifying all 4 Gold datasets hydrate cleanly (skips if offline)."""
    snap = BigQuerySignalBusClient().fetch_snapshot()
    if snap.source_mode == "OFFLINE":
        pytest.skip("BigQuery network/credentials unavailable in current test environment")
    assert snap.source_mode == "LIVE", f"Expected all 4 spokes LIVE, got: {snap.health}"
    assert snap.live_spoke_count == 4
    assert len(snap.macro_regions) == 13
    assert len(snap.etfs) == 28
    assert len(snap.equities) == 192
    assert len(snap.credit_issuers) == 192
    assert len(snap.credit_spreads) > 1000
    assert snap.total_bus_assets == 220
