"""Pure-Python BigQuery Signal Bus reader (read-only against the 4 Gold datasets in US)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import os
import re
from typing import Any, Protocol
import warnings

import pandas as pd

from core.signals.contracts import (
    CreditIssuerSignal,
    CreditSpreadPoint,
    EquityFactorSignal,
    EtfSignal,
    MacroForecastPoint,
    MacroRegionSignal,
    SignalBusSnapshot,
    SpokeHealthStatus,
    SpokeStatus,
)

DEFAULT_GCP_PROJECT_ID = "an8rok-labs"
DEFAULT_BQ_LOCATION = "US"
_SAFE_TICKER_RE = re.compile(r"^[A-Z0-9.\-^=]{1,16}$")


class BigQueryQueryJob(Protocol):
    """Minimal protocol satisfied by google.cloud.bigquery.QueryJob and offline test fakes."""

    def to_dataframe(self, *, create_bqstorage_client: bool = False) -> pd.DataFrame: ...


class BigQueryClientProtocol(Protocol):
    """Minimal injectable client protocol for deterministic offline testing."""

    def query(self, query: str, *, location: str = DEFAULT_BQ_LOCATION) -> BigQueryQueryJob: ...


class BigQuerySignalBusClient:
    """Read-only client reading exclusively from the 4 Gold BigQuery Signal Bus datasets."""

    def __init__(
        self,
        project_id: str | None = None,
        location: str = DEFAULT_BQ_LOCATION,
        bq_client: BigQueryClientProtocol | Any | None = None,
    ) -> None:
        self.project_id = (
            project_id
            or os.getenv("GCP_PROJECT_ID")
            or os.getenv("GOOGLE_CLOUD_PROJECT")
            or DEFAULT_GCP_PROJECT_ID
        ).strip()
        self.location = location
        self._bq_client = bq_client

    def _get_client(self) -> Any:
        if self._bq_client is not None:
            return self._bq_client
        from google.cloud import bigquery

        self._bq_client = bigquery.Client(project=self.project_id, location=self.location)
        return self._bq_client

    def _run_df(self, sql: str) -> pd.DataFrame:
        """Execute a read-only SQL query using REST pagination (create_bqstorage_client=False)."""
        client = self._get_client()
        job = client.query(sql, location=self.location)
        with warnings.catch_warnings():
            # google-cloud-bigquery>=3.47 emits PendingDeprecationWarning for to_dataframe();
            # keep pure google-cloud-bigquery + create_bqstorage_client=False without extra deps.
            warnings.filterwarnings(
                "ignore",
                category=PendingDeprecationWarning,
                module=r"google\.cloud\.bigquery",
            )
            return job.to_dataframe(create_bqstorage_client=False)

    def _fetch_macro(self) -> tuple[list[MacroRegionSignal], SpokeHealthStatus]:
        table_phase = f"`{self.project_id}.signals_macro.v1_cycle_phase_monthly`"
        table_fcst = f"`{self.project_id}.signals_macro.v1_cycle_forecast_monthly`"

        sql_phase = f"""
            SELECT
                as_of_date, region_code, region_name, is_aggregate, benchmark_etf,
                cycle_level, cycle_velocity, phase_angle_deg, amplitude, phase_label,
                inflation_z, kalman_var, recession_prob, rec_prob_3m, rec_prob_6m,
                rec_prob_12m, rec_prob_18m, global_sync_index, model_version
            FROM {table_phase}
            QUALIFY ROW_NUMBER() OVER (PARTITION BY region_code ORDER BY as_of_date DESC) = 1
            ORDER BY region_code
        """
        sql_fcst = f"""
            SELECT
                forecast_origin_date, target_date, horizon_months, region_code,
                cycle_level_pred, cycle_velocity_pred, phase_angle_pred, amplitude_pred,
                phase_label_pred, forecast_std, level_ci_low, level_ci_high
            FROM {table_fcst}
            WHERE forecast_origin_date = (SELECT MAX(forecast_origin_date) FROM {table_fcst})
            ORDER BY region_code, horizon_months
        """
        try:
            df_phase = self._run_df(sql_phase)
            df_fcst = self._run_df(sql_fcst)

            fcst_by_region: dict[str, list[MacroForecastPoint]] = {}
            for row in df_fcst.to_dict(orient="records"):
                code = str(row.get("region_code", "")).strip().upper()
                fcst_by_region.setdefault(code, []).append(MacroForecastPoint.model_validate(row))

            regions: list[MacroRegionSignal] = []
            for row in df_phase.to_dict(orient="records"):
                code = str(row.get("region_code", "")).strip().upper()
                row["forecast_path"] = fcst_by_region.get(code, [])
                regions.append(MacroRegionSignal.model_validate(row))

            max_dt = max((r.as_of_date for r in regions), default=None)
            status: SpokeStatus = "LIVE" if regions else "DEGRADED"
            health = SpokeHealthStatus(
                spoke_name="Macro Cycle",
                dataset_table="signals_macro.v1_cycle_phase_monthly",
                as_of_date=max_dt,
                row_count=len(regions),
                dq_pass_count=len(regions),
                status=status,
                message=f"{len(regions)} regions + {len(df_fcst)} forecast steps",
            )
            return regions, health
        except Exception as exc:
            return [], SpokeHealthStatus(
                spoke_name="Macro Cycle",
                dataset_table="signals_macro.v1_cycle_phase_monthly",
                status="OFFLINE",
                message=str(exc)[:180],
            )

    def _fetch_equities(self) -> tuple[list[EquityFactorSignal], SpokeHealthStatus]:
        table = f"`{self.project_id}.signals_equity.v1_fundamental_factors`"
        sql = f"""
            SELECT
                as_of_date, price_date, security_id, ticker, company_name, market,
                exchange, currency, canonical_sector, analysis_template, global_usd_cap_tier,
                market_cap_usd, close_price, beta_blume, beta_raw, beta_r_squared,
                cost_of_equity, wacc, pe_ratio, pb_ratio, ev_to_ebitda,
                roic_minus_wacc, roe_minus_ke, piotroski_pct, sloan_accruals_ratio,
                cfo_to_ebitda, value_z, quality_z, fcf_integrity_z,
                composite_alpha_z, composite_alpha_pct_rank, factor_coverage_pct,
                dq_passed, dq_ttm_error_count, dq_ttm_warning_count
            FROM {table}
            ORDER BY market, ticker
        """
        try:
            df = self._run_df(sql)
            rows = [EquityFactorSignal.model_validate(r) for r in df.to_dict(orient="records")]
            dq_pass = sum(1 for r in rows if r.dq_passed)
            max_dt = max((r.as_of_date for r in rows if r.as_of_date is not None), default=None)
            status: SpokeStatus = "LIVE" if rows else "DEGRADED"
            health = SpokeHealthStatus(
                spoke_name="Equity Factors",
                dataset_table="signals_equity.v1_fundamental_factors",
                as_of_date=max_dt,
                row_count=len(rows),
                dq_pass_count=dq_pass,
                status=status,
                message=f"{len(rows)} equities ({dq_pass} DQ pass)",
            )
            return rows, health
        except Exception as exc:
            return [], SpokeHealthStatus(
                spoke_name="Equity Factors",
                dataset_table="signals_equity.v1_fundamental_factors",
                status="OFFLINE",
                message=str(exc)[:180],
            )

    def _fetch_credit(
        self,
    ) -> tuple[list[CreditIssuerSignal], list[CreditSpreadPoint], SpokeHealthStatus]:
        table_issuers = f"`{self.project_id}.signals_credit.v1_default_risk`"
        table_spreads = f"`{self.project_id}.signals_credit.v1_market_spreads`"

        sql_issuers = f"""
            SELECT
                as_of_date, security_id, ticker, company_name, market, currency,
                canonical_sector, scoring_method, is_template_guarded,
                pd_12m, pd_12m_fundamental, pd_12m_merton, distance_to_default,
                equity_vol_252d, expected_credit_loss_1y, distress_tier,
                credit_risk_z, shadow_notch, shadow_rating, p_ig,
                fundamental_feature_coverage_pct, merton_status, dq_passed
            FROM {table_issuers}
            ORDER BY market, ticker
        """
        sql_spreads = f"""
            SELECT
                trade_date, hy_oas_bps, ig_oas_bps, bbb_oas_bps,
                moodys_baa_10y_bps, moodys_aaa_10y_bps, hy_ig_spread_bps,
                baa_aaa_spread_bps, hy_oas_z_1y, hy_oas_pctile_1y,
                hy_oas_z_3y, hy_oas_pctile_3y, ig_oas_z_1y, ig_oas_pctile_1y,
                baa_10y_z_1y, baa_10y_pctile_1y, baa_10y_z_3y, baa_10y_pctile_3y,
                spread_regime
            FROM {table_spreads}
            ORDER BY trade_date ASC
        """
        try:
            df_issuers = self._run_df(sql_issuers)
            df_spreads = self._run_df(sql_spreads)

            issuers = [
                CreditIssuerSignal.model_validate(r) for r in df_issuers.to_dict(orient="records")
            ]
            spreads = [
                CreditSpreadPoint.model_validate(r) for r in df_spreads.to_dict(orient="records")
            ]
            dq_pass = sum(1 for c in issuers if c.dq_passed)
            issuer_max = max(
                (c.as_of_date for c in issuers if c.as_of_date is not None), default=None
            )
            spread_max = max((s.trade_date for s in spreads), default=None)
            max_dt = max((d for d in (issuer_max, spread_max) if d is not None), default=None)
            status: SpokeStatus = "LIVE" if (issuers or spreads) else "DEGRADED"
            health = SpokeHealthStatus(
                spoke_name="Credit Risk & Spreads",
                dataset_table="signals_credit.v1_default_risk",
                as_of_date=max_dt,
                row_count=len(issuers),
                dq_pass_count=dq_pass,
                status=status,
                message=f"{len(issuers)} issuers · {len(spreads):,} spread days",
            )
            return issuers, spreads, health
        except Exception as exc:
            return [], [], SpokeHealthStatus(
                spoke_name="Credit Risk & Spreads",
                dataset_table="signals_credit.v1_default_risk",
                status="OFFLINE",
                message=str(exc)[:180],
            )

    def _fetch_etfs(self) -> tuple[list[EtfSignal], SpokeHealthStatus]:
        table = f"`{self.project_id}.signals_market.v1_etf_universe`"
        sql = f"""
            SELECT
                as_of_date, ticker, name, asset_class, sub_class, region_code,
                benchmark_symbol, sleeve, latest_close, latest_adj_close, obs_days,
                beta_raw, beta_blume, beta_r_squared, rate_beta_10y, vol_252d,
                return_1m, return_3m, return_1y, return_3y_cagr, sharpe_1y,
                max_drawdown_1y, max_drawdown_3y, expense_ratio, aum_usd,
                dividend_yield, holdings_turnover, pe_ratio, pb_ratio,
                top_sector, top_sector_weight, equity_weight, bond_weight,
                ig_bond_pct, dq_passed, contract_version
            FROM {table}
            ORDER BY asset_class, ticker
        """
        try:
            df = self._run_df(sql)
            etfs = [EtfSignal.model_validate(r) for r in df.to_dict(orient="records")]
            dq_pass = sum(1 for e in etfs if e.dq_passed)
            max_dt = max((e.as_of_date for e in etfs), default=None)
            status: SpokeStatus = "LIVE" if etfs else "DEGRADED"
            health = SpokeHealthStatus(
                spoke_name="Core ETFs & Prices",
                dataset_table="signals_market.v1_etf_universe",
                as_of_date=max_dt,
                row_count=len(etfs),
                dq_pass_count=dq_pass,
                status=status,
                message=f"{len(etfs)} Core ETFs ({dq_pass} DQ pass)",
            )
            return etfs, health
        except Exception as exc:
            return [], SpokeHealthStatus(
                spoke_name="Core ETFs & Prices",
                dataset_table="signals_market.v1_etf_universe",
                status="OFFLINE",
                message=str(exc)[:180],
            )

    def fetch_snapshot(self) -> SignalBusSnapshot:
        """Fetch a complete, graceful-fallback snapshot across all 4 Gold BigQuery spokes."""
        macro_regions, macro_health = self._fetch_macro()
        equities, equity_health = self._fetch_equities()
        credit_issuers, credit_spreads, credit_health = self._fetch_credit()
        etfs, etf_health = self._fetch_etfs()

        health = [macro_health, equity_health, credit_health, etf_health]
        live_count = sum(1 for h in health if h.status == "LIVE")
        if live_count == len(health):
            mode: SpokeStatus = "LIVE"
        elif live_count > 0:
            mode = "DEGRADED"
        else:
            mode = "OFFLINE"

        return SignalBusSnapshot(
            macro_regions=macro_regions,
            etfs=etfs,
            equities=equities,
            credit_issuers=credit_issuers,
            credit_spreads=credit_spreads,
            health=health,
            fetched_at=datetime.now(timezone.utc),
            source_mode=mode,
        )

    def fetch_etf_prices(
        self,
        tickers: list[str] | tuple[str, ...],
        lookback_years: int = 10,
    ) -> pd.DataFrame:
        """Read adjusted close daily price history for matching ETFs from signals_market."""
        clean_tickers = [
            t.strip().upper()
            for t in dict.fromkeys(tickers)
            if _SAFE_TICKER_RE.match(str(t).strip().upper())
        ]
        if not clean_tickers:
            return pd.DataFrame()

        start_dt = (date.today() - timedelta(days=int(lookback_years * 365.25) + 21)).isoformat()
        quoted_list = ", ".join(f"'{t}'" for t in clean_tickers)
        table = f"`{self.project_id}.signals_market.v1_etf_prices_daily`"
        sql = f"""
            SELECT trade_date, ticker, adj_close
            FROM {table}
            WHERE ticker IN ({quoted_list})
              AND trade_date >= DATE '{start_dt}'
            ORDER BY trade_date ASC
        """
        df = self._run_df(sql)
        if df is None or df.empty:
            return pd.DataFrame()

        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
        df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce")
        pivoted = df.pivot_table(
            index="trade_date",
            columns="ticker",
            values="adj_close",
            aggfunc="last",
        )
        pivoted.index = pd.to_datetime(pivoted.index).tz_localize(None)
        pivoted = pivoted.sort_index()
        pivoted.columns.name = None
        return pivoted

    def fetch_macro_history(self, start_date: str = "2019-01-01") -> pd.DataFrame:
        """Read full monthly macro cycle phase history from signals_macro for causal walk-forward replay."""
        clean_start = str(start_date).strip()[:10]
        table = f"`{self.project_id}.signals_macro.v1_cycle_phase_monthly`"
        sql = f"""
            SELECT
                region_code,
                region_name,
                as_of_date AS date,
                phase_label AS cycle_phase,
                cycle_level,
                cycle_velocity AS cycle_momentum,
                phase_angle_deg,
                amplitude,
                inflation_z,
                kalman_var,
                rec_prob_12m AS recession_prob_12m,
                benchmark_etf
            FROM {table}
            WHERE as_of_date >= DATE '{clean_start}'
            ORDER BY as_of_date ASC, region_code ASC
        """
        df = self._run_df(sql)
        if df is None or df.empty:
            return pd.DataFrame(
                columns=[
                    "region_code",
                    "region_name",
                    "date",
                    "cycle_phase",
                    "cycle_level",
                    "cycle_momentum",
                    "phase_angle_deg",
                    "amplitude",
                    "inflation_z",
                    "kalman_var",
                    "recession_prob_12m",
                    "benchmark_etf",
                ]
            )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df["region_code"] = df["region_code"].astype(str).str.strip().str.upper()
        return df.sort_values(["date", "region_code"]).reset_index(drop=True)

    def fetch_credit_spread_history(self, start_date: str = "2019-01-01") -> pd.DataFrame:
        """Read daily US credit spread regime history from signals_credit for causal walk-forward replay."""
        clean_start = str(start_date).strip()[:10]
        table = f"`{self.project_id}.signals_credit.v1_market_spreads`"
        sql = f"""
            SELECT
                trade_date,
                hy_oas_bps,
                ig_oas_bps,
                hy_oas_z_3y,
                spread_regime,
                moodys_baa_10y_bps AS moodys_baa10y_bps
            FROM {table}
            WHERE trade_date >= DATE '{clean_start}'
            ORDER BY trade_date ASC
        """
        df = self._run_df(sql)
        if df is None or df.empty:
            return pd.DataFrame(
                columns=[
                    "trade_date",
                    "hy_oas_bps",
                    "ig_oas_bps",
                    "hy_oas_z_3y",
                    "spread_regime",
                    "moodys_baa10y_bps",
                ]
            )
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.tz_localize(None)
        df["spread_regime"] = df["spread_regime"].fillna("NEUTRAL").astype(str).str.strip().str.upper()
        return df.sort_values("trade_date").reset_index(drop=True)
