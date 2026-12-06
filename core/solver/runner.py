"""High-level solver entrypoints, 6-method horse race runner, and friction-aware trade blotter."""

from __future__ import annotations

from typing import Any

import pandas as pd

from core.engine.contracts import DEFAULT_LIQUID_TICKERS
from core.signals.contracts import SignalBusSnapshot
from core.signals.funnel import UniverseFunnelResult
from core.solver.contracts import (
    HorseRaceResult,
    OptimizationRequest,
    SolverMethod,
    SolverResult,
)
from core.solver.methods import SOLVER_REGISTRY

# Broad regional anchor priority order for Core Equity ETFs so sleeves never slice alphabetically.
_CORE_EQUITY_ANCHOR_PRIORITY: tuple[str, ...] = (
    "VTI",
    "SPY",
    "QQQ",
    "VXUS",
    "VEA",
    "VWO",
    "ACWI",
    "VT",
    "INDA",
    "EWJ",
    "EZU",
    "EWG",
    "EWU",
    "MCHI",
    "EWZ",
    "EWC",
    "EWY",
    "EWQ",
)


def select_mandate_solver_universe(
    funnel_result: UniverseFunnelResult,
    max_assets: int = 24,
) -> list[str]:
    """Deterministically build a balanced multi-asset solver basket from a UniverseFunnelResult.

    Guarantees:
    1. 100% of surviving Fixed Income, Sovereign Bond, Credit, Cash, and Real Asset ETFs are preserved.
    2. Surviving Selected Satellite equities are preserved (up to sleeve room) so EQUITY views fire.
    3. Remaining Core Equity slots are filled by broad regional anchor priority rather than A-Z slicing.
    """
    non_equity_etfs = [
        e for e in funnel_result.core_etfs if e.ips_asset_class != "Equities"
    ]
    equity_etfs = [
        e for e in funnel_result.core_etfs if e.ips_asset_class == "Equities"
    ]
    satellites = list(funnel_result.selected_satellites)

    priority_rank = {tkr: idx for idx, tkr in enumerate(_CORE_EQUITY_ANCHOR_PRIORITY)}
    ordered_eq_etfs = sorted(
        equity_etfs,
        key=lambda e: (priority_rank.get(e.ticker, 999), e.ticker),
    )
    # Keep deterministic non-equity ordering: Cash -> Sovereign Bonds -> Credit -> Real Assets.
    ac_order = {"Cash": 0, "Sovereign Bonds": 1, "Credit": 2, "Real Assets": 3}
    ordered_non_eq = sorted(
        non_equity_etfs,
        key=lambda e: (ac_order.get(e.ips_asset_class, 9), e.ticker),
    )

    cap = max(int(max_assets), len(ordered_non_eq))
    total_available = len(ordered_non_eq) + len(ordered_eq_etfs) + len(satellites)
    if total_available <= cap:
        return list(
            dict.fromkeys(
                [e.ticker for e in ordered_eq_etfs]
                + [e.ticker for e in ordered_non_eq]
                + [q.ticker for q in satellites]
            )
        )

    # 1. Always preserve 100% of surviving defensive/bond/credit/cash/real-asset ETFs.
    selected_non_eq = [e.ticker for e in ordered_non_eq]
    remaining = max(cap - len(selected_non_eq), 0)

    # 2. Reserve balanced slots for Core Equity anchors and top Selected Satellites.
    target_core_eq = min(len(ordered_eq_etfs), 8) if satellites else min(len(ordered_eq_etfs), remaining)
    target_sat = min(len(satellites), max(0, remaining - target_core_eq))
    # Ensure satellites get up to 6-8 slots whenever eligible and room exists.
    if satellites and target_sat < min(len(satellites), 6):
        target_sat = min(len(satellites), 6, remaining)
        target_core_eq = min(len(ordered_eq_etfs), max(0, remaining - target_sat))

    selected_eq = [e.ticker for e in ordered_eq_etfs[:target_core_eq]]
    selected_sat = [q.ticker for q in satellites[:target_sat]]

    # 3. Backfill any spare capacity up to max_assets (Core Equity anchors first, then extra satellites).
    used = len(selected_non_eq) + len(selected_eq) + len(selected_sat)
    if used < cap:
        extra_eq = [e.ticker for e in ordered_eq_etfs[target_core_eq : target_core_eq + (cap - used)]]
        selected_eq.extend(extra_eq)
        used = len(selected_non_eq) + len(selected_eq) + len(selected_sat)
    if used < cap:
        extra_sat = [q.ticker for q in satellites[target_sat : target_sat + (cap - used)]]
        selected_sat.extend(extra_sat)

    return list(dict.fromkeys([*selected_eq, *selected_non_eq, *selected_sat]))


def build_asset_metadata_from_snapshot(
    tickers: list[str],
    snapshot: SignalBusSnapshot | None,
) -> dict[str, dict[str, Any]]:
    """Build per-ticker asset metadata dictionary from a live SignalBusSnapshot (with safe fallbacks)."""
    etf_map = {e.ticker: e for e in snapshot.etfs} if snapshot is not None else {}
    eq_map = {q.ticker: q for q in snapshot.equities} if snapshot is not None else {}
    liq_defaults = set(DEFAULT_LIQUID_TICKERS)

    meta: dict[str, dict[str, Any]] = {}
    for raw_t in tickers:
        t = raw_t.strip().upper()
        if t in etf_map:
            e = etf_map[t]
            ac = e.ips_asset_class
            meta[t] = {
                "asset_type": "ETF",
                "ips_asset_class": ac,
                "region_code": e.region_code,
                "is_satellite": False,
                "is_liquid": (ac in {"Cash", "Sovereign Bonds"}) or (t in liq_defaults),
            }
        elif t in eq_map:
            q = eq_map[t]
            meta[t] = {
                "asset_type": "EQUITY",
                "ips_asset_class": "Equities",
                "region_code": "IND" if q.market == "IN" else "USA",
                "is_satellite": True,
                "is_liquid": False,
            }
        else:
            is_liq = t in liq_defaults
            ac = "Cash" if t in {"SHV", "SGOV", "BIL"} else (
                "Sovereign Bonds" if t in {"IEF", "TLT", "SHY", "TIP", "BND", "AGG"} else (
                    "Credit" if t in {"HYG", "LQD"} else (
                        "Real Assets" if t in {"GLD", "PDBC", "VNQ"} else "Equities"
                    )
                )
            )
            meta[t] = {
                "asset_type": "ETF" if is_liq or ac != "Equities" else "CUSTOM",
                "ips_asset_class": ac,
                "region_code": "USA",
                "is_satellite": False,
                "is_liquid": is_liq,
            }
    return meta


def solve_portfolio(request: OptimizationRequest) -> SolverResult:
    """Dispatch an OptimizationRequest to its registered discrete solver."""
    solver_fn = SOLVER_REGISTRY.get(request.method)
    if solver_fn is None:
        raise ValueError(f"Unsupported solver method: {request.method!r}")
    return solver_fn(request)


def _summarize_constraint_status(res: SolverResult) -> str:
    statuses = {n.status for n in res.constraint_notes}
    if "RELAXED_INFEASIBLE" in statuses:
        return "Relaxed (Infeasible Cap)"
    if "POST_CHECK_FLAG" in statuses:
        return "Flagged (Post-Check)"
    if "BINDING" in statuses:
        return "Compliant (Vol Binding)"
    return "Fully Compliant"


def run_solver_horse_race(
    request: OptimizationRequest,
    methods: list[SolverMethod] | None = None,
) -> HorseRaceResult:
    """Run all 6 (or selected) solvers on the exact same universe and ConstraintSpec."""
    run_methods = methods or list(SolverMethod)
    results: dict[str, SolverResult] = {}
    table_rows: list[dict[str, Any]] = []

    for method in run_methods:
        sub_req = request.model_copy(update={"method": method})
        res = solve_portfolio(sub_req)
        results[method.value] = res
        table_rows.append(
            {
                "Method": res.display_name,
                "Key": method.value,
                "Expected Return": res.expected_return,
                "Volatility": res.annualized_vol,
                "Sharpe": res.sharpe_ratio,
                "Effective N": res.effective_n,
                "Max Weight": res.max_weight,
                "One-Way Turnover": res.turnover_one_way,
                "Est. Friction (bps)": res.est_friction_bps,
                "Constraint Status": _summarize_constraint_status(res),
                "Solve (ms)": res.solve_time_ms,
            }
        )

    return HorseRaceResult(
        primary_method=request.method,
        results=results,
        comparison_table=table_rows,
    )


def build_friction_trade_sheet(
    policy_weights: dict[str, float],
    target_weights: dict[str, float],
    no_trade_buffer_pct: float = 0.5,
    est_slippage_bps: float = 10.0,
    portfolio_value: float = 100_000.0,
) -> pd.DataFrame:
    """Generate a Policy SAA vs. Tactical Optimal rebalance blotter respecting no-trade buffers."""
    all_tickers = sorted(set(policy_weights.keys()) | set(target_weights.keys()))
    buf = max(float(no_trade_buffer_pct), 0.0) / 100.0
    slip_bps = max(float(est_slippage_bps), 0.0)

    rows: list[dict[str, Any]] = []
    for t in all_tickers:
        w_pol = float(policy_weights.get(t, 0.0))
        w_tgt = float(target_weights.get(t, 0.0))
        delta = w_tgt - w_pol
        if abs(delta) < buf:
            action = "HOLD (In Buffer)"
            exec_delta = 0.0
        elif delta > 0:
            action = "BUY"
            exec_delta = delta
        else:
            action = "SELL"
            exec_delta = delta

        trade_dollars = abs(exec_delta) * portfolio_value
        est_cost_bps = abs(exec_delta) * slip_bps
        est_cost_dollars = trade_dollars * (slip_bps / 10_000.0)
        rows.append(
            {
                "Ticker": t,
                "Policy SAA %": w_pol,
                "Optimal Target %": w_tgt,
                "Raw Shift %": delta,
                "Action": action,
                "Executed Shift %": exec_delta,
                "Trade Notional ($)": round(trade_dollars, 2),
                "Est. Slippage (bps)": round(est_cost_bps, 2),
                "Est. Slippage ($)": round(est_cost_dollars, 2),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["Trade Notional ($)", "Ticker"], ascending=[False, True]).reset_index(drop=True)
    return df
