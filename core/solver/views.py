"""Glass-box 4-Spoke Signal-to-View translator and numerically stable Black-Litterman math."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.engine.contracts import DEFAULT_LIQUID_TICKERS, ConstraintSpec
from core.engine.optimizer import _project_bounded_simplex_arrays
from core.signals.contracts import SignalBusSnapshot
from core.solver.contracts import SignalView

DEFAULT_TAU = 0.05

# Regional ETF region_code fallback mapping onto the 13 Gold Macro region codes.
_ETF_TO_MACRO_REGION: dict[str, str] = {
    "USA": "USA",
    "IND": "IND",
    "CAN": "CAN",
    "DEU": "DEU",
    "FRA": "FRA",
    "GBR": "GBR",
    "JPN": "JPN",
    "KOR": "KOR",
    "BRA": "BRA",
    "CHN": "CHN",
    "G4E": "G4E",
    "G20": "G20",
    "GLOBAL_SYNC": "GLOBAL_SYNC",
    "DEV_EX_US": "G4E",
    "EM": "G20",
    "GLOBAL_EX_US": "G20",
}

# Cycle phase baseline annualized return tilt (before momentum, recession penalty, and TAA scaling).
_PHASE_TILT_MAP: dict[str, float] = {
    "Initial Recovery": 0.015,
    "Early Upswing": 0.014,
    "Mid Expansion": 0.010,
    "Late Upswing / Peak": 0.002,
    "Early Slowdown": -0.006,
    "Late Slowdown / Stagnation": -0.013,
    "Accelerating Contraction": -0.020,
    "Deep Contraction / Trough": -0.006,
}

_SOVEREIGN_DURATION_TICKERS: frozenset[str] = frozenset({"IEF", "TLT", "SHY", "TIP", "BND", "AGG"})
_SAFE_HAVEN_TICKERS: frozenset[str] = frozenset({"GLD"})


def infer_risk_aversion_delta(spec: ConstraintSpec) -> float:
    """Map compiled IPS volatility ceiling to an economically grounded risk aversion delta."""
    if spec.max_volatility is None:
        return 2.5
    if spec.max_volatility <= 0.11:
        return 3.5
    if spec.max_volatility <= 0.16:
        return 2.75
    return 2.25


def _is_liquid_ticker(ticker: str, meta: dict[str, Any], spec: ConstraintSpec) -> bool:
    if meta.get("is_liquid") is not None:
        return bool(meta["is_liquid"])
    cls = str(meta.get("ips_asset_class", ""))
    return ticker in set(spec.liquid_tickers) or ticker in set(DEFAULT_LIQUID_TICKERS) or cls in {
        "Cash",
        "Sovereign Bonds",
    }


def _is_satellite_ticker(ticker: str, meta: dict[str, Any]) -> bool:
    if meta.get("is_satellite") is not None:
        return bool(meta["is_satellite"])
    return str(meta.get("asset_type", "")).upper() == "EQUITY"


def build_policy_prior_weights(
    tickers: list[str],
    asset_metadata: dict[str, dict[str, Any]],
    spec: ConstraintSpec,
) -> dict[str, float]:
    """Construct clean, economically grounded equilibrium/policy SAA weights respecting IPS sleeves.

    Anchors sleeve budgets to the client's volatility profile so Reverse MVO implied returns
    Pi = rf + delta * Sigma * w_prior land in realistic ranges (~3-5% Cash/Bonds, ~7-10% Equities).
    """
    n = len(tickers)
    if n == 0:
        return {}
    lows, highs = spec.resolve_bounds(tickers)
    excluded = set(spec.excluded_tickers)

    # Risk-tier baseline sleeve targets (will be normalized across asset classes present in basket).
    max_vol = spec.max_volatility if spec.max_volatility is not None else 0.16
    if max_vol <= 0.11:
        sleeve_targets = {
            "Equities": 0.25,
            "Sovereign Bonds": 0.35,
            "Credit": 0.15,
            "Real Assets": 0.05,
            "Cash": 0.20,
        }
    elif max_vol <= 0.16:
        sleeve_targets = {
            "Equities": 0.55,
            "Sovereign Bonds": 0.20,
            "Credit": 0.08,
            "Real Assets": 0.07,
            "Cash": 0.10,
        }
    else:
        sleeve_targets = {
            "Equities": 0.72,
            "Sovereign Bonds": 0.11,
            "Credit": 0.06,
            "Real Assets": 0.06,
            "Cash": 0.05,
        }

    # Group active tickers by canonical IPS asset class and Core vs. Satellite.
    by_class: dict[str, list[int]] = {}
    sat_indices: list[int] = []
    core_eq_indices: list[int] = []
    liq_indices: list[int] = []

    for idx, tkr in enumerate(tickers):
        if tkr in excluded or highs[idx] <= 1e-12:
            continue
        meta = asset_metadata.get(tkr, {})
        ac = str(meta.get("ips_asset_class") or ("Cash" if tkr in {"SHV", "SGOV", "BIL"} else ("Sovereign Bonds" if tkr in _SOVEREIGN_DURATION_TICKERS else ("Real Assets" if tkr in {"GLD", "PDBC", "VNQ"} else ("Credit" if tkr in {"HYG", "LQD"} else "Equities")))))
        by_class.setdefault(ac, []).append(idx)
        if _is_liquid_ticker(tkr, meta, spec):
            liq_indices.append(idx)
        if ac == "Equities":
            if _is_satellite_ticker(tkr, meta):
                sat_indices.append(idx)
            else:
                core_eq_indices.append(idx)

    present_classes = list(by_class.keys())
    if not present_classes:
        equal = _project_bounded_simplex_arrays(np.full(n, 1.0 / n), lows, highs)
        return {t: float(w) for t, w in zip(tickers, equal)}

    raw_w = np.zeros(n, dtype=float)
    total_target = sum(sleeve_targets.get(ac, 0.10) for ac in present_classes)
    for ac in present_classes:
        ac_budget = sleeve_targets.get(ac, 0.10) / max(total_target, 1e-12)
        idxs = by_class[ac]
        if ac == "Equities" and sat_indices and core_eq_indices:
            sat_cap = min(max(spec.satellite_sleeve_cap_pct / 100.0, 0.0), ac_budget * 0.50)
            core_budget = max(ac_budget - sat_cap, 0.0)
            for i in core_eq_indices:
                raw_w[i] = core_budget / len(core_eq_indices)
            for i in sat_indices:
                raw_w[i] = sat_cap / len(sat_indices)
        else:
            for i in idxs:
                raw_w[i] = ac_budget / len(idxs)

    # Enforce satellite sleeve ceiling in the prior before simplex projection.
    sat_cap_frac = max(spec.satellite_sleeve_cap_pct / 100.0, 0.0)
    if sat_indices and raw_w[sat_indices].sum() > sat_cap_frac + 1e-9:
        excess = float(raw_w[sat_indices].sum() - sat_cap_frac)
        scale = sat_cap_frac / max(float(raw_w[sat_indices].sum()), 1e-12)
        raw_w[sat_indices] *= scale
        non_sat = [i for i in range(n) if i not in set(sat_indices) and highs[i] > 1e-12]
        if non_sat:
            non_sat_sum = float(raw_w[non_sat].sum())
            if non_sat_sum > 1e-12:
                raw_w[non_sat] += excess * (raw_w[non_sat] / non_sat_sum)
            else:
                raw_w[non_sat] += excess / len(non_sat)

    # Ensure liquidity floor is respected in the equilibrium prior when liquid tickers exist.
    if liq_indices and spec.min_liquidity_pct > 1e-9:
        liq_sum = float(raw_w[liq_indices].sum())
        max_liq_cap = float(highs[liq_indices].sum())
        target_liq = min(spec.min_liquidity_pct, max_liq_cap)
        if liq_sum < target_liq - 1e-9:
            deficit = target_liq - liq_sum
            if liq_sum > 1e-12:
                raw_w[liq_indices] += deficit * (raw_w[liq_indices] / liq_sum)
            else:
                raw_w[liq_indices] += deficit / len(liq_indices)
            non_liq = [i for i in range(n) if i not in set(liq_indices) and raw_w[i] > 0]
            non_liq_sum = float(raw_w[non_liq].sum())
            if non_liq and non_liq_sum > 1e-12:
                raw_w[non_liq] *= max(0.0, (1.0 - target_liq) / non_liq_sum)

    projected = _project_bounded_simplex_arrays(raw_w, lows, highs)
    return {t: float(w) for t, w in zip(tickers, projected)}


def compute_reverse_mvo_prior(
    cov_ann: pd.DataFrame,
    prior_weights: dict[str, float],
    risk_aversion_delta: float,
    rf: float,
) -> dict[str, float]:
    """Compute exact Reverse MVO equilibrium expected returns: Pi = rf + delta * Sigma * w_prior."""
    tickers = list(cov_ann.index)
    w = np.array([float(prior_weights.get(t, 0.0)) for t in tickers], dtype=float)
    sigma = cov_ann.to_numpy(dtype=float)
    pi = rf + float(risk_aversion_delta) * (sigma @ w)
    return {t: float(val) for t, val in zip(tickers, pi)}


def translate_signals_to_views(
    tickers: list[str],
    asset_metadata: dict[str, dict[str, Any]],
    snapshot: SignalBusSnapshot | None,
    spec: ConstraintSpec,
    implied_pi: dict[str, float],
    cov_ann: pd.DataFrame,
    tau: float = DEFAULT_TAU,
) -> list[SignalView]:
    """Translate live 4-Spoke BigQuery signals into bounded, auditable Black-Litterman SignalViews."""
    if (
        snapshot is None
        or snapshot.source_mode == "OFFLINE"
        or spec.taa_tilt_budget_pct <= 0.0
    ):
        return []

    excluded = set(spec.excluded_tickers)
    active_tickers = [t for t in tickers if t not in excluded]
    if not active_tickers:
        return []

    # Scale view intensity smoothly with the client's TAA tilt budget (10% = 1.0x reference).
    taa_scale = min(max(spec.taa_tilt_budget_pct / 10.0, 0.0), 1.5)
    sigma_df = cov_ann.reindex(index=tickers, columns=tickers).fillna(0.0)
    sigma_np = sigma_df.to_numpy(dtype=float)
    idx_map = {t: i for i, t in enumerate(tickers)}

    def _p_variance(p_weights: dict[str, float]) -> float:
        p = np.zeros(len(tickers), dtype=float)
        for sym, w_val in p_weights.items():
            if sym in idx_map:
                p[idx_map[sym]] = float(w_val)
        return max(float(p @ sigma_np @ p), 1e-6)

    views: list[SignalView] = []
    view_counter = 1

    # ------------------------------------------------------------------
    # Spoke 1: Global Macro Cycle Views (Regional ETFs + Defensive Hedges)
    # ------------------------------------------------------------------
    macro_by_code = {r.region_code: r for r in snapshot.macro_regions}
    etf_by_ticker = {e.ticker: e for e in snapshot.etfs}

    for tkr in active_tickers:
        etf = etf_by_ticker.get(tkr)
        meta = asset_metadata.get(tkr, {})
        ips_ac = etf.ips_asset_class if etf is not None else str(meta.get("ips_asset_class", ""))
        if ips_ac != "Equities" or _is_satellite_ticker(tkr, meta):
            continue

        raw_region = (etf.region_code if etf is not None else str(meta.get("region_code", ""))).upper()
        macro_code = _ETF_TO_MACRO_REGION.get(raw_region)
        if not macro_code or macro_code not in macro_by_code:
            continue

        reg = macro_by_code[macro_code]
        phase_tilt = _PHASE_TILT_MAP.get(reg.phase_label, 0.0)
        mom_tilt = 0.012 * float(np.clip(reg.cycle_velocity, -1.0, 1.0))
        rec_penalty = -0.022 * max(float(reg.rec_prob_12m) - 0.20, 0.0)
        raw_tilt = float(np.clip(phase_tilt + mom_tilt + rec_penalty, -0.025, 0.025))
        scaled_tilt = float(np.clip(raw_tilt * min(taa_scale, 1.25), -0.030, 0.030))

        if abs(scaled_tilt) < 0.0012:
            continue

        # Higher Kalman uncertainty lowers view confidence and widens Omega.
        conf = float(np.clip(78.0 - 14.0 * max(reg.kalman_var, 0.0) * 5.0, 52.0, 84.0))
        p_w = {tkr: 1.0}
        p_var = _p_variance(p_w)
        omega = max(tau * p_var * ((100.0 - conf) / max(conf, 15.0)), 1e-7)
        q_ann = float(implied_pi.get(tkr, 0.06) + scaled_tilt)
        direction = "Constructive" if scaled_tilt > 0 else "Cautious"
        views.append(
            SignalView(
                view_id=f"V{view_counter:02d}",
                source_spoke="MACRO",
                target_tickers=[tkr],
                weights_p=p_w,
                expected_return_q_ann=q_ann,
                confidence_pct=round(conf, 1),
                omega_variance=float(omega),
                rationale=(
                    f"{direction} macro cycle view on {tkr} ({reg.region_name}): "
                    f"{reg.phase_label} phase with {scaled_tilt * 10_000:+.0f} bps annualized tilt."
                ),
                raw_signal_summary=(
                    f"{macro_code}: {reg.phase_label}, rec_12m={reg.rec_prob_12m:.0%}, "
                    f"mom={reg.cycle_velocity:+.2f}"
                ),
            )
        )
        view_counter += 1

    # Defensive Sovereign Duration & Gold hedge tilts when US/Global recession risk >= 35%.
    us_macro = macro_by_code.get("USA")
    global_macro = macro_by_code.get("GLOBAL_SYNC")
    anchor_rec = max(
        float(us_macro.rec_prob_12m) if us_macro is not None else 0.0,
        float(global_macro.rec_prob_12m) if global_macro is not None else 0.0,
    )
    if anchor_rec >= 0.35:
        stress_intensity = min((anchor_rec - 0.35) / 0.40, 1.0)
        for tkr in active_tickers:
            if tkr in _SOVEREIGN_DURATION_TICKERS or tkr in _SAFE_HAVEN_TICKERS:
                base_def_tilt = (0.008 + 0.012 * stress_intensity) if tkr in _SOVEREIGN_DURATION_TICKERS else (0.010 + 0.012 * stress_intensity)
                scaled_tilt = float(np.clip(base_def_tilt * min(taa_scale, 1.25), 0.0, 0.025))
                conf = float(np.clip(62.0 + 18.0 * stress_intensity, 60.0, 82.0))
                p_w = {tkr: 1.0}
                omega = max(tau * _p_variance(p_w) * ((100.0 - conf) / max(conf, 15.0)), 1e-7)
                views.append(
                    SignalView(
                        view_id=f"V{view_counter:02d}",
                        source_spoke="MACRO",
                        target_tickers=[tkr],
                        weights_p=p_w,
                        expected_return_q_ann=float(implied_pi.get(tkr, 0.04) + scaled_tilt),
                        confidence_pct=round(conf, 1),
                        omega_variance=float(omega),
                        rationale=(
                            f"Defensive safe-haven duration/hedge tilt on {tkr} ({scaled_tilt * 10_000:+.0f} bps) "
                            f"triggered by elevated US/Global 12M recession probability ({anchor_rec:.0%})."
                        ),
                        raw_signal_summary=f"US/Global rec_prob_12m={anchor_rec:.0%} (>=35% defensive trigger)",
                    )
                )
                view_counter += 1

    # ------------------------------------------------------------------
    # Spoke 3: Macro Credit Spread Regime Views (HYG vs. IEF/LQD)
    # ------------------------------------------------------------------
    if snapshot.credit_spreads and "HYG" in active_tickers:
        latest_sp = snapshot.credit_spreads[-1]
        regime = latest_sp.spread_regime
        hy_bps = latest_sp.hy_oas_bps
        hy_z = latest_sp.hy_oas_z_3y
        anchor_bond = next((b for b in ("IEF", "LQD", "SHY") if b in active_tickers), None)

        is_stressed = regime == "STRESSED" or (hy_z is not None and hy_z >= 1.5)
        is_widening = regime == "WIDENING" or (hy_z is not None and hy_z >= 0.75)

        if is_stressed or is_widening:
            base_cr_tilt = -0.024 if is_stressed else -0.015
            scaled_tilt = float(np.clip(base_cr_tilt * min(taa_scale, 1.25), -0.030, -0.004))
            conf = 82.0 if is_stressed else 72.0
            if anchor_bond is not None:
                # Relative quality view: anchor_bond outperforms HYG by |scaled_tilt|.
                p_w = {anchor_bond: 1.0, "HYG": -1.0}
                pi_rel = float(implied_pi.get(anchor_bond, 0.04) - implied_pi.get("HYG", 0.06))
                q_ann = pi_rel + abs(scaled_tilt)
                targets = [anchor_bond, "HYG"]
                rationale = (
                    f"Credit-quality defensive rotation: prefer {anchor_bond} over HYG "
                    f"by {abs(scaled_tilt) * 10_000:+.0f} bps under {regime} spread regime."
                )
            else:
                p_w = {"HYG": 1.0}
                q_ann = float(implied_pi.get("HYG", 0.06) + scaled_tilt)
                targets = ["HYG"]
                rationale = (
                    f"Reduce high-yield credit carry on HYG ({scaled_tilt * 10_000:+.0f} bps) "
                    f"under {regime} credit spread regime."
                )
            omega = max(tau * _p_variance(p_w) * ((100.0 - conf) / max(conf, 15.0)), 1e-7)
            hy_str = f"{hy_bps:.0f} bps" if hy_bps is not None else "N/A"
            z_str = f"z={hy_z:+.2f}" if hy_z is not None else "z=N/A"
            views.append(
                SignalView(
                    view_id=f"V{view_counter:02d}",
                    source_spoke="CREDIT",
                    target_tickers=targets,
                    weights_p=p_w,
                    expected_return_q_ann=q_ann,
                    confidence_pct=conf,
                    omega_variance=float(omega),
                    rationale=rationale,
                    raw_signal_summary=f"HY OAS {hy_str} ({z_str}, {regime})",
                )
            )
            view_counter += 1
        elif regime == "TIGHT":
            scaled_tilt = float(np.clip(0.006 * min(taa_scale, 1.25), 0.001, 0.012))
            conf = 58.0
            p_w = {"HYG": 1.0}
            omega = max(tau * _p_variance(p_w) * ((100.0 - conf) / max(conf, 15.0)), 1e-7)
            hy_str = f"{hy_bps:.0f} bps" if hy_bps is not None else "N/A"
            z_str = f"z={hy_z:+.2f}" if hy_z is not None else "z=N/A"
            views.append(
                SignalView(
                    view_id=f"V{view_counter:02d}",
                    source_spoke="CREDIT",
                    target_tickers=["HYG"],
                    weights_p=p_w,
                    expected_return_q_ann=float(implied_pi.get("HYG", 0.06) + scaled_tilt),
                    confidence_pct=conf,
                    omega_variance=float(omega),
                    rationale=(
                        f"Modest positive carry tilt on HYG ({scaled_tilt * 10_000:+.0f} bps) "
                        "supported by benign TIGHT US credit spread regime."
                    ),
                    raw_signal_summary=f"HY OAS {hy_str} ({z_str}, {regime})",
                )
            )
            view_counter += 1

    # ------------------------------------------------------------------
    # Spokes 2 x 3: Bottom-Up Equity Alpha minus Credit Risk Views
    # ------------------------------------------------------------------
    eq_by_ticker = {e.ticker: e for e in snapshot.equities}
    cr_by_sid = snapshot.credit_by_security_id()
    cr_by_ticker = snapshot.credit_by_ticker()

    for tkr in active_tickers:
        eq = eq_by_ticker.get(tkr)
        if eq is None or eq.composite_alpha_z is None:
            continue

        cr = cr_by_sid.get(eq.security_id) or cr_by_ticker.get(tkr)
        alpha_z = float(np.clip(eq.composite_alpha_z, -3.0, 3.0))
        credit_z = float(cr.credit_risk_z) if (cr is not None and cr.credit_risk_z is not None) else 0.0
        # Penalize elevated issuer default risk z-score without artificially boosting low-risk names.
        credit_penalty = max(credit_z, 0.0) * 0.35
        net_score = alpha_z - credit_penalty
        raw_tilt = float(np.clip(net_score * 0.013, -0.040, 0.040))
        scaled_tilt = float(np.clip(raw_tilt * min(taa_scale, 1.25), -0.040, 0.040))

        if abs(scaled_tilt) < 0.0010:
            continue

        # Inverse coverage uncertainty scaling: sparser factor coverage increases Omega and shrinks toward Pi.
        cov_frac = float(np.clip(eq.factor_coverage_pct / 100.0, 0.20, 1.0))
        conf = float(np.clip(35.0 + 48.0 * cov_frac, 38.0, 85.0))
        p_w = {tkr: 1.0}
        p_var = _p_variance(p_w)
        omega = max(
            (tau * p_var / max(cov_frac**2, 0.04)) * ((100.0 - conf) / max(conf, 15.0)),
            1e-7,
        )
        tier_lbl = cr.distress_tier if cr is not None else "UNSCORED"
        views.append(
            SignalView(
                view_id=f"V{view_counter:02d}",
                source_spoke="EQUITY",
                target_tickers=[tkr],
                weights_p=p_w,
                expected_return_q_ann=float(implied_pi.get(tkr, 0.08) + scaled_tilt),
                confidence_pct=round(conf, 1),
                omega_variance=float(omega),
                rationale=(
                    f"Fundamental alpha view on {tkr} ({scaled_tilt * 10_000:+.0f} bps): "
                    f"alpha Z={alpha_z:+.2f}, credit penalty={credit_penalty:.2f}, "
                    f"coverage={eq.factor_coverage_pct:.0f}%."
                ),
                raw_signal_summary=(
                    f"{eq.market} {eq.canonical_sector}: alpha_z={alpha_z:+.2f}, "
                    f"cov={eq.factor_coverage_pct:.0f}%, credit={tier_lbl}"
                ),
            )
        )
        view_counter += 1

    return views


def compute_black_litterman_posterior(
    cov_ann: pd.DataFrame,
    implied_pi: dict[str, float],
    views: list[SignalView],
    tau: float = DEFAULT_TAU,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Compute numerically stable Black-Litterman posterior (mu_BL, Sigma_BL) using np.linalg.solve.

    Avoids raw covariance matrix inversion by solving the smaller K x K SPD system
    (P * tau * Sigma * P^T + Omega) X = (Q - P * Pi). Returns exact (Pi, Sigma) when views is empty.
    """
    tickers = list(cov_ann.index)
    pi_vec = np.array([float(implied_pi.get(t, 0.0)) for t in tickers], dtype=float)
    sigma = cov_ann.to_numpy(dtype=float)
    sigma = 0.5 * (sigma + sigma.T)

    if not views:
        return (
            {t: float(v) for t, v in zip(tickers, pi_vec)},
            pd.DataFrame(sigma, index=tickers, columns=tickers),
        )

    idx_map = {t: i for i, t in enumerate(tickers)}
    n = len(tickers)
    k = len(views)
    p_mat = np.zeros((k, n), dtype=float)
    q_vec = np.zeros(k, dtype=float)
    omega_diag = np.zeros(k, dtype=float)

    for row_idx, view in enumerate(views):
        for sym, w_val in view.weights_p.items():
            if sym in idx_map:
                p_mat[row_idx, idx_map[sym]] = float(w_val)
        q_vec[row_idx] = float(view.expected_return_q_ann)
        omega_diag[row_idx] = max(float(view.omega_variance), 1e-10)

    tau_sigma = float(tau) * sigma
    omega_mat = np.diag(omega_diag)
    # K x K SPD system: A = P (tau Sigma) P^T + Omega
    a_mat = p_mat @ tau_sigma @ p_mat.T + omega_mat
    a_mat = 0.5 * (a_mat + a_mat.T) + 1e-12 * np.eye(k)

    rhs_mu = q_vec - p_mat @ pi_vec
    sol_mu = np.linalg.solve(a_mat, rhs_mu)
    mu_bl = pi_vec + (tau_sigma @ p_mat.T) @ sol_mu

    rhs_cov = p_mat @ tau_sigma
    sol_cov = np.linalg.solve(a_mat, rhs_cov)
    m_post = tau_sigma - (tau_sigma @ p_mat.T) @ sol_cov
    sigma_bl = sigma + m_post
    sigma_bl = 0.5 * (sigma_bl + sigma_bl.T)

    # Guarantee numerical PSD after floating-point arithmetic.
    eigvals, eigvecs = np.linalg.eigh(sigma_bl)
    eigvals_clipped = np.maximum(eigvals, 1e-10)
    sigma_bl = (eigvecs * eigvals_clipped) @ eigvecs.T
    sigma_bl = 0.5 * (sigma_bl + sigma_bl.T)

    return (
        {t: float(v) for t, v in zip(tickers, mu_bl)},
        pd.DataFrame(sigma_bl, index=tickers, columns=tickers),
    )
