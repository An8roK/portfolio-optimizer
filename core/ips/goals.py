"""Multi-year Goal-Funding Monte Carlo simulator with sequence-of-returns risk and levers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.ips.intake import LiquidityMilestone


@dataclass(frozen=True)
class SensitivityLever:
    """Impact of a single advisory lever on Probability of Goal Success."""

    lever_name: str
    assumption_change: str
    new_success_probability: float
    delta_percentage_points: float


@dataclass(frozen=True)
class GoalSimulationResult:
    """Outputs of a multi-year cash-flow Monte Carlo wealth projection."""

    years: np.ndarray
    percentiles: dict[str, np.ndarray]
    success_probability: float
    shortfall_probability: float
    median_terminal_wealth: float
    p10_terminal_wealth: float
    p90_terminal_wealth: float
    sensitivity_levers: list[SensitivityLever]


def _simulate_wealth_paths(
    initial_wealth: float,
    expected_return: float,
    volatility: float,
    horizon_years: int,
    annual_contribution: float,
    annual_withdrawal: float,
    inflation_rate: float,
    milestones: list[LiquidityMilestone],
    n_paths: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run vectorized annual lognormal wealth paths with inflation-indexed cash flows.

    Returns (paths[n_paths, horizon+1], ever_depleted[n_paths]).
    """
    rng = np.random.default_rng(seed)
    paths = np.zeros((n_paths, horizon_years + 1), dtype=float)
    paths[:, 0] = initial_wealth
    depleted = np.zeros(n_paths, dtype=bool)

    milestone_by_year: dict[int, float] = {}
    for m in milestones:
        if 1 <= m.year <= horizon_years:
            milestone_by_year[m.year] = milestone_by_year.get(m.year, 0.0) + float(m.amount)

    # Geometric Brownian Motion drift adjustment: E[exp(drift + vol*Z)] = 1 + expected_return.
    gross_mu = max(1.0 + expected_return, 0.05)
    drift = np.log(gross_mu) - 0.5 * (volatility**2)
    shocks = rng.standard_normal((n_paths, horizon_years))
    annual_growth_factors = np.exp(drift + volatility * shocks)

    for yr in range(1, horizon_years + 1):
        infl = (1.0 + inflation_rate) ** (yr - 1)
        net_cashflow = (annual_contribution - annual_withdrawal) * infl - milestone_by_year.get(
            yr, 0.0
        )

        # Apply mid-year cash flow timing and sequence-of-returns compounding.
        start_w = paths[:, yr - 1]
        after_return = start_w * annual_growth_factors[:, yr - 1] + net_cashflow
        newly_depleted = after_return <= 0.0
        depleted |= newly_depleted
        paths[:, yr] = np.where(depleted, 0.0, after_return)

    return paths, depleted


def _calc_success_prob(
    paths: np.ndarray,
    depleted: np.ndarray,
    target_terminal_wealth: float,
) -> float:
    terminal = paths[:, -1]
    succeeded = (~depleted) & (terminal >= target_terminal_wealth)
    return float(np.mean(succeeded))


def run_goal_funding_monte_carlo(
    initial_wealth: float,
    expected_return: float,
    volatility: float,
    horizon_years: int,
    annual_contribution: float = 0.0,
    annual_withdrawal: float = 0.0,
    inflation_rate: float = 0.025,
    milestones: list[LiquidityMilestone] | None = None,
    target_terminal_wealth: float = 0.0,
    n_paths: int = 3000,
    seed: int = 42,
) -> GoalSimulationResult:
    """Simulate multi-year goal funding with sequence-of-returns risk and sensitivity levers."""
    ms = milestones or []
    paths, depleted = _simulate_wealth_paths(
        initial_wealth=initial_wealth,
        expected_return=expected_return,
        volatility=volatility,
        horizon_years=horizon_years,
        annual_contribution=annual_contribution,
        annual_withdrawal=annual_withdrawal,
        inflation_rate=inflation_rate,
        milestones=ms,
        n_paths=n_paths,
        seed=seed,
    )

    base_success = _calc_success_prob(paths, depleted, target_terminal_wealth)
    years = np.arange(0, horizon_years + 1)
    percentiles = {
        "p10": np.percentile(paths, 10, axis=0),
        "p25": np.percentile(paths, 25, axis=0),
        "p50": np.percentile(paths, 50, axis=0),
        "p75": np.percentile(paths, 75, axis=0),
        "p90": np.percentile(paths, 90, axis=0),
    }

    # Evaluate four actionable advisory levers to help resolve goal shortfalls.
    lever_configs = [
        (
            "Increase Annual Savings",
            "+20% annual contribution (+$15k min)",
            dict(
                expected_return=expected_return,
                volatility=volatility,
                horizon_years=horizon_years,
                annual_contribution=max(annual_contribution * 1.20, annual_contribution + 15_000.0),
                annual_withdrawal=annual_withdrawal,
            ),
        ),
        (
            "Reduce Annual Spending",
            "-15% annual withdrawals",
            dict(
                expected_return=expected_return,
                volatility=volatility,
                horizon_years=horizon_years,
                annual_contribution=annual_contribution,
                annual_withdrawal=annual_withdrawal * 0.85,
            ),
        ),
        (
            "Extend Time Horizon",
            "+3 additional years",
            dict(
                expected_return=expected_return,
                volatility=volatility,
                horizon_years=horizon_years + 3,
                annual_contribution=annual_contribution,
                annual_withdrawal=annual_withdrawal,
            ),
        ),
        (
            "Moderate Risk-Budget Shift",
            "+1.2% return / +2.5% volatility",
            dict(
                expected_return=expected_return + 0.012,
                volatility=volatility + 0.025,
                horizon_years=horizon_years,
                annual_contribution=annual_contribution,
                annual_withdrawal=annual_withdrawal,
            ),
        ),
    ]

    levers: list[SensitivityLever] = []
    for name, desc, params in lever_configs:
        alt_paths, alt_dep = _simulate_wealth_paths(
            initial_wealth=initial_wealth,
            inflation_rate=inflation_rate,
            milestones=ms,
            n_paths=min(n_paths, 1500),
            seed=seed,
            **params,
        )
        alt_prob = _calc_success_prob(alt_paths, alt_dep, target_terminal_wealth)
        levers.append(
            SensitivityLever(
                lever_name=name,
                assumption_change=desc,
                new_success_probability=alt_prob,
                delta_percentage_points=(alt_prob - base_success) * 100.0,
            )
        )

    terminal = paths[:, -1]
    return GoalSimulationResult(
        years=years,
        percentiles=percentiles,
        success_probability=base_success,
        shortfall_probability=1.0 - base_success,
        median_terminal_wealth=float(np.percentile(terminal, 50)),
        p10_terminal_wealth=float(np.percentile(terminal, 10)),
        p90_terminal_wealth=float(np.percentile(terminal, 90)),
        sensitivity_levers=levers,
    )
