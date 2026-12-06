"""Typed Pydantic v2 contracts for the modular multi-solver portfolio construction layer."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from core.engine.contracts import ConstraintSpec
from core.signals.contracts import SignalBusSnapshot


class SolverMethod(str, Enum):
    """Registered discrete portfolio optimization methods."""

    BL_MVO = "bl_mvo"
    CLASSIC_MVO = "classic_mvo"
    GMV = "gmv"
    RISK_PARITY = "risk_parity"
    HRP = "hrp"
    REVERSE_MVO = "reverse_mvo"


SOLVER_DISPLAY_NAMES: dict[SolverMethod, str] = {
    SolverMethod.BL_MVO: "Black-Litterman MVO (4-Spoke)",
    SolverMethod.CLASSIC_MVO: "Classic Shrinkage MVO",
    SolverMethod.GMV: "Global Min Variance (GMV)",
    SolverMethod.RISK_PARITY: "Risk Parity (ERC)",
    SolverMethod.HRP: "Hierarchical Risk Parity (HRP)",
    SolverMethod.REVERSE_MVO: "Reverse MVO (Policy Equilibrium)",
}

SOLVER_SHORT_DESCRIPTIONS: dict[SolverMethod, str] = {
    SolverMethod.BL_MVO: "Reverse MVO prior tilted by live Macro, Equity, and Credit views via convex MVO.",
    SolverMethod.CLASSIC_MVO: "Ledoit-Wolf shrinkage historical expected returns and covariance via convex MVO.",
    SolverMethod.GMV: "Minimum annualized portfolio variance subject to full IPS constraints.",
    SolverMethod.RISK_PARITY: "Equal Risk Contribution (Spinu convex formulation) balancing volatility risk budgets.",
    SolverMethod.HRP: "Hierarchical clustering and recursive inverse-variance bisection (no covariance inversion).",
    SolverMethod.REVERSE_MVO: "Policy Strategic Asset Allocation weights with implied equilibrium returns (Pi).",
}

SignalSourceSpoke = Literal["MACRO", "CREDIT", "EQUITY"]
EnforcementStatus = Literal["ENFORCED", "BINDING", "POST_CHECK_FLAG", "RELAXED_INFEASIBLE"]


class SignalView(BaseModel):
    """Single glass-box Black-Litterman view translated from a live Signal Bus spoke."""

    view_id: str
    source_spoke: SignalSourceSpoke
    target_tickers: list[str]
    weights_p: dict[str, float]
    expected_return_q_ann: float
    confidence_pct: float = Field(ge=1.0, le=99.0)
    omega_variance: float = Field(gt=0.0)
    rationale: str
    raw_signal_summary: str


class BlackLittermanDiagnostics(BaseModel):
    """Full transparent audit trail from Reverse MVO prior (Pi) to BL posterior (mu_BL)."""

    risk_aversion_delta: float
    tau: float
    prior_weights: dict[str, float]
    implied_returns_pi: dict[str, float]
    posterior_returns_mu: dict[str, float]
    return_deltas: dict[str, float]
    views: list[SignalView] = Field(default_factory=list)
    taa_scale_factor: float = 1.0


class ConstraintEnforcementNote(BaseModel):
    """Audit note describing how an IPS constraint was enforced or flagged by a solver."""

    constraint_name: str
    status: EnforcementStatus
    detail: str


class OptimizationRequest(BaseModel):
    """Complete typed input contract for solving a single method or a 6-method horse race."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tickers: list[str]
    asset_metadata: dict[str, dict[str, Any]] = Field(default_factory=dict)
    returns_df: pd.DataFrame
    risk_free_rate: float = Field(default=0.0425, ge=0.0, le=0.25)
    spec: ConstraintSpec
    method: SolverMethod = Field(default=SolverMethod.BL_MVO)
    signal_snapshot: SignalBusSnapshot | None = None
    current_weights: dict[str, float] | None = None
    policy_prior_weights: dict[str, float] | None = None
    risk_aversion_delta: float | None = Field(default=None, gt=0.1, le=20.0)


class SolverResult(BaseModel):
    """Standardized output produced by every method in SOLVER_REGISTRY."""

    method: SolverMethod
    display_name: str
    weights: dict[str, float]
    expected_return: float
    annualized_vol: float
    sharpe_ratio: float
    effective_n: float
    hhi: float
    max_weight: float
    turnover_one_way: float
    est_friction_bps: float
    risk_contributions: dict[str, float]
    constraint_notes: list[ConstraintEnforcementNote] = Field(default_factory=list)
    bl_diagnostics: BlackLittermanDiagnostics | None = None
    solver_status: str = "OPTIMAL"
    solve_time_ms: float = 0.0


class HorseRaceResult(BaseModel):
    """Side-by-side multi-solver benchmark output across the same universe and ConstraintSpec."""

    primary_method: SolverMethod
    results: dict[str, SolverResult]
    comparison_table: list[dict[str, Any]] = Field(default_factory=list)
