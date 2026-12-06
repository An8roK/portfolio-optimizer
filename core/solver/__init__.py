"""Pure-Python Multi-Solver Portfolio Construction Registry & 4-Spoke Signal-to-View Bridge."""

from core.solver.contracts import (
    SOLVER_DISPLAY_NAMES,
    SOLVER_SHORT_DESCRIPTIONS,
    BlackLittermanDiagnostics,
    ConstraintEnforcementNote,
    HorseRaceResult,
    OptimizationRequest,
    SignalView,
    SolverMethod,
    SolverResult,
)
from core.solver.methods import (
    SOLVER_REGISTRY,
    solve_bl_mvo,
    solve_classic_mvo,
    solve_gmv,
    solve_hrp,
    solve_reverse_mvo,
    solve_risk_parity,
)
from core.solver.runner import (
    build_asset_metadata_from_snapshot,
    build_friction_trade_sheet,
    run_solver_horse_race,
    select_mandate_solver_universe,
    solve_portfolio,
)
from core.solver.views import (
    DEFAULT_TAU,
    build_policy_prior_weights,
    compute_black_litterman_posterior,
    compute_reverse_mvo_prior,
    infer_risk_aversion_delta,
    translate_signals_to_views,
)

__all__ = [
    "BlackLittermanDiagnostics",
    "ConstraintEnforcementNote",
    "DEFAULT_TAU",
    "HorseRaceResult",
    "OptimizationRequest",
    "SOLVER_DISPLAY_NAMES",
    "SOLVER_REGISTRY",
    "SOLVER_SHORT_DESCRIPTIONS",
    "SignalView",
    "SolverMethod",
    "SolverResult",
    "build_asset_metadata_from_snapshot",
    "build_friction_trade_sheet",
    "build_policy_prior_weights",
    "compute_black_litterman_posterior",
    "compute_reverse_mvo_prior",
    "infer_risk_aversion_delta",
    "run_solver_horse_race",
    "select_mandate_solver_universe",
    "solve_bl_mvo",
    "solve_classic_mvo",
    "solve_gmv",
    "solve_hrp",
    "solve_portfolio",
    "solve_reverse_mvo",
    "solve_risk_parity",
    "translate_signals_to_views",
]
