# Headless Multi-Solver Portfolio Optimization Engine (`core/solver/`)

A decoupled, zero-UI Python optimization kernel implementing a pluggable 6-method `SOLVER_REGISTRY` and a transparent 4-spoke Reverse-MVO → Black-Litterman signal bridge. Designed for **Dual-Mode operation**, it powers both the governed 4-stage advisory Hub (consuming live BigQuery `signals_*` contracts and compiled IPS `ConstraintSpec` rules) and the stateless Freeform Sandbox (arbitrary custom ticker baskets), while remaining directly importable in headless scripts, backtests, and batch pipelines with zero Streamlit or database dependencies.

- **[Live Freeform Sandbox (`/optimizer`)](https://portfolio-optimizer-371024701820.us-west1.run.app/optimizer)**
- **[Parent Hub Documentation (`README.md`)](../../README.md)**

---

## Module Map

| Module | Responsibility | Key Exports |
| :--- | :--- | :--- |
| [`__init__.py`](__init__.py) | Public headless package API | Re-exports all Pydantic contracts, solvers, BL math, and runners |
| [`contracts.py`](contracts.py) | Typed Pydantic v2 input/output schemas & solver metadata | `SolverMethod`, `OptimizationRequest`, `SolverResult`, `HorseRaceResult`, `SignalView`, `BlackLittermanDiagnostics`, `ConstraintEnforcementNote` |
| [`views.py`](views.py) | Policy SAA prior construction, Reverse MVO, 4-spoke view translation & numerically stable BL posterior | `DEFAULT_TAU` (`0.05`), `infer_risk_aversion_delta`, `build_policy_prior_weights`, `compute_reverse_mvo_prior`, `translate_signals_to_views`, `compute_black_litterman_posterior` |
| [`methods.py`](methods.py) | Pluggable `SOLVER_REGISTRY` implementations, shared SOCP/QP IPS constraints, and Ledoit-Wolf stats estimation | `SOLVER_REGISTRY`, `solve_bl_mvo`, `solve_classic_mvo`, `solve_gmv`, `solve_risk_parity`, `solve_hrp`, `solve_reverse_mvo` |
| [`runner.py`](runner.py) | High-level dispatch, 6-method Horse Race comparator, balanced universe selector & friction-aware trade blotter | `solve_portfolio`, `run_solver_horse_race`, `select_mandate_solver_universe`, `build_asset_metadata_from_snapshot`, `build_friction_trade_sheet` |

> **Covariance Estimation:** `_estimate_stats()` in [`methods.py`](methods.py) delegates to analytical Ledoit-Wolf shrinkage (`core.engine.optimizer.ledoit_wolf_covariance`) whenever `ConstraintSpec.use_ledoit_wolf=True` (the default), falling back to annualized sample covariance (`252` trading days) when disabled.

---

## 6-Method Solver Specification

Every solver in `SOLVER_REGISTRY` accepts the exact same `OptimizationRequest` and returns a standardized `SolverResult` (weights, expected return, volatility, Sharpe, Effective $N = 1/\sum w_i^2$, HHI, per-asset risk contributions, one-way turnover, estimated friction bps, and explicit `ConstraintEnforcementNote` audit entries).

| Solver Key (`SolverMethod`) | Method | Mathematical Objective | IPS / Mandate Constraints Supported | Numerical Backend |
| :--- | :--- | :--- | :--- | :--- |
| `bl_mvo` | **Black-Litterman MVO (4-Spoke)** | $\max_w \; \mu_{\text{BL}}^\top w - \frac{\delta}{2} w^\top \Sigma_{\text{BL}} w - \lambda_{\text{tc}} \|w - w_{\text{curr}}\|_1$ | Simplex, position bounds & exclusions, exact SOCP vol cap, liquidity floor, satellite cap, TAA corridor $\|w - w_{\text{prior}}\|_\infty \le b_{\text{TAA}}$, $L_1$ turnover friction | `cvxpy` (`CLARABEL`, `SCS` fallback) |
| `classic_mvo` | **Classic Shrinkage MVO** | $\max_w \; \hat{\mu}^\top w - \frac{\delta}{2} w^\top \Sigma w - \lambda_{\text{tc}} \|w - w_{\text{curr}}\|_1$ | Simplex, position bounds & exclusions, exact SOCP vol cap, liquidity floor, satellite cap, $L_1$ turnover friction | `cvxpy` (`CLARABEL`, `SCS` fallback) |
| `gmv` | **Global Min Variance (GMV)** | $\min_w \; \frac{1}{2} w^\top \Sigma w + \lambda_{\text{tc}} \|w - w_{\text{curr}}\|_1$ | Simplex, position bounds & exclusions, liquidity floor, satellite cap, $L_1$ turnover friction (vol cap audited post-solve to expose true feasible floor) | `cvxpy` (`CLARABEL`, `SCS` fallback) |
| `risk_parity` | **Risk Parity (ERC)** | $\min_{y > 0} \; \frac{1}{2} y^\top \Sigma y - \frac{1}{m}\sum_{i=1}^m \ln(y_i), \quad w = \frac{y}{\mathbf{1}^\top y}$ (Spinu 2013) | Solves unconstrained ERC first; if tight IPS bounds, liquidity, satellite cap, or vol cap bind, projects via $\min_w \|w - w_{\text{ERC}}\|_2^2$ onto the full convex IPS polytope (`POST_CHECK_FLAG`) | `cvxpy` (`CLARABEL`, `SCS` fallback; inverse-vol safeguard) |
| `hrp` | **Hierarchical Risk Parity (HRP)** | Single-linkage clustering on $d_{ij} = \sqrt{\tfrac{1}{2}(1 - \rho_{ij})}$, quasi-diagonalization & recursive inverse-variance bisection (no $\Sigma^{-1}$) | Bounded simplex clamping after bisection; liquidity floor, satellite cap & vol cap transparently audited via `POST_CHECK_FLAG` | `SciPy` (`linkage`, `squareform`) + `NumPy` |
| `reverse_mvo` | **Reverse MVO (Policy Equilibrium)** | Strategic Asset Allocation prior $w_{\text{prior}}$ paired with implied equilibrium returns $\Pi = r_f\mathbf{1} + \delta \Sigma w_{\text{prior}}$ | Policy sleeve budgets, liquidity floor, satellite cap, and box-bound simplex projection; zero tactical tilts | Closed-form `NumPy` linear algebra |

**Convex Volatility Cap (SOCP) & Feasibility Safeguards:**
- Annualized volatility caps are encoded as exact second-order cone constraints $\|F^\top w\|_2 \le \sigma_{\max}$ where $F F^\top = \Sigma_{\text{PSD}}$ (via eigendecomposition with $10^{-12}$ floor).
- Convex MVO solves follow a transparent 3-tier fallback: (1) full strict constraints → (2) relax TAA departure corridor if infeasible against hard bounds (`RELAXED_INFEASIBLE`) → (3) fall back to constrained GMV (`RELAXED_TO_GMV`) if $\sigma_{\max}$ lies below the mathematically achievable minimum variance.

---

## Reverse MVO → Black-Litterman Signal Bridge & Friction

### 1. Equilibrium Prior ($\Pi$)
Given policy prior weights $w_{\text{prior}}$ (from `build_policy_prior_weights`) and Ledoit-Wolf annualized covariance $\Sigma$:

$$\Pi = r_f \mathbf{1} + \delta \, \Sigma \, w_{\text{prior}}$$

where default $r_f = 0.0425$, $\tau = 0.05$ (`DEFAULT_TAU`), and risk aversion $\delta$ maps deterministically from the client's compiled volatility cap (`infer_risk_aversion_delta`): $\delta = 3.50$ ($\sigma_{\max} \le 11\%$), $2.75$ ($\le 16\%$), $2.25$ ($> 16\%$), or $2.50$ (uncapped).

### 2. 4-Spoke View Matrix & Uncertainty Scaling ($P, Q, \Omega$)
`translate_signals_to_views()` maps live Gold BigQuery signals into $K$ auditable `SignalView` rows, scaled smoothly by the TAA tilt budget ($\text{taa\_scale} = \operatorname{clip}(\text{taa\_tilt\_budget\_pct} / 10, \, 0, \, 1.5)$; setting `taa_tilt_budget_pct = 0` emits $K = 0$ views):

- **Spoke 1 (`MACRO`):** Regional Core Equity ETF views combine phase baseline tilt, cycle velocity ($+1.2\% \times \operatorname{clip}(v, -1, 1)$), and 12M recession penalty ($-2.2\% \times \max(p_{12\text{m}} - 0.20, 0)$), clipped to $\pm 300\text{ bps}$, with confidence $c_k \in [52, 84]$ decreasing in Kalman variance. When US/Global 12M recession risk $\ge 35\%$, defensive tilts activate on sovereign duration (`IEF`, `TLT`, `SHY`, `TIP`, `BND`, `AGG`) and gold (`GLD`).
- **Spoke 3 (`CREDIT`):** Under `WIDENING` ($z_{3\text{y}} \ge 0.75$) or `STRESSED` ($z_{3\text{y}} \ge 1.50$) HY OAS regimes, emits a relative-value view favoring quality (`IEF`/`LQD`/`SHY`) over `HYG` ($p_k = [+1, -1]$); under `TIGHT` spreads, emits a modest carry tilt on `HYG`.
- **Spokes 2 × 3 (`EQUITY`):** For satellite equities, scores $\text{net\_score} = \operatorname{clip}(z_{\alpha}, -3, 3) - 0.35 \max(z_{\text{credit}}, 0)$ (capped at $\pm 400\text{ bps}$) and scales view variance inversely with squared fundamental factor coverage $\text{cov}_k \in [0.20, 1.0]$:

$$\Omega_{kk}^{\text{macro/credit}} = \tau (p_k^\top \Sigma p_k) \frac{100 - c_k}{\max(c_k, 15)}, \qquad \Omega_{kk}^{\text{equity}} = \frac{\tau (p_k^\top \Sigma p_k)}{\max(\text{cov}_k^2, 0.04)} \cdot \frac{100 - c_k}{\max(c_k, 15)}$$

### 3. Numerically Stable Black-Litterman Posterior ($\mu_{\text{BL}}, \Sigma_{\text{BL}}$)
To avoid raw $N \times N$ covariance inversion, `compute_black_litterman_posterior()` solves the smaller $K \times K$ symmetric positive-definite linear system via `np.linalg.solve`:

$$A = P(\tau \Sigma)P^\top + \Omega + 10^{-12} I_K$$

$$\mu_{\text{BL}} = \Pi + (\tau \Sigma P^\top) \, A^{-1}(Q - P\Pi), \qquad \Sigma_{\text{BL}} = \Sigma + \tau \Sigma - (\tau \Sigma P^\top) \, A^{-1}(P \tau \Sigma)$$

followed by symmetric eigenvalue clipping ($\lambda_i \ge 10^{-10}$) to guarantee exact numerical PSD. When $K = 0$, the posterior collapses identically to $(\Pi, \Sigma)$.

### 4. Execution Slippage & No-Trade Buffer
- **In-Solver Turnover Penalty:** When `current_weights` ($w_{\text{curr}}$) is provided, `BL_MVO`, `CLASSIC_MVO`, and `GMV` include $-\lambda_{\text{tc}}\|w - w_{\text{curr}}\|_1$ directly in the convex objective with $\lambda_{\text{tc}} = \text{est\_slippage\_bps} / 10{,}000$.
- **Reported Friction & Trade Blotter:** One-way turnover is $T = \frac{1}{2}\|w - w_{\text{ref}}\|_1$ with two-way portfolio friction $2 T \cdot \text{est\_slippage\_bps}$. `build_friction_trade_sheet()` filters micro-rebalances where $|w_i^* - w_{i,\text{pol}}| < \text{no\_trade\_buffer\_pct} / 100$ as `HOLD (In Buffer)`.

---

## Headless Python Usage Example

Run all 6 solvers side-by-side on any `pandas.DataFrame` of daily returns with zero Streamlit or database imports:

```python
import numpy as np
import pandas as pd
from core.engine.contracts import ConstraintSpec
from core.solver import (
    OptimizationRequest,
    SolverMethod,
    build_policy_prior_weights,
    run_solver_horse_race,
)

rng = np.random.default_rng(42)
tickers = ["VTI", "VXUS", "IEF", "HYG", "GLD", "SHV"]
returns_df = pd.DataFrame(
    rng.normal(0.0003, [0.011, 0.012, 0.0045, 0.006, 0.008, 0.0008], size=(504, len(tickers))),
    index=pd.bdate_range("2024-01-02", periods=504),
    columns=tickers,
)
spec = ConstraintSpec(
    tickers=tickers, default_max_weight=0.40, max_volatility=0.12,
    min_liquidity_pct=0.20, est_slippage_bps=10.0,
)
prior_w = build_policy_prior_weights(tickers, asset_metadata={}, spec=spec)
race = run_solver_horse_race(
    OptimizationRequest(
        tickers=tickers, returns_df=returns_df, spec=spec, method=SolverMethod.BL_MVO,
        current_weights=prior_w, policy_prior_weights=prior_w,
    )
)
print(pd.DataFrame(race.comparison_table)[["Method", "Expected Return", "Volatility", "Sharpe", "One-Way Turnover", "Constraint Status"]])
```

---

## Architectural Invariants & Verification

- **AST-Enforced Zero-UI Purity:** [`tests/test_engine.py`](../../tests/test_engine.py) parses every `.py` file under `core/solver/` (and all sibling `core/*` packages) via Python's `ast` module and fails CI if any `streamlit` import ever enters the optimization layer.
- **Verified Quantitative Invariants ([`tests/test_solver.py`](../../tests/test_solver.py)):**
  - Exact Reverse MVO identity ($\Pi = r_f \mathbf{1} + \delta \Sigma w_{\text{prior}}$ to $10^{-10}$).
  - Exact zero-view BL collapse ($\mu_{\text{BL}} = \Pi$ when `taa_tilt_budget_pct = 0`) and inverse-coverage $\Omega$ shrinkage monotonicity.
  - Strict simplex, box-bound, SOCP volatility cap, liquidity floor, and satellite sleeve enforcement across all convex solvers.
  - Unconstrained Spinu ERC equal risk contribution parity ($\max RC_i - \min RC_i < 0.5\%$).
  - Monotonic $L_1$ turnover reduction under increasing `est_slippage_bps` and exact `HOLD (In Buffer)` suppression in `build_friction_trade_sheet()`.
  - Deterministic multi-asset universe preservation (`select_mandate_solver_universe`) verified across all 7 institutional personas.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_solver.py tests/test_engine.py -v
```
