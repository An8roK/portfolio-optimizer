# Institutional Wealth Management & Multi-Solver Portfolio Optimization Hub

A production **4-Stage Institutional Portfolio Construction, Governance & Replay Hub** deployed on Google Cloud Run (`us-west1`), backed by **PostgreSQL 16 (Cloud SQL)** for immutable OLTP state and **Google BigQuery (US)** as a live 4-Spoke Gold Signal Bus reading across 220 global ETFs and single-stock securities.

**Live Production Hub:** [`https://portfolio-optimizer-371024701820.us-west1.run.app`](https://portfolio-optimizer-371024701820.us-west1.run.app)

---

## Live 4-Stage Workflow & Sibling Signal Spokes

### Hub Routes (`portfolio-optimizer`)
| Stage | Route | Purpose |
| :--- | :--- | :--- |
| **1. IPS Studio** | [`/`](https://portfolio-optimizer-371024701820.us-west1.run.app/) | Stateful PostgreSQL mandate governance: RRTTLLU policy intake, 7 institutional personas, 7-rule Active Policy Conflict Audit, interactive Subtractive Universe Funnel (`220 → active Core + Satellites`), horizon Risk Glidepath, Goal-Funding Monte Carlo, corridor drift rebalancing, and 4-page **Executive Dossier PDF** export. |
| **2. 4-Spoke Signal Bus** | [`/signals`](https://portfolio-optimizer-371024701820.us-west1.run.app/signals) | Glass-box live BigQuery telemetry across 4 Gold datasets: Global Macro Cycle Phase & 18M Kalman Forecast, Equity Fundamental Factor Matrix, Issuer Credit Default Risk & US HY/IG OAS Spread Stress Monitor, and Core ETF Risk/Return Matrix with live mandate filtering. |
| **3. Quant Optimizer** | [`/optimizer`](https://portfolio-optimizer-371024701820.us-west1.run.app/optimizer) | Dual-mode optimizer (Mandate Mode + Standalone Freeform Sandbox): 6-Method Solver Horse Race (`CLARABEL` / `CVXPY` + `SciPy`), transparent Signal-to-View Black-Litterman (`Pi -> mu_BL`), friction-aware trade sheet, PM Discretionary Override Workbench, and 1-click commit to PostgreSQL. |
| **4. Decision Ledger & Replay** | [`/ledger`](https://portfolio-optimizer-371024701820.us-west1.run.app/ledger) | Immutable Decision Journal, Paper Trade Execution Blotter, **3-Curve Mark-to-Market Shadow NAV** (`Total Active Alpha = System Signal Alpha + Human Override Alpha`), **Zero-Look-Ahead Causal Historical Walk-Forward Replay** (3Y/5Y/7Y with 30-day macro publication lag), and Executive Dossier PDF export. |

### Upstream Signal-Producer Spokes (Live on Cloud Run `us-west1`)
| Spoke | Gold BigQuery Dataset (`US`) | Live Cloud Run App |
| :--- | :--- | :--- |
| **Spoke 1: Macro Cycle & Recession Engine** | `an8rok-labs.signals_macro` | [`macro-cycle-recession-engine`](https://macro-cycle-recession-engine-371024701820.us-west1.run.app) |
| **Spoke 2: Equity Fundamentals Warehouse** | `an8rok-labs.signals_equity` | [`equity-fundamentals-warehouse`](https://equity-fundamentals-warehouse-371024701820.us-west1.run.app) |
| **Spoke 3: Corporate Credit Rating & Spreads** | `an8rok-labs.signals_credit` | [`credit-rating-workbench`](https://credit-rating-workbench-371024701820.us-west1.run.app) |
| **Spoke 4: Core Market ETFs & 10Y Prices** | `an8rok-labs.signals_market` | Shared Market Data Backbone (28 Core ETFs · 10Y Daily Prices) |

---

## Hub-and-Spoke Quant Lakehouse Architecture

```text
  +----------------------------+   +----------------------------+   +----------------------------+
  | Spoke 1: Macro Cycle App   |   | Spoke 2: Equity Factors    |   | Spoke 3: Credit Workbench  |
  | Kalman Phase & Rec. Probs  |   | US + India Value/Qual/FCF  |   | Merton + Fundamental PD    |
  +-------------+--------------+   +-------------+--------------+   +-------------+--------------+
                |                                |                                |
                v                                v                                v
  ================================================================================================
                    GOOGLE BIGQUERY GOLD SIGNAL BUS  (an8rok-labs · Location: US)
    signals_macro        |  signals_equity       |  signals_credit       |  signals_market
    v1_cycle_phase_*     |  v1_fundamental_*     |  v1_default_risk      |  v1_etf_universe
    v1_cycle_forecast_*  |  (192 US/IN stocks)   |  v1_market_spreads    |  v1_etf_prices_daily
  ================================================================================================
                                                 |
                              Read-Only Typed Pydantic Contracts (core/signals/)
                                                 v
  +----------------------------------------------------------------------------------------------+
  |               PORTFOLIO OPTIMIZER HUB  (Cloud Run · Python 3.14 · Streamlit)                 |
  |                                                                                              |
  |  [Stage 1: IPS Studio] ------> [Stage 2: Signal Bus] ------> [Stage 3: 6-Solver Engine]      |
  |  RRTTLLU · 7 Personas          220-Asset Funnel Audit         BL-MVO · MVO · GMV · ERC · HRP |
  |  Glidepath · Goal MC           Macro/Equity/Credit/ETF        Pi -> Signal Views -> mu_BL    |
  |                                                                          |                   |
  |                                              Commit Pure / Override      v                   |
  |                                         [Stage 4: Decision Ledger & Causal Walk-Forward]     |
  |                                         3-Curve Shadow NAV · 30d-Lag Replay · 4-Page PDF     |
  +-----------------------------------------------------+----------------------------------------+
                                                        |
                                   SQLAlchemy 2.0 + Alembic (8 Tables)
                                                        v
  +----------------------------------------------------------------------------------------------+
  |         GOOGLE CLOUD SQL POSTGRESQL 16  (an8rok-labs:us-west1:an8rok-oltp-pg / ips_wealth)   |
  |  clients · ips_versions · target_allocations · portfolio_snapshots · rebalance_events        |
  |  decision_records · paper_trades · shadow_nav_history                                        |
  +----------------------------------------------------------------------------------------------+
```

---

## 4-Stage Visual Walkthrough (Live Production · Dark Theme)

> **End-to-End Flow:** `IPS Policy & Funnel` → `4-Spoke Signal Bus` → `Multi-Solver BL Engine` → `Decision Ledger & Causal Replay`

| **Stage 1: IPS Studio & Subtractive Funnel (`/`)** | **Stage 2: 4-Spoke Signal Bus Telemetry (`/signals`)** |
| :---: | :---: |
| ![Stage 1: IPS Studio](screenshots/stage1_ips_studio.png) | ![Stage 2: 4-Spoke Signal Bus](screenshots/stage2_signal_bus.png) |
| *RRTTLLU policy intake, 4/4 live BigQuery bus pill, KPI strip, 220-asset Subtractive Universe Funnel & horizon Risk Glidepath.* | *Live BigQuery Gold freshness & DQ cards (Macro, Equity, Credit, Core ETFs), Active Mandate Lens & 13-region Macro Quadrant.* |
| **Stage 3: Glass-Box Multi-Solver Engine (`/optimizer`)** | **Stage 4: Decision Journal & Shadow NAV Ledger (`/ledger`)** |
| ![Stage 3: Multi-Solver Engine](screenshots/stage3_multi_solver.png) | ![Stage 4: Decision Ledger & Shadow NAV](screenshots/stage4_decision_ledger.png) |
| *Mandate-mode Black-Litterman MVO KPIs (`CLARABEL` + Ledoit-Wolf) & transparent Reverse MVO Prior (`Pi`) vs. Signal Posterior (`mu_BL`) dumbbell.* | *3-Curve Mark-to-Market Shadow NAV (`Policy SAA`, `Pure System`, `Discretionary` + `SPY`) decomposing System Signal Alpha vs. Human Override Alpha.* |

---

## 6-Method Discrete Optimization Registry (`core/solver/`)

Every registered solver consumes the exact same typed `OptimizationRequest` and `ConstraintSpec`, enabling apples-to-apples side-by-side benchmarking in the **Solver Horse Race**:

| Solver Key | Method | Mathematical Formulation | Governance & Friction Handling |
| :--- | :--- | :--- | :--- |
| `bl_mvo` | **Black-Litterman MVO (4-Spoke)** | Reverse MVO equilibrium prior `Pi = rf + delta * Sigma * w_prior` tilted by bounded Macro, Credit & Equity views (`np.linalg.solve`, no raw inversion) via `CVXPY` (`CLARABEL`) | Full convex IPS bounds, vol cap, liquidity floor, satellite cap & L1 turnover penalty |
| `classic_mvo` | **Classic Shrinkage MVO** | Ledoit-Wolf shrinkage covariance + historical mean returns via convex quadratic MVO (`CLARABEL`) | Full convex IPS bounds, vol cap, liquidity floor, satellite cap & L1 turnover penalty |
| `gmv` | **Global Min Variance (GMV)** | Convex minimum annualized variance `min w^T Sigma w` subject to compiled IPS constraints | Full convex IPS bounds, liquidity floor, satellite cap & L1 turnover penalty |
| `risk_parity` | **Risk Parity (ERC)** | Spinu convex Equal Risk Contribution formulation (`min 0.5 y^T Sigma y - sum b_i log(y_i)`) | Enforces long-only risk budgets with automated post-check IPS constraint audit |
| `hrp` | **Hierarchical Risk Parity (HRP)** | Ward hierarchical clustering, quasi-diagonalization & recursive inverse-variance bisection (no covariance inversion) | Robust out-of-sample diversification with automated post-check IPS constraint audit |
| `reverse_mvo` | **Reverse MVO (Policy Equilibrium)** | Strategic Asset Allocation prior `w_prior` paired with implied equilibrium returns `Pi` | Exact policy baseline anchoring Black-Litterman tilts and Shadow NAV attribution |

---

## 7 Pre-Seeded Institutional Personas (`core/ips/presets.py`)

| Client Persona | Archetype | Governing Risk | Horizon / Glidepath | Default Solver | Universe Profile |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Maya Chen** | Early-Career US Tech Accumulator | Moderate-Aggressive (`<=18%` vol) | 25Y Finite (Glidepath On) | `BL-MVO` | Core ETFs + US/India Satellites, `NVDA` 15% cap |
| **Robert & Elena Vance** | Near-Retiree Capital Preservation | Conservative (`<=10%` vol) | 12Y Finite (Glidepath On) | `GMV` | Defensive Core ETFs, strict `ELEVATED+` credit veto |
| **Pacific Coast STEM Foundation** | Perpetual Endowment | Moderate (`<=14%` vol) | Perpetual (Steady-State) | `Risk Parity` | Multi-asset Core + ESG/Fossil exclusions |
| **Arjun & Priya Nair** | Global US/India Diaspora Growth | Aggressive (`<=20%` vol) | 20Y Finite (Glidepath On) | `BL-MVO` | Dual US + India equity sleeve, `ELEVATED+` veto |
| **Devon Brooks** | Active Tactical Macro-Credit Sleeve | Moderate-Aggressive (`<=16%` vol) | 10Y Finite (Flat Ceiling) | `BL-MVO` | High TAA tilt budget (`+/-18%`), Core + Satellites |
| **Elena Morales** | Core-Only Tax-Aware Indexer | Moderate (`<=13%` vol) | 18Y Finite (Glidepath On) | `HRP` | 0 Satellites (Core ETFs only), low turnover |
| **Daniel Kim** | High-Liquidity Bridge & Treasury Mandate | Conservative (`<=8%` vol) | 4Y Finite (Glidepath On) | `GMV` | 40%+ Sovereign/Cash liquidity floor, `WATCH+` veto |

---

## Normalized 8-Table PostgreSQL 16 Schema (`ips_wealth`)

| Table | Purpose | Key Audit & Integrity Guarantees |
| :--- | :--- | :--- |
| `clients` | Wealth mandates & entities | Unique `name`, `tax_bracket NUMERIC(5,4)`, `horizon_years` |
| `ips_versions` | Immutable versioned IPS ledger (`v1 -> v2`) | `rrttllu_json`, `compiled_constraints_json`, `conflict_flags` (`JSONB`) |
| `target_allocations` | Strategic Asset Allocation & corridors | `0 <= min_band <= target_weight <= max_band <= 1` (`NUMERIC(7,6)`) |
| `portfolio_snapshots` | Point-in-time dollar holdings for drift checks | `holdings_json`, `total_value NUMERIC(16,2) > 0` |
| `rebalance_events` | Corridor breach & rebalance blotter log | `trades_json`, `max_drift_pct` |
| `decision_records` | Immutable Stage 3 -> Stage 4 Decision Journal | `policy_saa_weights_json`, `system_optimal_weights_json`, `approved_weights_json`, `override_flag`, `override_l1_delta`, mandatory `override_thesis` |
| `paper_trades` | Executed paper-trade audit blotter | `action` (`BUY\|SELL\|HOLD`), `notional_usd`, `exec_price`, `est_slippage_bps` |
| `shadow_nav_history` | Daily 3-Curve Mark-to-Market Shadow NAV | `policy_saa_nav`, `pure_system_nav`, `discretionary_nav`, `benchmark_spy_nav`, cumulative friction bps |

---

## Engineering Discipline & Strict Architectural Guardrails

- **Zero-Streamlit `core/` Boundary (AST-Enforced):** `tests/test_engine.py` parses every `.py` file under `core/engine/`, `core/signals/`, `core/ips/`, `core/solver/`, `core/ledger/`, and `core/backtest/` via Python `ast` and fails CI if any UI or `streamlit` import ever enters the mathematical or business-logic layer.
- **Zero-Look-Ahead Causal Walk-Forward Backtester (`core/backtest/`):** Enforces strict `<= t` price/spread slicing and a **30-day macro publication lag** (`macro.date <= t - 30d`), excludes live-only single-stock equity snapshots from historical replay to prevent survivorship bias, and is regression-tested for bit-identical weights under future-data perturbation.
- **Lightweight Pure-`fpdf2` Executive Dossier PDF:** Generates a 4-page boardroom dossier (Mandate & Funnel, 4-Spoke Telemetry, Multi-Solver Allocation Bars & Horse Race, Shadow NAV & Walk-Forward Replay) with zero `kaleido` or Chromium container bloat.
- **Zero-Warning Automated Test Suite:** Full `pytest` coverage spanning mathematical solvers, IPS compilation, subtractive funnel, 3-curve Shadow NAV accounting, causal walk-forward invariance, PDF generation, and headless Streamlit `AppTest` smoke tests across all 4 pages.

---

## Repository Structure

```text
portfolio-optimizer/
├── main.py                      # Streamlit st.navigation (position="top") 4-stage hub entrypoint
├── pages/
│   ├── ips_workbench.py         # '/'          Stage 1: IPS Studio, 7 Personas & Subtractive Funnel
│   ├── signal_bus.py            # '/signals'   Stage 2: 4-Spoke Glass-Box BigQuery Signal Bus
│   ├── quant_sandbox.py         # '/optimizer' Stage 3: 6-Solver Horse Race, BL Views & Commit
│   └── decision_ledger.py       # '/ledger'    Stage 4: Decision Journal, Shadow NAV & Walk-Forward
├── core/                        # 100% UI-free pure Python math & domain layer (AST-guarded)
│   ├── engine/                  # Ledoit-Wolf shrinkage, SLSQP frontier, VaR/CVaR, regime metrics
│   ├── signals/                 # Typed Pydantic v2 BigQuery Signal Bus client & 5-stage funnel
│   ├── ips/                     # RRTTLLU intake, compiler, glidepath, Goal MC, rebalancer, PDFs
│   ├── solver/                  # 6-method registry, Signal-to-View BL bridge & friction trade sheet
│   ├── ledger/                  # 3-Curve Shadow NAV engine, paper-trade generator & audit service
│   └── backtest/                # Strictly causal zero-look-ahead historical walk-forward engine
├── db/                          # PostgreSQL 16 OLTP layer (SQLAlchemy 2.0 + Alembic migrations)
├── ui/                          # Streamlit cache wrappers, process ribbon & Plotly dark charts
├── tests/                       # pytest suite (engine, AST guard, IPS, signals, solver, ledger, WF, UI)
├── Dockerfile                   # Slim Cloud Run container (python:3.14-slim)
└── requirements.txt             # Production dependencies
```

---

## Local Quickstart & Verification

```powershell
# 1. Create and activate Python 3.14 virtual environment
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt pytest

# 2. Configure PostgreSQL & GCP environment (.env)
#    DATABASE_URL=postgresql+psycopg://<user>:<password>@<host>:5432/ips_wealth?sslmode=require
#    GCP_PROJECT_ID=an8rok-labs

# 3. Apply Alembic migrations (8 tables) and seed the 7 institutional personas
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\python.exe db\seed.py

# 4. Run full automated test suite (0 warnings)
.\.venv\Scripts\python.exe -m pytest -v

# 5. Launch the 4-stage Hub locally
.\.venv\Scripts\streamlit.exe run main.py
```

### Cloud Run Deployment Architecture
`db/session.py` supports both standard `DATABASE_URL` locally and Cloud Run Unix socket connections (`/cloudsql/<CLOUD_SQL_CONNECTION_NAME>`) with database credentials injected from GCP Secret Manager (`ips-wealth-db-password:latest`). BigQuery queries read strictly from the 4 Gold datasets in `an8rok-labs` (`location="US"`, `create_bqstorage_client=False`).
