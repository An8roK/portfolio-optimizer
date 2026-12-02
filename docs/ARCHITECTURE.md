# Project Architecture — IPS Governance & Portfolio Construction Workbench (v2)

## Overview
A modular WealthTech platform combining a PostgreSQL-backed **IPS Governance & Advisory Suite** (`/`) with a standalone **Quantitative Optimizer Sandbox** (`/optimizer`), connected through a typed Pydantic `ConstraintSpec` contract and `?ips_version_id=<id>` query-parameter handoff.

## Tech Stack & Dependencies
- **Language / Runtime:** Python 3.14 (`.venv`), Streamlit (`st.navigation` with `position="top"` + `st.Page`)
- **Database / OLTP Storage:** PostgreSQL 16 on Google Cloud SQL (`an8rok-oltp-pg`, `us-west1`, `db-f1-micro` Enterprise edition), accessed vendor-neutrally via `DATABASE_URL` + SQLAlchemy 2.0 + `psycopg[binary]` + Alembic
- **Quantitative & Governance Libraries:** `pydantic>=2.0`, `scipy`, `numpy`, `pandas`, `plotly`, `yfinance`, `fpdf2`, `python-dotenv`

## Decoupled 3-Layer Directory Layout
- `core/engine/` — **Pure Stateless Quant Engine (zero UI imports)**
  - `contracts.py`: Typed Pydantic `ConstraintSpec` (`min_weights`, `max_weights`, `max_volatility`, `max_cvar_95`, `min_liquidity_pct`, `excluded_tickers`, `target_return`, `rebalance_band_pct`) and engine result dataclasses.
  - `data.py`: Yahoo Finance adjusted close ingestion, alignment, and lookback window slicing.
  - `optimizer.py`: Analytical Ledoit-Wolf (2004) covariance shrinkage, bounded-simplex 5,000-portfolio Monte Carlo, and SLSQP solvers accepting either scalar bounds or full `ConstraintSpec`.
  - `metrics.py`: CAGR, Volatility, Sharpe, Sortino, Max Drawdown, Beta vs. `SPY`, 95% Historical VaR/CVaR, `$10,000` growth & drawdown curves, and macro/volatility regime backtesting.
- `core/ips/` — **IPS Compiler & Governance Layer**
  - `intake.py`: CFA-standard RRTTLLU Pydantic profile, 7-rule Policy Conflict Detector, and field-by-field version differ.
  - `compiler.py`: Deterministic RRTTLLU → `ConstraintSpec` compiler (applying conservative governing risk tier, drawdown-implied volatility/CVaR caps, liquidity sleeve floors, and concentration limits).
  - `goals.py`: Multi-year Goal-Funding Monte Carlo with sequence-of-returns cash flows, milestones, `Probability of Goal Success (%)`, and 4 advisory sensitivity levers.
  - `rebalancer.py`: Corridor drift monitoring and cash-neutral BUY/SELL trade blotter with tax-sensitivity guidance.
  - `pdf_export.py`: Institutional Investment Policy Statement PDF generator (`fpdf2`).
- `db/` — **PostgreSQL OLTP State Layer (SQLAlchemy 2.0 + Alembic)**
  - `models.py`: 5 normalized tables (`clients`, `ips_versions`, `target_allocations`, `portfolio_snapshots`, `rebalance_events`) with `NUMERIC` financial precision, `JSONB` payloads, foreign keys, and schema-level `CHECK` constraints.
  - `session.py` & `repository.py`: Vendor-neutral `DATABASE_URL` session lifecycle and versioned CRUD operations (`v1 → v2` immutable versioning).
  - `migrations/`: Alembic environment and initial schema revision (`20261201_0001`).
  - `seed.py`: Idempotent 3-persona seeder (Tech Exec with Concentrated RSUs, Near-Retiree with Staggered Milestones, Conservative UPMIFA Endowment).
- `main.py`, `pages/`, `ui/` — **Dual-Mode Streamlit UI**
  - `main.py`: Single entrypoint using `st.navigation(..., position="top")` routing `/` (`pages/ips_workbench.py`) and `/optimizer` (`pages/quant_sandbox.py`).
  - `ui/cache.py` & `ui/charts.py`: 1-hour `@st.cache_data` Yahoo Finance caching wrapper and Plotly visualizations (Constrained vs. Unconstrained Frontiers, Goal Fan Chart, Drift Corridors, Backtest & Sensitivity Heatmaps).
- `src/` — Backwards-compatible re-export shims preserving v1 module paths.

## Key Conventions & Decisions
- **Zero Vendor Lock-In:** All database access flows strictly through `DATABASE_URL` normalized to `postgresql+psycopg://`. Switching between Cloud SQL Auth Proxy, Cloud Run Unix socket, or any external Postgres requires only updating `DATABASE_URL`.
- **Immutable IPS Versioning:** Editing an RRTTLLU mandate never mutates past versions; saving creates `version_num + 1`, marks the prior `active` record `superseded`, and persists normalized `target_allocations` rows for auditability and side-by-side diffing.
- **Standalone Sandbox Preservation:** `/optimizer` operates cleanly even without a database connection; when `?ips_version_id=<id>` is present, it hydrates `ConstraintSpec` from PostgreSQL, overlays the unconstrained frontier for comparison, and offers a 1-click reset to freeform mode.
