# IPS Governance & Portfolio Construction Workbench

A modular WealthTech platform combining a **PostgreSQL-backed Investment Policy Statement (IPS) Governance & Advisory Suite** with a **Standalone Quantitative Optimizer Sandbox**, deployed on Google Cloud Run (`us-west1`) and backed by PostgreSQL 16 on Google Cloud SQL.

## Live Applications

| Front Door | Route | Description |
| :--- | :--- | :--- |
| **IPS Governance & Advisory Suite** | [`/`](https://portfolio-optimizer-371024701820.us-west1.run.app/) | Stateful PostgreSQL workflow: RRTTLLU intake & CFA conflict detector, immutable `v1 → v2` version history & diffing, multi-year Goal-Funding Monte Carlo, corridor drift rebalancing, and downloadable Governance IPS PDF. |
| **Quantitative Optimizer Sandbox** | [`/optimizer`](https://portfolio-optimizer-371024701820.us-west1.run.app/optimizer) | Standalone stateless v1 quant workbench: freeform tickers, Ledoit-Wolf shrinkage covariance, bounded 5,000-portfolio Monte Carlo, SLSQP efficient frontier, VaR/CVaR, macro & volatility regime backtesting, and sensitivity heatmaps. |
| **IPS → Quant Sandbox Handoff** | [`/optimizer?ips_version_id=2`](https://portfolio-optimizer-371024701820.us-west1.run.app/optimizer?ips_version_id=2) | Live policy handoff hydrating Maya Chen's IPS v2 `ConstraintSpec` from Cloud SQL, overlaying the IPS-constrained frontier against the unconstrained baseline with a 1-click reset to freeform mode. |

---

## Live Production Screenshots (Dark Mode)

### 1. IPS-Constrained vs. Unconstrained Efficient Frontier (`/optimizer?ips_version_id=2`)
![IPS-Constrained Efficient Frontier in Quant Sandbox](docs/screenshots/quant_sandbox_ips_frontier.png)

### 2. Multi-Year Goal-Funding Monte Carlo & Sensitivity Levers (`/`)
![Goal-Funding Monte Carlo Fan Chart and Advisory Levers](docs/screenshots/ips_goal_mc.png)

### 3. Corridor Drift Monitoring & Rebalance Trade Blotter (`/`)
![Holdings Drift vs. IPS Rebalancing Corridors and Trade Blotter](docs/screenshots/ips_drift_rebalance.png)

---

## Decoupled 3-Layer Architecture

```text
portfolio-optimizer/
├── main.py                      # Streamlit st.navigation (position="top") dual-mode entrypoint
├── pages/
│   ├── ips_workbench.py         # '/'  IPS Governance & Advisory Suite (PostgreSQL-backed)
│   └── quant_sandbox.py         # '/optimizer' Standalone Sandbox + ?ips_version_id= handoff
├── core/
│   ├── engine/                  # Layer 1: Pure Stateless Quant Engine (zero UI imports)
│   │   ├── contracts.py         # Typed Pydantic ConstraintSpec & result dataclasses
│   │   ├── data.py              # Yahoo Finance adjusted close ingestion & date alignment
│   │   ├── optimizer.py         # Ledoit-Wolf shrinkage, bounded MC, SLSQP ConstraintSpec solver
│   │   └── metrics.py           # CAGR, Vol, Sharpe, Sortino, Drawdown, Beta, VaR/CVaR, Regimes
│   └── ips/                     # Layer 2: IPS Compiler & Governance Engine
│       ├── intake.py            # RRTTLLU schema, 7-rule CFA conflict detector, version diffing
│       ├── compiler.py          # Deterministic RRTTLLU -> ConstraintSpec compiler
│       ├── goals.py             # Multi-year cash-flow Goal-Funding Monte Carlo & levers
│       ├── rebalancer.py        # Hard-bound clamped corridor drift & cash-neutral trade blotter
│       └── pdf_export.py        # Institutional Governance IPS PDF report generator (fpdf2)
├── db/                          # Layer 3: PostgreSQL OLTP State Layer (SQLAlchemy 2.0 + Alembic)
│   ├── session.py               # Vendor-neutral DATABASE_URL + Cloud Run Unix socket support
│   ├── models.py                # Normalized 5-table schema with NUMERIC precision & CHECKs
│   ├── repository.py            # Immutable versioned CRUD operations
│   ├── seed.py                  # Idempotent 3-persona seeder (Tech Exec, Near-Retiree, Endowment)
│   └── migrations/              # Alembic migration history
├── ui/                          # Streamlit RAM cache wrapper & theme-adaptive Plotly charts
├── tests/                       # pytest unit & regression suite (engine, compiler, rebalancer)
├── alembic.ini                  # Alembic configuration reading DATABASE_URL dynamically
├── Dockerfile                   # Cloud Run container build (python:3.14-slim)
└── requirements.txt             # Production dependencies
```

---

## Normalized 5-Table PostgreSQL Schema (`ips_wealth`)

All financial percentages and dollar valuations use exact PostgreSQL `NUMERIC` precision, cascading foreign keys, `JSONB` audit payloads, and database-level `CHECK` constraints:

| Table | Purpose | Key Columns & Constraints |
| :--- | :--- | :--- |
| `clients` | Wealth mandates & entities | `id`, `name` (UNIQUE), `persona_tag`, `tax_bracket NUMERIC(5,4)` (`0..0.60`), `horizon_years` (`1..100`), `created_at` |
| `ips_versions` | Immutable versioned IPS ledger (`v1 → v2`) | `id`, `client_id` (FK), `version_num` (UNIQUE per client), `rrttllu_json JSONB`, `compiled_constraints_json JSONB`, `conflict_flags JSONB`, `status` (`draft\|active\|superseded\|archived`), `created_at` |
| `target_allocations` | Normalized Strategic Asset Allocation & corridors | `id`, `ips_version_id` (FK), `ticker` (UNIQUE per version), `target_weight NUMERIC(7,6)`, `min_band`, `max_band` (`0 <= min_band <= target_weight <= max_band <= 1`, clamped to `ConstraintSpec` hard bounds) |
| `portfolio_snapshots` | Point-in-time dollar holdings for drift checks | `id`, `client_id` (FK), `as_of_date`, `holdings_json JSONB`, `total_value NUMERIC(16,2)` (`> 0`) |
| `rebalance_events` | Auditable corridor breach & trade blotter log | `id`, `client_id` (FK), `ips_version_id` (FK), `snapshot_id` (FK), `trades_json JSONB`, `max_drift_pct NUMERIC(7,6)` (`0..1`), `created_at` |

---

## Local Development & Verification

```powershell
# 1. Create and activate Python 3.14 virtual environment
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt pytest

# 2. Configure PostgreSQL connection (copy .env.example -> .env)
#    DATABASE_URL=postgresql+psycopg://<user>:<password>@<host>:5432/ips_wealth?sslmode=require

# 3. Apply Alembic migrations and run idempotent 3-persona seeder
.venv\Scripts\alembic upgrade head
.venv\Scripts\python db\seed.py

# 4. Run automated unit tests
.venv\Scripts\python -m pytest -v

# 5. Launch dual-mode Streamlit app locally
.venv\Scripts\streamlit run main.py
```

## Cloud Run Production Configuration

The application uses zero vendor lock-in: `db/session.py` connects via standard `DATABASE_URL` locally or via PostgreSQL Unix socket (`/cloudsql/<CLOUD_SQL_CONNECTION_NAME>`) on Cloud Run with credentials injected from GCP Secret Manager (`ips-wealth-db-password:latest`).
