"""Comprehensive tests for core/ledger (3-curve Shadow NAV, override governance, DB & Alembic)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from alembic import command
from alembic.config import Config
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import inspect

from core.ledger import (
    DecisionProposal,
    commit_decision,
    compute_override_l1_delta,
    generate_paper_trades,
    seed_demo_decision_histories,
    simulate_three_curve_shadow_nav,
)
from db.models import Base
from db.repository import (
    get_shadow_nav_series,
    list_clients,
    list_decisions_for_client,
    list_ips_versions,
    list_paper_trades_for_client,
)
from db.seed import seed_database
from db.session import get_engine, get_session


def _synthetic_prices(seed: int = 31) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=320)
    tickers = ["VTI", "SPY", "QQQ", "VXUS", "VEA", "INDA", "EWG", "IEF", "TIP", "SHV", "HYG", "GLD"]
    data: dict[str, np.ndarray] = {}
    for idx, t in enumerate(tickers):
        drift = 0.00055 if t in {"QQQ", "GLD", "INDA"} else (0.00018 if t in {"SHV", "IEF", "TIP"} else 0.00038)
        vol = 0.0006 if t == "SHV" else (0.004 if t in {"IEF", "TIP", "HYG"} else 0.011)
        rets = rng.normal(drift, vol, size=len(dates))
        data[t] = 100.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(data, index=dates)


def _sqlite_url(tmp_path: Path, name: str) -> str:
    db_file = tmp_path / name
    url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(url)
    Base.metadata.create_all(engine)
    return url


def test_shadow_nav_exact_alpha_decomposition_and_zero_override_equivalence() -> None:
    px = _synthetic_prices()
    spy = px["SPY"]

    # Case 1: Zero override -> Discretionary must equal Pure System identically, Human Alpha = 0.0 bps
    decs_zero = [
        {
            "id": "d1",
            "decision_date": date(2025, 3, 3),
            "policy_saa_weights": {"VTI": 0.50, "IEF": 0.30, "SHV": 0.20},
            "system_optimal_weights": {"VTI": 0.40, "QQQ": 0.20, "IEF": 0.20, "GLD": 0.20},
            "approved_weights": {"VTI": 0.40, "QQQ": 0.20, "IEF": 0.20, "GLD": 0.20},
            "override_flag": False,
        },
        {
            "id": "d2",
            "decision_date": date(2025, 9, 2),
            "policy_saa_weights": {"VTI": 0.50, "IEF": 0.30, "SHV": 0.20},
            "system_optimal_weights": {"VTI": 0.35, "QQQ": 0.25, "IEF": 0.20, "GLD": 0.20},
            "approved_weights": {"VTI": 0.35, "QQQ": 0.25, "IEF": 0.20, "GLD": 0.20},
            "override_flag": False,
        },
    ]
    nav_zero, m_zero = simulate_three_curve_shadow_nav(decs_zero, px, spy, initial_nav=100.0, slippage_bps=10.0)
    assert not nav_zero.empty
    assert np.allclose(nav_zero["pure_system_nav"], nav_zero["discretionary_nav"], atol=1e-9)
    assert m_zero.human_override_alpha_bps == pytest.approx(0.0, abs=1e-6)
    assert m_zero.total_active_alpha_bps == pytest.approx(m_zero.system_signal_alpha_bps, abs=1e-4)

    # Case 2: Active override -> Total Active Alpha == System Signal Alpha + Human Override Alpha
    decs_ov = [
        {
            **decs_zero[0],
            "approved_weights": {"VTI": 0.25, "QQQ": 0.35, "IEF": 0.15, "GLD": 0.25},
            "override_flag": True,
        },
        decs_zero[1],
    ]
    nav_ov, m_ov = simulate_three_curve_shadow_nav(decs_ov, px, spy, initial_nav=100.0, slippage_bps=10.0)
    assert not nav_ov.empty
    assert m_ov.override_count == 1
    assert m_ov.decision_count == 2
    assert m_ov.total_active_alpha_bps == pytest.approx(
        m_ov.system_signal_alpha_bps + m_ov.human_override_alpha_bps,
        abs=0.05,
    )
    assert m_ov.cum_discretionary_friction_bps > 0.0


def test_paper_trades_cash_neutral_and_no_trade_buffer() -> None:
    prior = {"VTI": 0.40, "IEF": 0.30, "SHV": 0.20, "GLD": 0.10}
    target = {"VTI": 0.402, "IEF": 0.298, "SHV": 0.14, "GLD": 0.16}
    trades = generate_paper_trades(
        prior_weights=prior,
        approved_weights=target,
        portfolio_value_usd=1_000_000.0,
        slippage_bps=10.0,
        no_trade_buffer_pct=0.5,
        latest_prices={"VTI": 280.0, "GLD": 240.0, "SHV": 110.0},
        trade_date=date(2025, 6, 2),
    )
    by_t = {tr.ticker: tr for tr in trades}
    assert by_t["VTI"].action == "HOLD" and by_t["VTI"].notional_usd == 0.0
    assert by_t["IEF"].action == "HOLD" and by_t["IEF"].notional_usd == 0.0
    assert by_t["GLD"].action == "BUY" and by_t["GLD"].notional_usd == pytest.approx(60_000.0)
    assert by_t["SHV"].action == "SELL" and by_t["SHV"].notional_usd == pytest.approx(60_000.0)
    assert by_t["GLD"].exec_price == pytest.approx(240.0)
    assert compute_override_l1_delta(prior, target) == pytest.approx(0.062)


def test_commit_decision_governance_validation_and_persistence(tmp_path: Path) -> None:
    url = _sqlite_url(tmp_path, "ledger_commit.db")
    seed_database(database_url=url)
    px = _synthetic_prices()
    spy = px["SPY"]

    with get_session(url) as s:
        clients = list_clients(s)
        maya = next(c for c in clients if c.name == "Maya Chen")
        ver = list_ips_versions(s, maya.id)[0]
        cid, vid = maya.id, ver.id

    base_pol = {"VTI": 0.50, "IEF": 0.30, "SHV": 0.20}
    base_sys = {"VTI": 0.45, "IEF": 0.30, "SHV": 0.15, "GLD": 0.10}

    # 1. Invalid simplex sum rejected
    bad_sum = DecisionProposal(
        client_id=cid,
        ips_version_id=vid,
        decision_date=date(2025, 6, 2),
        solver_method="bl_mvo",
        portfolio_value_usd=1_000_000.0,
        policy_saa_weights=base_pol,
        system_optimal_weights=base_sys,
        approved_weights={"VTI": 0.60, "IEF": 0.60},
    )
    with pytest.raises(ValueError, match="sum to 100.0%"):
        with get_session(url) as s:
            commit_decision(s, bad_sum, px, spy)

    # 2. Override > 0.5% without written thesis rejected
    missing_thesis = DecisionProposal(
        client_id=cid,
        ips_version_id=vid,
        decision_date=date(2025, 6, 2),
        solver_method="bl_mvo",
        portfolio_value_usd=1_000_000.0,
        policy_saa_weights=base_pol,
        system_optimal_weights=base_sys,
        approved_weights={"VTI": 0.35, "IEF": 0.30, "SHV": 0.15, "GLD": 0.20},
        override_thesis="   ",
    )
    with pytest.raises(ValueError, match="Override governance requires a written thesis"):
        with get_session(url) as s:
            commit_decision(s, missing_thesis, px, spy)

    # 3. Valid override with thesis persists DecisionRecord, PaperTrades, and ShadowNavPoints atomically
    valid_override = missing_thesis.model_copy(
        update={"override_thesis": "Increased gold inflation hedge to 20% ahead of fiscal deficit surprise."}
    )
    with get_session(url) as s:
        rec, metrics = commit_decision(s, valid_override, px, spy)
        assert rec.override_flag is True
        assert rec.override_l1_delta == pytest.approx(0.10)
        assert metrics.decision_count == 1
        assert metrics.trading_days > 50

    with get_session(url) as s:
        decs = list_decisions_for_client(s, cid)
        trades = list_paper_trades_for_client(s, cid, decision_id=decs[0].id)
        nav_pts = get_shadow_nav_series(s, cid)
        assert len(decs) == 1
        assert len(trades) >= 2
        assert len(nav_pts) > 50


def test_seed_demo_decision_histories_is_idempotent(tmp_path: Path) -> None:
    url = _sqlite_url(tmp_path, "ledger_seed.db")
    seed_database(database_url=url)
    px = _synthetic_prices()

    def _fake_fetcher(tickers: tuple[str, ...], years: int) -> pd.DataFrame:
        return px

    with get_session(url) as s:
        first = seed_demo_decision_histories(s, price_fetcher=_fake_fetcher)
        assert first == {"seeded": 3, "skipped": 0}

    with get_session(url) as s:
        second = seed_demo_decision_histories(s, price_fetcher=_fake_fetcher)
        assert second == {"seeded": 0, "skipped": 3}

        clients = list_clients(s)
        for name in ("Maya Chen", "Devon Brooks", "Robert & Elena Vance"):
            c = next(x for x in clients if x.name == name)
            decs = list_decisions_for_client(s, c.id)
            nav = get_shadow_nav_series(s, c.id)
            assert len(decs) == 4
            assert len(nav) > 100
            assert any(d.override_flag and d.override_thesis for d in decs)


def test_alembic_decision_ledger_migration_upgrade_downgrade_roundtrip(tmp_path: Path, monkeypatch) -> None:
    """Verify 20261206_0002 migration cleanly creates and drops only the 3 new ledger tables."""
    db_file = tmp_path / "alembic_test.db"
    url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.delenv("CLOUD_SQL_CONNECTION_NAME", raising=False)

    # Pre-create the 5 baseline tables at revision 20261201_0001 (0001 uses PG now(); test 0002 cleanly)
    engine = get_engine(url)
    base_tables = [
        Base.metadata.tables[t]
        for t in ("clients", "ips_versions", "target_allocations", "portfolio_snapshots", "rebalance_events")
    ]
    Base.metadata.create_all(engine, tables=base_tables)

    root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(root / "alembic.ini"))
    command.stamp(alembic_cfg, "20261201_0001")

    command.upgrade(alembic_cfg, "head")
    tables_after_up = set(inspect(engine).get_table_names())
    assert {"decision_records", "paper_trades", "shadow_nav_history"} <= tables_after_up

    command.downgrade(alembic_cfg, "20261201_0001")
    tables_after_down = set(inspect(engine).get_table_names())
    assert "decision_records" not in tables_after_down
    assert "paper_trades" not in tables_after_down
    assert "shadow_nav_history" not in tables_after_down
    assert {"clients", "ips_versions", "target_allocations", "portfolio_snapshots", "rebalance_events"} <= tables_after_down

    command.upgrade(alembic_cfg, "head")
    assert {"decision_records", "paper_trades", "shadow_nav_history"} <= set(inspect(engine).get_table_names())
