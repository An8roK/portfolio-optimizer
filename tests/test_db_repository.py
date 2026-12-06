"""In-memory / temporary SQLite repository, 7-persona seeding, and legacy JSON compatibility tests."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from core.engine.contracts import ConstraintSpec
from core.ips.compiler import compile_ips_to_constraints
from core.ips.intake import RRTTLLUProfile
from core.ips.rebalancer import compute_drift_and_rebalance
from db.models import Base, IPSVersion
from db.repository import (
    create_client,
    create_ips_version,
    get_client,
    get_ips_version,
    get_latest_snapshot,
    list_clients,
    list_ips_versions,
    list_rebalance_events,
    record_rebalance_event,
    save_portfolio_snapshot,
)
from db.seed import seed_database
from db.session import get_engine, get_session


def _sqlite_url(tmp_path: Path, name: str = "ips_test.db") -> str:
    db_file = tmp_path / name
    url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(url)
    Base.metadata.create_all(engine)
    return url


def test_idempotent_seven_persona_seeding(tmp_path: Path) -> None:
    url = _sqlite_url(tmp_path, "seed_7.db")

    first = seed_database(database_url=url)
    assert first == {"created": 7, "skipped": 0}

    # Running seeder a second time must be 100% idempotent.
    second = seed_database(database_url=url)
    assert second == {"created": 0, "skipped": 7}

    with get_session(url) as session:
        clients = list_clients(session)
        assert len(clients) == 7
        names = [c.name for c in clients]
        assert "Maya Chen" in names
        assert "Robert & Elena Vance" in names
        assert "Pacific Coast STEM Foundation" in names
        assert "Arjun & Priya Nair" in names
        assert "Devon Brooks" in names
        assert "Elena Morales" in names
        assert "Daniel Kim" in names

        # Maya Chen preserves immutable v1 -> v2 history
        maya = next(c for c in clients if c.name == "Maya Chen")
        versions = list_ips_versions(session, maya.id)
        assert len(versions) == 2
        assert versions[0].version_num == 2 and versions[0].status == "active"
        assert versions[1].version_num == 1 and versions[1].status == "superseded"


def test_legacy_rrttllu_and_constraint_spec_json_deserializes_cleanly(tmp_path: Path) -> None:
    """Verify legacy Cloud SQL rows missing Phase-1 optional fields still hydrate with safe defaults."""
    url = _sqlite_url(tmp_path, "legacy_compat.db")

    legacy_rrttllu_payload = {
        "target_annual_return": 0.08,
        "risk_ability": "High",
        "risk_willingness": "Moderate",
        "max_acceptable_drawdown": 0.20,
        "horizon_years": 15,
        "tax_bracket": 0.35,
        "account_type": "Taxable",
        "portfolio_value": 2_000_000.0,
        "investment_universe": ["VTI", "BND", "SGOV"],
        "excluded_tickers": [],
    }
    legacy_spec_payload = {
        "tickers": ["VTI", "BND", "SGOV"],
        "default_min_weight": 0.0,
        "default_max_weight": 0.40,
        "max_volatility": 0.14,
        "min_liquidity_pct": 0.15,
        "objective": "Max Sharpe",
        "risk_free_rate": 0.0425,
    }

    with get_session(url) as session:
        client = create_client(session, "Legacy Client", "Pre-Phase1", 0.35, 15)
        legacy_ver = IPSVersion(
            client_id=client.id,
            version_num=1,
            rrttllu_json=legacy_rrttllu_payload,
            compiled_constraints_json=legacy_spec_payload,
            conflict_flags=[],
            status="active",
        )
        session.add(legacy_ver)
        session.flush()
        ver_id = legacy_ver.id

    with get_session(url) as session:
        fetched = get_ips_version(session, ver_id)
        assert fetched is not None
        profile = RRTTLLUProfile.model_validate(fetched.rrttllu_json)
        spec = ConstraintSpec.model_validate(fetched.compiled_constraints_json)

        assert profile.horizon_type == "FINITE"
        assert profile.credit_veto_tier == "ELEVATED"
        assert profile.max_satellite_holdings == 10
        assert profile.min_factor_coverage_pct == 50.0
        assert profile.optimization_method == "bl_mvo"
        assert len(profile.eligible_asset_classes) == 5
        assert len(profile.eligible_markets) == 4

        assert spec.horizon_type == "FINITE"
        assert spec.credit_veto_tier == "ELEVATED"
        assert spec.max_satellite_holdings == 10
        assert spec.optimization_method == "bl_mvo"


def test_repository_versioning_snapshot_and_rebalance_audit(tmp_path: Path) -> None:
    url = _sqlite_url(tmp_path, "repo_crud.db")
    profile = RRTTLLUProfile(portfolio_value=1_000_000.0, investment_universe=["VTI", "BND", "SGOV"])
    spec, conflicts = compile_ips_to_constraints(profile)
    weights = {"VTI": 0.50, "BND": 0.30, "SGOV": 0.20}

    with get_session(url) as session:
        client = create_client(session, "Audit Test Client", "Test", 0.30, 10)
        v1 = create_ips_version(session, client.id, profile, spec, conflicts, weights)
        v2 = create_ips_version(
            session,
            client.id,
            profile.model_copy(update={"credit_veto_tier": "WATCH"}),
            spec,
            conflicts,
            weights,
        )
        snap = save_portfolio_snapshot(
            session, client.id, date(2026, 12, 5), {"VTI": 650_000.0, "BND": 200_000.0, "SGOV": 150_000.0}
        )
        plan = compute_drift_and_rebalance(snap.holdings_json, weights, constraint_spec=spec)
        record_rebalance_event(session, client.id, v2.id, snap.id, plan)
        cid = client.id
        v1_id = v1.id

    with get_session(url) as session:
        loaded = get_client(session, cid)
        assert loaded is not None
        assert len(loaded.ips_versions) == 2
        assert get_ips_version(session, v1_id).status == "superseded"
        assert get_latest_snapshot(session, cid) is not None
        assert len(list_rebalance_events(session, cid)) == 1
