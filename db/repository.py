"""Data-access repository functions for Clients, IPS Versions, Snapshots, and Rebalance Events."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session, selectinload

from core.engine.contracts import ConstraintSpec
from core.ips.intake import ConflictFlag, RRTTLLUProfile
from core.ips.rebalancer import RebalancePlan, compute_clamped_corridor
from db.models import (
    Client,
    DecisionRecord,
    IPSVersion,
    PaperTrade,
    PortfolioSnapshot,
    RebalanceEvent,
    ShadowNavPoint,
    TargetAllocation,
)


def _dec6(value: float) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)


def _dec4(value: float) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def _dec2(value: float) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def list_clients(session: Session) -> list[Client]:
    """Return all clients ordered alphabetically with latest versions accessible."""
    stmt = (
        select(Client)
        .options(selectinload(Client.ips_versions))
        .order_by(Client.id.asc())
    )
    return list(session.scalars(stmt).all())


def get_client(session: Session, client_id: int) -> Client | None:
    """Fetch a single client with IPS versions and snapshots."""
    stmt = (
        select(Client)
        .where(Client.id == client_id)
        .options(
            selectinload(Client.ips_versions).selectinload(IPSVersion.target_allocations),
            selectinload(Client.snapshots),
            selectinload(Client.rebalance_events),
        )
    )
    return session.scalar(stmt)


def create_client(
    session: Session,
    name: str,
    persona_tag: str,
    tax_bracket: float,
    horizon_years: int,
) -> Client:
    """Insert a new client record."""
    client = Client(
        name=name.strip(),
        persona_tag=persona_tag.strip(),
        tax_bracket=_dec4(tax_bracket),
        horizon_years=int(horizon_years),
    )
    session.add(client)
    session.flush()
    return client


def get_ips_version(session: Session, ips_version_id: int) -> IPSVersion | None:
    """Fetch an IPS version with parent client and target allocations eager-loaded."""
    stmt = (
        select(IPSVersion)
        .where(IPSVersion.id == ips_version_id)
        .options(
            selectinload(IPSVersion.client),
            selectinload(IPSVersion.target_allocations),
        )
    )
    return session.scalar(stmt)


def list_ips_versions(session: Session, client_id: int) -> list[IPSVersion]:
    """Return immutable IPS version history for a client (newest first)."""
    stmt = (
        select(IPSVersion)
        .where(IPSVersion.client_id == client_id)
        .options(selectinload(IPSVersion.target_allocations))
        .order_by(IPSVersion.version_num.desc())
    )
    return list(session.scalars(stmt).all())


def create_ips_version(
    session: Session,
    client_id: int,
    profile: RRTTLLUProfile,
    spec: ConstraintSpec,
    conflicts: list[ConflictFlag],
    target_weights: dict[str, float],
    status: str = "active",
) -> IPSVersion:
    """Create a new immutable IPS version (auto-incrementing version_num) and supersede prior active."""
    max_ver = session.scalar(
        select(func.max(IPSVersion.version_num)).where(IPSVersion.client_id == client_id)
    )
    next_ver = int(max_ver or 0) + 1

    if status == "active":
        session.execute(
            update(IPSVersion)
            .where(IPSVersion.client_id == client_id, IPSVersion.status == "active")
            .values(status="superseded")
        )

    # Keep client summary metadata synchronized with latest active IPS.
    session.execute(
        update(Client)
        .where(Client.id == client_id)
        .values(
            tax_bracket=_dec4(profile.tax_bracket),
            horizon_years=int(profile.horizon_years),
        )
    )

    version = IPSVersion(
        client_id=client_id,
        version_num=next_ver,
        rrttllu_json=profile.model_dump(mode="json"),
        compiled_constraints_json=spec.model_dump(mode="json"),
        conflict_flags=[c.model_dump(mode="json") for c in conflicts],
        status=status,
    )
    session.add(version)
    session.flush()

    for ticker, weight in target_weights.items():
        w = max(0.0, min(1.0, float(weight)))
        min_b, max_b = compute_clamped_corridor(ticker, w, spec)
        alloc = TargetAllocation(
            ips_version_id=version.id,
            ticker=ticker.strip().upper(),
            target_weight=_dec6(w),
            min_band=_dec6(min_b),
            max_band=_dec6(max_b),
        )
        session.add(alloc)

    session.flush()
    return version


def save_portfolio_snapshot(
    session: Session,
    client_id: int,
    as_of_date: date,
    holdings: dict[str, float],
) -> PortfolioSnapshot:
    """Persist a point-in-time dollar holdings snapshot for drift tracking."""
    clean = {k.strip().upper(): round(max(float(v), 0.0), 2) for k, v in holdings.items() if float(v) > 0}
    total = sum(clean.values())
    if total <= 0:
        raise ValueError("Portfolio snapshot total value must be greater than $0.")

    snap = PortfolioSnapshot(
        client_id=client_id,
        as_of_date=as_of_date,
        holdings_json=clean,
        total_value=_dec2(total),
    )
    session.add(snap)
    session.flush()
    return snap


def get_latest_snapshot(session: Session, client_id: int) -> PortfolioSnapshot | None:
    """Return the most recent holdings snapshot for a client."""
    stmt = (
        select(PortfolioSnapshot)
        .where(PortfolioSnapshot.client_id == client_id)
        .order_by(PortfolioSnapshot.as_of_date.desc(), PortfolioSnapshot.id.desc())
        .limit(1)
    )
    return session.scalar(stmt)


def record_rebalance_event(
    session: Session,
    client_id: int,
    ips_version_id: int,
    snapshot_id: int,
    plan: RebalancePlan,
) -> RebalanceEvent:
    """Persist an auditable rebalance trade blotter generated from a drift check."""
    event = RebalanceEvent(
        client_id=client_id,
        ips_version_id=ips_version_id,
        snapshot_id=snapshot_id,
        trades_json=[order.model_dump(mode="json") for order in plan.orders],
        max_drift_pct=_dec6(min(max(plan.max_drift_pct, 0.0), 1.0)),
    )
    session.add(event)
    session.flush()
    return event


def list_rebalance_events(session: Session, client_id: int, limit: int = 10) -> list[RebalanceEvent]:
    """Fetch recent rebalance audit events for a client."""
    stmt = (
        select(RebalanceEvent)
        .where(RebalanceEvent.client_id == client_id)
        .order_by(RebalanceEvent.created_at.desc())
        .limit(limit)
    )
    return list(session.scalars(stmt).all())


# ---------------------------------------------------------------------------
# Phase 3: Decision Journal, Paper Trades & 3-Curve Shadow NAV Repository
# ---------------------------------------------------------------------------


def create_decision_with_trades(
    session: Session,
    *,
    client_id: int,
    ips_version_id: int,
    decision_date: date,
    solver_method: str,
    signal_as_of_date: date | None,
    signal_snapshot_json: dict[str, Any],
    policy_saa_weights: dict[str, float],
    system_optimal_weights: dict[str, float],
    approved_weights: dict[str, float],
    override_flag: bool,
    override_l1_delta: float,
    override_thesis: str,
    est_friction_bps: float,
    portfolio_value_usd: float,
    trades: list[dict[str, Any]],
    decision_id: str | None = None,
) -> DecisionRecord:
    """Atomically insert an immutable DecisionRecord together with its PaperTrade fills."""
    rec_id = decision_id or str(uuid4())
    record = DecisionRecord(
        id=rec_id,
        client_id=client_id,
        ips_version_id=ips_version_id,
        decision_date=decision_date,
        solver_method=solver_method,
        signal_as_of_date=signal_as_of_date,
        signal_snapshot_json=signal_snapshot_json,
        policy_saa_weights_json={k: round(float(v), 6) for k, v in policy_saa_weights.items()},
        system_optimal_weights_json={k: round(float(v), 6) for k, v in system_optimal_weights.items()},
        approved_weights_json={k: round(float(v), 6) for k, v in approved_weights.items()},
        override_flag=bool(override_flag),
        override_l1_delta=round(float(override_l1_delta), 6),
        override_thesis=str(override_thesis or "").strip(),
        est_friction_bps=round(float(est_friction_bps), 4),
        portfolio_value_usd=round(float(portfolio_value_usd), 2),
    )
    session.add(record)
    session.flush()

    for tr in trades:
        pt = PaperTrade(
            decision_id=rec_id,
            client_id=client_id,
            trade_date=tr.get("trade_date", decision_date),
            ticker=str(tr["ticker"]).strip().upper(),
            action=str(tr["action"]).strip().upper(),
            prior_weight=round(float(tr.get("prior_weight", 0.0)), 6),
            target_weight=round(float(tr.get("target_weight", 0.0)), 6),
            delta_weight=round(float(tr.get("delta_weight", 0.0)), 6),
            notional_usd=round(max(float(tr.get("notional_usd", 0.0)), 0.0), 2),
            exec_price=float(tr["exec_price"]) if tr.get("exec_price") is not None else None,
            est_slippage_bps=round(max(float(tr.get("est_slippage_bps", 0.0)), 0.0), 4),
        )
        session.add(pt)

    session.flush()
    return record


def list_decisions_for_client(session: Session, client_id: int) -> list[DecisionRecord]:
    """Return all committed DecisionRecords for a client ordered newest first."""
    stmt = (
        select(DecisionRecord)
        .where(DecisionRecord.client_id == client_id)
        .options(selectinload(DecisionRecord.paper_trades))
        .order_by(DecisionRecord.decision_date.desc(), DecisionRecord.created_at.desc())
    )
    return list(session.scalars(stmt).all())


def get_decision_by_id(session: Session, decision_id: str) -> DecisionRecord | None:
    """Fetch a single DecisionRecord with eager-loaded paper trades."""
    stmt = (
        select(DecisionRecord)
        .where(DecisionRecord.id == decision_id)
        .options(selectinload(DecisionRecord.paper_trades))
    )
    return session.scalar(stmt)


def list_paper_trades_for_client(
    session: Session,
    client_id: int,
    decision_id: str | None = None,
) -> list[PaperTrade]:
    """Return PaperTrade fills for a client, optionally filtered to a single DecisionRecord."""
    stmt = select(PaperTrade).where(PaperTrade.client_id == client_id)
    if decision_id is not None:
        stmt = stmt.where(PaperTrade.decision_id == decision_id)
    stmt = stmt.order_by(PaperTrade.trade_date.desc(), PaperTrade.notional_usd.desc(), PaperTrade.ticker.asc())
    return list(session.scalars(stmt).all())


def upsert_shadow_nav_series(
    session: Session,
    client_id: int,
    points: list[dict[str, Any]],
) -> int:
    """Replace the client's mark-to-market Shadow NAV curve atomically inside the active transaction."""
    session.execute(delete(ShadowNavPoint).where(ShadowNavPoint.client_id == client_id))
    session.flush()
    for pt in points:
        row = ShadowNavPoint(
            client_id=client_id,
            nav_date=pt["nav_date"],
            policy_saa_nav=float(pt["policy_saa_nav"]),
            pure_system_nav=float(pt["pure_system_nav"]),
            discretionary_nav=float(pt["discretionary_nav"]),
            benchmark_spy_nav=float(pt["benchmark_spy_nav"]),
            active_decision_id=pt.get("active_decision_id"),
            cum_system_friction_bps=float(pt.get("cum_system_friction_bps", 0.0)),
            cum_discretionary_friction_bps=float(pt.get("cum_discretionary_friction_bps", 0.0)),
        )
        session.add(row)
    session.flush()
    return len(points)


def get_shadow_nav_series(session: Session, client_id: int) -> list[ShadowNavPoint]:
    """Return chronological 3-curve Shadow NAV points for a client."""
    stmt = (
        select(ShadowNavPoint)
        .where(ShadowNavPoint.client_id == client_id)
        .order_by(ShadowNavPoint.nav_date.asc())
    )
    return list(session.scalars(stmt).all())
