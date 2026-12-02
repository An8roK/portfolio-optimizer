"""Data-access repository functions for Clients, IPS Versions, Snapshots, and Rebalance Events."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, selectinload

from core.engine.contracts import ConstraintSpec
from core.ips.intake import ConflictFlag, RRTTLLUProfile
from core.ips.rebalancer import RebalancePlan, compute_clamped_corridor
from db.models import (
    Client,
    IPSVersion,
    PortfolioSnapshot,
    RebalanceEvent,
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
