"""Idempotent PostgreSQL seed script populating 7 institutional WealthTech client personas."""

from __future__ import annotations

from datetime import date, timedelta
import sys
from pathlib import Path

from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.ips.compiler import compile_ips_to_constraints
from core.ips.presets import PERSONA_PRESETS
from core.ips.rebalancer import compute_drift_and_rebalance
from db.models import Client
from db.repository import (
    create_client,
    create_ips_version,
    record_rebalance_event,
    save_portfolio_snapshot,
)
from db.session import get_session


def seed_database(database_url: str | None = None) -> dict[str, int]:
    """Idempotently seed all 7 institutional client personas without mutating existing rows."""
    created_clients = 0
    skipped_clients = 0

    with get_session(database_url) as session:
        for preset in PERSONA_PRESETS:
            existing = session.scalar(select(Client).where(Client.name == preset.name))
            if existing is not None:
                skipped_clients += 1
                continue

            client = create_client(
                session=session,
                name=preset.name,
                persona_tag=preset.persona_tag,
                tax_bracket=preset.profile.tax_bracket,
                horizon_years=preset.profile.horizon_years,
            )

            version_sequence = []
            if preset.v1_profile is not None and preset.v1_target_weights is not None:
                version_sequence.append((preset.v1_profile, preset.v1_target_weights))
            version_sequence.append((preset.profile, preset.target_weights))

            latest_version = None
            for profile, target_weights in version_sequence:
                spec, conflicts = compile_ips_to_constraints(profile)
                latest_version = create_ips_version(
                    session=session,
                    client_id=client.id,
                    profile=profile,
                    spec=spec,
                    conflicts=conflicts,
                    target_weights=target_weights,
                    status="active",
                )

            snap = save_portfolio_snapshot(
                session=session,
                client_id=client.id,
                as_of_date=date.today() - timedelta(days=1),
                holdings=preset.snapshot_holdings,
            )

            if latest_version is not None:
                latest_spec, _ = compile_ips_to_constraints(preset.profile)
                plan = compute_drift_and_rebalance(
                    holdings_values=preset.snapshot_holdings,
                    target_weights=preset.target_weights,
                    rebalance_band_pct=preset.profile.rebalance_band_pct,
                    constraint_spec=latest_spec,
                    tax_bracket=preset.profile.tax_bracket,
                )
                record_rebalance_event(
                    session=session,
                    client_id=client.id,
                    ips_version_id=latest_version.id,
                    snapshot_id=snap.id,
                    plan=plan,
                )

            created_clients += 1

    return {"created": created_clients, "skipped": skipped_clients}


if __name__ == "__main__":
    summary = seed_database()
    print(f"Seed complete: created={summary['created']}, skipped={summary['skipped']}")
