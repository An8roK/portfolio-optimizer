"""Initial 5-table PostgreSQL OLTP schema for IPS Governance & Portfolio Construction.

Revision ID: 20261201_0001
Revises:
Create Date: 2026-12-01 20:00:00
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261201_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "clients",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("persona_tag", sa.String(length=100), nullable=False),
        sa.Column("tax_bracket", sa.Numeric(precision=5, scale=4), nullable=False),
        sa.Column("horizon_years", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("tax_bracket >= 0 AND tax_bracket <= 0.60", name="ck_clients_tax_bracket"),
        sa.CheckConstraint("horizon_years >= 1 AND horizon_years <= 100", name="ck_clients_horizon"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
    )
    op.create_index("ix_clients_name", "clients", ["name"], unique=True)

    op.create_table(
        "ips_versions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("client_id", sa.Integer(), nullable=False),
        sa.Column("version_num", sa.Integer(), nullable=False),
        sa.Column("rrttllu_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("compiled_constraints_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("conflict_flags", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("version_num >= 1", name="ck_ips_version_num_positive"),
        sa.CheckConstraint(
            "status IN ('draft', 'active', 'superseded', 'archived')",
            name="ck_ips_status_valid",
        ),
        sa.ForeignKeyConstraint(["client_id"], ["clients.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("client_id", "version_num", name="uq_ips_client_version"),
    )
    op.create_index("ix_ips_versions_client_id", "ips_versions", ["client_id"], unique=False)

    op.create_table(
        "target_allocations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("ips_version_id", sa.Integer(), nullable=False),
        sa.Column("ticker", sa.String(length=16), nullable=False),
        sa.Column("target_weight", sa.Numeric(precision=7, scale=6), nullable=False),
        sa.Column("min_band", sa.Numeric(precision=7, scale=6), nullable=False),
        sa.Column("max_band", sa.Numeric(precision=7, scale=6), nullable=False),
        sa.CheckConstraint("target_weight >= 0 AND target_weight <= 1", name="ck_target_weight_range"),
        sa.CheckConstraint("min_band >= 0 AND min_band <= target_weight", name="ck_min_band_valid"),
        sa.CheckConstraint("max_band >= target_weight AND max_band <= 1", name="ck_max_band_valid"),
        sa.ForeignKeyConstraint(["ips_version_id"], ["ips_versions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("ips_version_id", "ticker", name="uq_target_alloc_version_ticker"),
    )
    op.create_index(
        "ix_target_allocations_ips_version_id",
        "target_allocations",
        ["ips_version_id"],
        unique=False,
    )

    op.create_table(
        "portfolio_snapshots",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("client_id", sa.Integer(), nullable=False),
        sa.Column("as_of_date", sa.Date(), nullable=False),
        sa.Column("holdings_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("total_value", sa.Numeric(precision=16, scale=2), nullable=False),
        sa.CheckConstraint("total_value > 0", name="ck_snapshot_total_value_positive"),
        sa.ForeignKeyConstraint(["client_id"], ["clients.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_portfolio_snapshots_client_id", "portfolio_snapshots", ["client_id"], unique=False)
    op.create_index("ix_portfolio_snapshots_as_of_date", "portfolio_snapshots", ["as_of_date"], unique=False)

    op.create_table(
        "rebalance_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("client_id", sa.Integer(), nullable=False),
        sa.Column("ips_version_id", sa.Integer(), nullable=False),
        sa.Column("snapshot_id", sa.Integer(), nullable=False),
        sa.Column("trades_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("max_drift_pct", sa.Numeric(precision=7, scale=6), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "max_drift_pct >= 0 AND max_drift_pct <= 1",
            name="ck_rebalance_max_drift_range",
        ),
        sa.ForeignKeyConstraint(["client_id"], ["clients.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["ips_version_id"], ["ips_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["snapshot_id"], ["portfolio_snapshots.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_rebalance_events_client_id", "rebalance_events", ["client_id"], unique=False)
    op.create_index(
        "ix_rebalance_events_ips_version_id",
        "rebalance_events",
        ["ips_version_id"],
        unique=False,
    )
    op.create_index(
        "ix_rebalance_events_snapshot_id",
        "rebalance_events",
        ["snapshot_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("rebalance_events")
    op.drop_table("portfolio_snapshots")
    op.drop_table("target_allocations")
    op.drop_table("ips_versions")
    op.drop_table("clients")
