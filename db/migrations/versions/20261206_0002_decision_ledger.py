"""Add Stage 4 Decision Journal, Paper Trades, and 3-Curve Shadow NAV tables.

Revision ID: 20261206_0002
Revises: 20261201_0001
Create Date: 2026-12-06 14:00:00
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261206_0002"
down_revision = "20261201_0001"
branch_labels = None
depends_on = None

# Portable JSONB on PostgreSQL and standard JSON on SQLite for offline tests.
_JSONB = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.create_table(
        "decision_records",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("client_id", sa.Integer(), nullable=False),
        sa.Column("ips_version_id", sa.Integer(), nullable=False),
        sa.Column("decision_date", sa.Date(), nullable=False),
        sa.Column("solver_method", sa.String(length=32), nullable=False),
        sa.Column("signal_as_of_date", sa.Date(), nullable=True),
        sa.Column("signal_snapshot_json", _JSONB, nullable=False),
        sa.Column("policy_saa_weights_json", _JSONB, nullable=False),
        sa.Column("system_optimal_weights_json", _JSONB, nullable=False),
        sa.Column("approved_weights_json", _JSONB, nullable=False),
        sa.Column("override_flag", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("override_l1_delta", sa.Float(), nullable=False, server_default="0"),
        sa.Column("override_thesis", sa.Text(), nullable=False, server_default=""),
        sa.Column("est_friction_bps", sa.Float(), nullable=False, server_default="0"),
        sa.Column("portfolio_value_usd", sa.Float(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "override_l1_delta >= 0 AND override_l1_delta <= 1",
            name="ck_decision_override_delta",
        ),
        sa.CheckConstraint("est_friction_bps >= 0", name="ck_decision_friction_nonneg"),
        sa.CheckConstraint("portfolio_value_usd > 0", name="ck_decision_port_val_pos"),
        sa.ForeignKeyConstraint(["client_id"], ["clients.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["ips_version_id"], ["ips_versions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_decision_records_client_id", "decision_records", ["client_id"], unique=False)
    op.create_index("ix_decision_records_ips_version_id", "decision_records", ["ips_version_id"], unique=False)
    op.create_index("ix_decision_records_decision_date", "decision_records", ["decision_date"], unique=False)

    op.create_table(
        "paper_trades",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("decision_id", sa.String(length=36), nullable=False),
        sa.Column("client_id", sa.Integer(), nullable=False),
        sa.Column("trade_date", sa.Date(), nullable=False),
        sa.Column("ticker", sa.String(length=16), nullable=False),
        sa.Column("action", sa.String(length=8), nullable=False),
        sa.Column("prior_weight", sa.Float(), nullable=False),
        sa.Column("target_weight", sa.Float(), nullable=False),
        sa.Column("delta_weight", sa.Float(), nullable=False),
        sa.Column("notional_usd", sa.Float(), nullable=False),
        sa.Column("exec_price", sa.Float(), nullable=True),
        sa.Column("est_slippage_bps", sa.Float(), nullable=False, server_default="0"),
        sa.CheckConstraint("action IN ('BUY', 'SELL', 'HOLD')", name="ck_paper_trade_action"),
        sa.CheckConstraint("notional_usd >= 0", name="ck_paper_trade_notional_nonneg"),
        sa.ForeignKeyConstraint(["decision_id"], ["decision_records.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["client_id"], ["clients.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_paper_trades_decision_id", "paper_trades", ["decision_id"], unique=False)
    op.create_index("ix_paper_trades_client_id", "paper_trades", ["client_id"], unique=False)
    op.create_index("ix_paper_trades_trade_date", "paper_trades", ["trade_date"], unique=False)

    op.create_table(
        "shadow_nav_history",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("client_id", sa.Integer(), nullable=False),
        sa.Column("nav_date", sa.Date(), nullable=False),
        sa.Column("policy_saa_nav", sa.Float(), nullable=False),
        sa.Column("pure_system_nav", sa.Float(), nullable=False),
        sa.Column("discretionary_nav", sa.Float(), nullable=False),
        sa.Column("benchmark_spy_nav", sa.Float(), nullable=False),
        sa.Column("active_decision_id", sa.String(length=36), nullable=True),
        sa.Column("cum_system_friction_bps", sa.Float(), nullable=False, server_default="0"),
        sa.Column("cum_discretionary_friction_bps", sa.Float(), nullable=False, server_default="0"),
        sa.ForeignKeyConstraint(["client_id"], ["clients.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["active_decision_id"], ["decision_records.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("client_id", "nav_date", name="uq_shadow_nav_client_date"),
    )
    op.create_index("ix_shadow_nav_history_client_id", "shadow_nav_history", ["client_id"], unique=False)
    op.create_index("ix_shadow_nav_history_nav_date", "shadow_nav_history", ["nav_date"], unique=False)


def downgrade() -> None:
    op.drop_table("shadow_nav_history")
    op.drop_table("paper_trades")
    op.drop_table("decision_records")
