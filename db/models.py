"""Normalized 5-table PostgreSQL OLTP schema for IPS Governance & Rebalancing."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Use native JSONB on PostgreSQL while retaining portability for non-PG unit test dialects.
JSONBType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    """Declarative base for all OLTP governance models."""


class Client(Base):
    """Wealth management client or institutional mandate profile."""

    __tablename__ = "clients"
    __table_args__ = (
        CheckConstraint("tax_bracket >= 0 AND tax_bracket <= 0.60", name="ck_clients_tax_bracket"),
        CheckConstraint("horizon_years >= 1 AND horizon_years <= 100", name="ck_clients_horizon"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False, unique=True, index=True)
    persona_tag: Mapped[str] = mapped_column(String(100), nullable=False)
    tax_bracket: Mapped[Decimal] = mapped_column(Numeric(5, 4), nullable=False)
    horizon_years: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    ips_versions: Mapped[list["IPSVersion"]] = relationship(
        back_populates="client",
        cascade="all, delete-orphan",
        order_by="IPSVersion.version_num.desc()",
    )
    snapshots: Mapped[list["PortfolioSnapshot"]] = relationship(
        back_populates="client",
        cascade="all, delete-orphan",
        order_by="PortfolioSnapshot.as_of_date.desc()",
    )
    rebalance_events: Mapped[list["RebalanceEvent"]] = relationship(
        back_populates="client",
        cascade="all, delete-orphan",
        order_by="RebalanceEvent.created_at.desc()",
    )
    decision_records: Mapped[list["DecisionRecord"]] = relationship(
        back_populates="client",
        cascade="all, delete-orphan",
        order_by="DecisionRecord.decision_date.desc()",
    )
    shadow_nav_points: Mapped[list["ShadowNavPoint"]] = relationship(
        back_populates="client",
        cascade="all, delete-orphan",
        order_by="ShadowNavPoint.nav_date.asc()",
    )


class IPSVersion(Base):
    """Immutable versioned Investment Policy Statement with compiled ConstraintSpec & conflicts."""

    __tablename__ = "ips_versions"
    __table_args__ = (
        UniqueConstraint("client_id", "version_num", name="uq_ips_client_version"),
        CheckConstraint("version_num >= 1", name="ck_ips_version_num_positive"),
        CheckConstraint(
            "status IN ('draft', 'active', 'superseded', 'archived')",
            name="ck_ips_status_valid",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("clients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version_num: Mapped[int] = mapped_column(Integer, nullable=False)
    rrttllu_json: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False)
    compiled_constraints_json: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False)
    conflict_flags: Mapped[list[dict[str, Any]]] = mapped_column(JSONBType, nullable=False, default=list)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="active")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    client: Mapped["Client"] = relationship(back_populates="ips_versions")
    target_allocations: Mapped[list["TargetAllocation"]] = relationship(
        back_populates="ips_version",
        cascade="all, delete-orphan",
        order_by="TargetAllocation.target_weight.desc()",
    )
    rebalance_events: Mapped[list["RebalanceEvent"]] = relationship(
        back_populates="ips_version",
        cascade="all, delete-orphan",
    )


class TargetAllocation(Base):
    """Normalized Strategic Asset Allocation weights and drift corridors for an IPS version."""

    __tablename__ = "target_allocations"
    __table_args__ = (
        UniqueConstraint("ips_version_id", "ticker", name="uq_target_alloc_version_ticker"),
        CheckConstraint("target_weight >= 0 AND target_weight <= 1", name="ck_target_weight_range"),
        CheckConstraint("min_band >= 0 AND min_band <= target_weight", name="ck_min_band_valid"),
        CheckConstraint("max_band >= target_weight AND max_band <= 1", name="ck_max_band_valid"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ips_version_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("ips_versions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    ticker: Mapped[str] = mapped_column(String(16), nullable=False)
    target_weight: Mapped[Decimal] = mapped_column(Numeric(7, 6), nullable=False)
    min_band: Mapped[Decimal] = mapped_column(Numeric(7, 6), nullable=False)
    max_band: Mapped[Decimal] = mapped_column(Numeric(7, 6), nullable=False)

    ips_version: Mapped["IPSVersion"] = relationship(back_populates="target_allocations")


class PortfolioSnapshot(Base):
    """Point-in-time dollar holdings valuation for drift monitoring."""

    __tablename__ = "portfolio_snapshots"
    __table_args__ = (
        CheckConstraint("total_value > 0", name="ck_snapshot_total_value_positive"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("clients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    holdings_json: Mapped[dict[str, float]] = mapped_column(JSONBType, nullable=False)
    total_value: Mapped[Decimal] = mapped_column(Numeric(16, 2), nullable=False)

    client: Mapped["Client"] = relationship(back_populates="snapshots")
    rebalance_events: Mapped[list["RebalanceEvent"]] = relationship(
        back_populates="snapshot",
        cascade="all, delete-orphan",
    )


class RebalanceEvent(Base):
    """Auditable record of a corridor breach check and generated buy/sell rebalance trade blotter."""

    __tablename__ = "rebalance_events"
    __table_args__ = (
        CheckConstraint(
            "max_drift_pct >= 0 AND max_drift_pct <= 1",
            name="ck_rebalance_max_drift_range",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("clients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    ips_version_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("ips_versions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    snapshot_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("portfolio_snapshots.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    trades_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONBType, nullable=False)
    max_drift_pct: Mapped[Decimal] = mapped_column(Numeric(7, 6), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    client: Mapped["Client"] = relationship(back_populates="rebalance_events")
    ips_version: Mapped["IPSVersion"] = relationship(back_populates="rebalance_events")
    snapshot: Mapped["PortfolioSnapshot"] = relationship(back_populates="rebalance_events")


class DecisionRecord(Base):
    """Immutable point-in-time investment decision journal entry with override governance."""

    __tablename__ = "decision_records"
    __table_args__ = (
        CheckConstraint("override_l1_delta >= 0 AND override_l1_delta <= 1", name="ck_decision_override_delta"),
        CheckConstraint("est_friction_bps >= 0", name="ck_decision_friction_nonneg"),
        CheckConstraint("portfolio_value_usd > 0", name="ck_decision_port_val_pos"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    client_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("clients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    ips_version_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("ips_versions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    decision_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    solver_method: Mapped[str] = mapped_column(String(32), nullable=False)
    signal_as_of_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    signal_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False, default=dict)
    policy_saa_weights_json: Mapped[dict[str, float]] = mapped_column(JSONBType, nullable=False)
    system_optimal_weights_json: Mapped[dict[str, float]] = mapped_column(JSONBType, nullable=False)
    approved_weights_json: Mapped[dict[str, float]] = mapped_column(JSONBType, nullable=False)
    override_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    override_l1_delta: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    override_thesis: Mapped[str] = mapped_column(Text, nullable=False, default="")
    est_friction_bps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    portfolio_value_usd: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    client: Mapped["Client"] = relationship(back_populates="decision_records")
    ips_version: Mapped["IPSVersion"] = relationship()
    paper_trades: Mapped[list["PaperTrade"]] = relationship(
        back_populates="decision",
        cascade="all, delete-orphan",
        order_by="PaperTrade.notional_usd.desc()",
    )


class PaperTrade(Base):
    """Auditable simulated execution fill generated by a committed DecisionRecord."""

    __tablename__ = "paper_trades"
    __table_args__ = (
        CheckConstraint("action IN ('BUY', 'SELL', 'HOLD')", name="ck_paper_trade_action"),
        CheckConstraint("notional_usd >= 0", name="ck_paper_trade_notional_nonneg"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    decision_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("decision_records.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    client_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("clients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    trade_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False)
    action: Mapped[str] = mapped_column(String(8), nullable=False)
    prior_weight: Mapped[float] = mapped_column(Float, nullable=False)
    target_weight: Mapped[float] = mapped_column(Float, nullable=False)
    delta_weight: Mapped[float] = mapped_column(Float, nullable=False)
    notional_usd: Mapped[float] = mapped_column(Float, nullable=False)
    exec_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    est_slippage_bps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    decision: Mapped["DecisionRecord"] = relationship(back_populates="paper_trades")


class ShadowNavPoint(Base):
    """Daily mark-to-market 3-curve Shadow NAV + SPY benchmark tracking point."""

    __tablename__ = "shadow_nav_history"
    __table_args__ = (
        UniqueConstraint("client_id", "nav_date", name="uq_shadow_nav_client_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("clients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    nav_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    policy_saa_nav: Mapped[float] = mapped_column(Float, nullable=False)
    pure_system_nav: Mapped[float] = mapped_column(Float, nullable=False)
    discretionary_nav: Mapped[float] = mapped_column(Float, nullable=False)
    benchmark_spy_nav: Mapped[float] = mapped_column(Float, nullable=False)
    active_decision_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("decision_records.id", ondelete="SET NULL"),
        nullable=True,
    )
    cum_system_friction_bps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cum_discretionary_friction_bps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    client: Mapped["Client"] = relationship(back_populates="shadow_nav_points")
