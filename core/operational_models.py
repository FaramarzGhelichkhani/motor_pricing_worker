"""Operational tables only. Importing this module never creates schema."""
from sqlalchemy import (
    MetaData, Table, Column, String, DateTime, Date,
    Uuid, JSON, ForeignKey, UniqueConstraint, CheckConstraint, Index,
    func, text,
)
from sqlalchemy.dialects.postgresql import JSONB

operational_metadata = MetaData(schema="public")
json_type = JSON().with_variant(JSONB(), "postgresql")

cycle_runs = Table(
    "worker_cycle_runs", operational_metadata,
    Column("run_id", Uuid(), primary_key=True),
    Column("job_name", String, nullable=False),
    Column("scheduled_slot", DateTime(timezone=True)),
    Column("trigger_type", String, nullable=False),
    Column("schedule_version", String, nullable=False),
    Column("operational_day", Date, nullable=False),
    Column("attempt_id", Uuid(), nullable=False),
    Column("tracking_integrity", String, nullable=False),
    Column("run_status", String, nullable=False),
    Column("crawl_status", String, nullable=False),
    Column("processing_status", String, nullable=False),
    Column("evaluation_status", String, nullable=False),
    Column("started_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("crawl_finished_at", DateTime(timezone=True)),
    Column("finished_at", DateTime(timezone=True)),
    Column("completion_reason", String),
    Column("failure_stage", String),
    Column("error_code", String),
    Column("metrics", json_type, nullable=False, server_default=text("'{}'")),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint("job_name", "scheduled_slot", name="uq_worker_cycle_slot"),
    CheckConstraint(
        "(trigger_type = 'SCHEDULED' AND scheduled_slot IS NOT NULL) OR "
        "(trigger_type = 'MANUAL' AND scheduled_slot IS NULL)",
        name="ck_worker_cycle_trigger",
    ),
    CheckConstraint("tracking_integrity IN ('VALID', 'INVALID')", name="ck_worker_cycle_integrity"),
    CheckConstraint(
        "run_status IN ('RUNNING', 'PARTIAL', 'FAILED') OR "
        "(run_status = 'SUCCESS' AND crawl_status = 'COMPLETE' "
        "AND tracking_integrity = 'VALID' AND processing_status = 'COMPLETE' "
        "AND crawl_finished_at IS NOT NULL AND finished_at IS NOT NULL)",
        name="ck_worker_cycle_run_status",
    ),
    CheckConstraint(
        "crawl_status IN ('NOT_STARTED', 'RUNNING', 'COMPLETE', 'PARTIAL', 'FAILED')",
        name="ck_worker_cycle_crawl_status",
    ),
    CheckConstraint("finished_at IS NULL OR finished_at >= started_at", name="ck_worker_cycle_times"),
)
Index("idx_worker_cycle_day_job", cycle_runs.c.operational_day, cycle_runs.c.job_name)

cycle_members = Table(
    "worker_cycle_members", operational_metadata,
    Column("run_id", Uuid(), ForeignKey("public.worker_cycle_runs.run_id"), primary_key=True),
    Column("token", String, primary_key=True),
    Column("first_seen_at", DateTime(timezone=True), nullable=False),
    Column("registered_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("processing_status", String, nullable=False, server_default="NOT_VERIFIED"),
    UniqueConstraint("token", name="uq_worker_cycle_member_token"),
)
