"""Phase 1A: durable crawl identity, ownership and atomic membership.

No processor verification or opportunity eligibility is implemented here.
Only caller-approved migration creates the operational tables.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import select, update, insert, func, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from core.operational_models import cycle_runs as runs, cycle_members as members

SCHEDULE_VERSION = "tehran-crawl-v1:09:00,15:00,20:30,00:00"
SLOTS = ("09:00", "15:00", "20:30", "00:00")


class TrackingAbort(RuntimeError):
    """Stop tracked crawl without entering the page/network retry handler."""


class DuplicateSlot(TrackingAbort):
    pass


class TrackingUnavailable(RuntimeError):
    """Registration definitely did not commit; caller may run legacy path."""


@dataclass
class RunContext:
    run_id: UUID
    attempt_id: UUID
    scheduled_slot: datetime | None
    trigger_type: str
    valid: bool = True


def operational_day(slot):
    if slot.tzinfo is None or slot.utcoffset() is None:
        raise ValueError("Scheduled slot must be timezone aware")
    local = slot.astimezone(ZoneInfo("Asia/Tehran"))
    if local.strftime("%H:%M") == "00:00":
        return local.date() - timedelta(days=1)
    return local.date()


def _dialect_insert(db, table):
    return {"postgresql": pg_insert, "sqlite": sqlite_insert}[db.get_bind().dialect.name](table)


def _bounded(db):
    if db.get_bind().dialect.name == "postgresql":
        db.execute(text("SET LOCAL lock_timeout = '2s'"))
        db.execute(text("SET LOCAL statement_timeout = '10s'"))


def _owner(context):
    return (runs.c.run_id == context.run_id, runs.c.attempt_id == context.attempt_id,
            runs.c.run_status == "RUNNING")


def _cas(db, context, expected_crawl, **values):
    result = db.execute(update(runs).where(*_owner(context),
        runs.c.crawl_status == expected_crawl).values(updated_at=func.now(), **values))
    if result.rowcount != 1:
        raise TrackingAbort("RUN_OWNERSHIP_LOST")


def _locked_owner(db, context, *, require_valid=True):
    row = db.execute(select(runs.c.tracking_integrity).where(
        *_owner(context), runs.c.crawl_status == "RUNNING").with_for_update()).first()
    if row is None or (require_valid and row[0] != "VALID"):
        raise TrackingAbort("RUN_OWNERSHIP_OR_INTEGRITY_LOST")
    return row[0]


def create_run(db, scheduled_slot=None):
    """Register before spawn; no takeover, no timestamp-based membership."""
    trigger = "MANUAL" if scheduled_slot is None else "SCHEDULED"
    if scheduled_slot is not None:
        if scheduled_slot.tzinfo is None or scheduled_slot.utcoffset() is None:
            raise ValueError("Naive scheduled slot")
        local = scheduled_slot.astimezone(ZoneInfo("Asia/Tehran"))
        if local.strftime("%H:%M") not in SLOTS or local.second or local.microsecond:
            raise ValueError("Unexpected scheduled slot")
        day = operational_day(scheduled_slot)
        scheduled_slot = scheduled_slot.astimezone(timezone.utc)
    else:
        day = datetime.now(ZoneInfo("Asia/Tehran")).date()
    context = RunContext(uuid4(), uuid4(), scheduled_slot, trigger)
    try:
        _bounded(db)
        stmt = _dialect_insert(db, runs).values(
            run_id=context.run_id, attempt_id=context.attempt_id,
            job_name="crawl_and_process", trigger_type=trigger,
            scheduled_slot=scheduled_slot, operational_day=day,
            schedule_version=SCHEDULE_VERSION, tracking_integrity="VALID",
            run_status="RUNNING", crawl_status="NOT_STARTED",
            processing_status="NOT_VERIFIED", evaluation_status="BLOCKED",
        ).on_conflict_do_nothing(index_elements=["job_name", "scheduled_slot"]).returning(runs.c.run_id)
        if db.execute(stmt).scalar_one_or_none() is None:
            db.rollback()
            raise DuplicateSlot("SCHEDULED_SLOT_ALREADY_REGISTERED")
    except DuplicateSlot:
        raise
    except Exception as exc:
        # No COMMIT was issued.
        try:
            db.rollback()
        except Exception:
            db.invalidate()
        raise TrackingUnavailable("RUN_REGISTRATION_FAILED") from None
    try:
        db.commit()
    except Exception as exc:
        # Do not spawn a second/untracked child on ambiguous registration.
        db.invalidate()
        raise TrackingAbort("RUN_REGISTRATION_COMMIT_UNKNOWN") from None
    return context


def prepare_run(scheduled_slot=None):
    """Short-lived parent registration; no scientific imports/connections."""
    from core.database import SessionLocal, engine
    try:
        with SessionLocal() as db:
            return create_run(db, scheduled_slot)
    finally:
        engine.dispose()


def start_crawl(db, run_id, attempt_id):
    run_id, attempt_id = UUID(str(run_id)), UUID(str(attempt_id))
    try:
        _bounded(db)
        row = db.execute(select(runs).where(runs.c.run_id == run_id,
            runs.c.attempt_id == attempt_id,
            runs.c.tracking_integrity == "VALID")).mappings().one_or_none()
        if row is None:
            raise TrackingAbort("RUN_NOT_OWNED")
        context = RunContext(run_id, attempt_id, row["scheduled_slot"], row["trigger_type"])
        _cas(db, context, "NOT_STARTED", crawl_status="RUNNING")
        db.commit()
        return context
    except Exception:
        db.rollback()
        raise TrackingAbort("CRAWL_START_NOT_CONFIRMED") from None


def mark_spawn_failed(context, code="SPAWN_FAILED"):
    from core.database import SessionLocal, engine
    try:
        with SessionLocal() as db:
            _bounded(db)
            _cas(db, context, "NOT_STARTED", run_status="FAILED", crawl_status="FAILED",
                 failure_stage="SPAWN", error_code=code, finished_at=func.now())
            db.commit()
    finally:
        engine.dispose()


def _invalidate_run(db, context):
    """Permanent invalidation must commit BEFORE any legacy raw fallback."""
    _bounded(db)
    _locked_owner(db, context)
    _cas(db, context, "RUNNING", tracking_integrity="INVALID",
         error_code="MEMBERSHIP_FAILED", failure_stage="TRACKING")
    db.commit()
    context.valid = False


def _fallback(db, context, stmt):
    try:
        _invalidate_run(db, context)
        _bounded(db)
        if _locked_owner(db, context, require_valid=False) != "INVALID":
            raise TrackingAbort("INVALIDATION_NOT_CONFIRMED")
        count = db.execute(stmt).rowcount
        db.commit()
        return count
    except Exception as exc:
        db.rollback()
        raise TrackingAbort("TRACKING_FALLBACK_UNSAFE") from None


def _resolve_commit(db, context, raw_table, returned, stmt):
    """Fresh connection + run row lock: wait for original transaction resolution.

    Only matching Raw and Member evidence permits continuation; mixed or
    unobservable outcomes stop without refetch or a blind replay.
    """
    try:
        db.invalidate()
        _bounded(db)
        _locked_owner(db, context)
        tokens = [r["token"] for r in returned]
        raw_rows = dict(db.execute(select(raw_table.c.token, raw_table.c.crawled_at)
                                   .where(raw_table.c.token.in_(tokens))).all())
        member_rows = {r.token: (r.run_id, r.first_seen_at) for r in db.execute(
            select(members.c.token, members.c.run_id, members.c.first_seen_at)
            .where(members.c.token.in_(tokens)))}
        committed = all(
            t in raw_rows and t in member_rows and
            member_rows[t] == (context.run_id, raw_rows[t]) and
            raw_rows[t] == r["crawled_at"]
            for r in returned for t in (r["token"],)
        )
        if committed:
            db.rollback()
            return len(returned)
        if not raw_rows and not member_rows:
            # Keep ownership lock through invalidation, no network retry.
            db.rollback()
            return _fallback(db, context, stmt)
        raise TrackingAbort("RAW_MEMBERSHIP_COMMIT_UNKNOWN")
    except Exception as exc:
        db.rollback()
        raise TrackingAbort("RAW_MEMBERSHIP_COMMIT_UNKNOWN") from None


def save_tracked_batch(db, context, raw_table, stmt):
    """One transaction: lock owner, INSERT Raw RETURNING, insert Membership."""
    if not context.valid:
        try:
            _bounded(db)
            if _locked_owner(db, context, require_valid=False) != "INVALID":
                raise TrackingAbort("INVALIDATION_NOT_CONFIRMED")
            count = db.execute(stmt).rowcount
            db.commit()
            return count
        except Exception as exc:
            db.rollback()
            raise TrackingAbort("LEGACY_FALLBACK_STORAGE_FAILED") from None
    try:
        _bounded(db)
        _locked_owner(db, context)
        returned = db.execute(stmt.returning(raw_table.c.token, raw_table.c.crawled_at)).mappings().all()
    except Exception as exc:
        db.rollback()
        raise TrackingAbort("TRACKED_RAW_INSERT_FAILED") from None
    if not returned:
        db.rollback()
        return 0
    try:
        if any(row["crawled_at"] is None for row in returned):
            raise ValueError("Raw observation timestamp missing")
        db.execute(insert(members), [
            {"run_id": context.run_id, "token": row["token"],
             "first_seen_at": row["crawled_at"], "processing_status": "NOT_VERIFIED"}
            for row in returned
        ])
    except Exception as exc:
        try:
            db.rollback()
        except Exception as rollback_exc:
            db.invalidate()
            raise TrackingAbort("MEMBERSHIP_ROLLBACK_UNKNOWN") from None
        return _fallback(db, context, stmt)
    try:
        db.commit()
    except Exception:
        return _resolve_commit(db, context, raw_table, returned, stmt)
    return len(returned)


@dataclass
class CrawlObservation:
    requested_pages: set = field(default_factory=set)
    completed_pages: set = field(default_factory=set)
    discovered: set = field(default_factory=set)
    existing: set = field(default_factory=set)
    accounted: set = field(default_factory=set)
    unresolved_details: set = field(default_factory=set)
    schema_details: set = field(default_factory=set)
    insert_conflicts: int = 0
    retries: int = 0
    schema_failures: int = 0
    completion_reason: str = "PAGE_LIMIT"
    pagination_unverified: bool = False

    def record_detail(self, token, raw):
        if not raw:
            self.unresolved_details.add(token)
        elif not isinstance(raw, dict) or not any(
            (key in raw and isinstance(raw[key], expected))
            for key, expected in (("seo", dict), ("webengage", dict), ("sections", list))
        ):
            self.schema_details.add(token)
            self.unresolved_details.add(token)
        else:
            self.unresolved_details.discard(token)
            self.schema_details.discard(token)

    def result(self):
        return {
            "pages_requested": len(self.requested_pages),
            "pages_completed": len(self.completed_pages),
            "http_attempts": None,
            "unique_discovered": len(self.discovered),
            "existing_tokens": len(self.existing),
            "insert_conflicts": self.insert_conflicts,
            # The current API has no verified permanent-unavailability contract.
            "detail_unavailable": None,
            "detail_transient_unresolved": len(self.unresolved_details),
            "unaccounted_tokens": len(self.discovered - self.existing - self.accounted),
            "pagination_unverified": self.pagination_unverified,
            "schema_failures": self.schema_failures + len(self.schema_details),
            "retries": self.retries,
            "completion_reason": self.completion_reason,
            "complete": (self.completion_reason in ("PAGE_LIMIT", "EXPLICIT_PAGINATION_END")
                         and not self.unresolved_details
                         and not self.pagination_unverified
                         and self.discovered <= (self.existing | self.accounted)),
        }


def mark_crawl_complete(db, context, result):
    """Durable marker BEFORE processing. Overall SUCCESS is reserved for 1B."""
    try:
        _bounded(db)
        integrity = _locked_owner(db, context, require_valid=False)
        count = db.execute(select(func.count()).select_from(members).where(
            members.c.run_id == context.run_id)).scalar_one()
        metrics = dict(result, inserted_tokens=count)
        complete = context.valid and integrity == "VALID" and result["complete"]
        metrics["complete"] = complete
        values = dict(crawl_status="COMPLETE" if complete else "PARTIAL",
                      crawl_finished_at=func.now(), completion_reason=result["completion_reason"],
                      metrics=metrics)
        if not complete:
            values.update(run_status="PARTIAL", finished_at=func.now())
        _cas(db, context, "RUNNING", **values)
        db.commit()
    except Exception:
        db.rollback()
        raise TrackingAbort("CRAWL_COMPLETION_NOT_CONFIRMED") from None


def mark_crawl_failed(db, context, result=None):
    try:
        db.rollback()
        _bounded(db)
        _locked_owner(db, context, require_valid=False)
        count = db.execute(select(func.count()).select_from(members).where(
            members.c.run_id == context.run_id)).scalar_one()
        metrics = dict(result or {}, inserted_tokens=count, complete=False,
                       completion_reason="CRAWL_NOT_COMPLETED")
        status = "PARTIAL" if count or (result and result.get("pages_completed")) else "FAILED"
        _cas(db, context, "RUNNING", run_status=status, crawl_status=status,
             finished_at=func.now(), crawl_finished_at=func.now(),
             failure_stage="CRAWL", error_code="CRAWL_NOT_COMPLETED", metrics=metrics,
             completion_reason="CRAWL_NOT_COMPLETED")
        db.commit()
    except Exception:
        db.rollback()
        # Never turn an unconfirmed state into success.
        raise TrackingAbort("CRAWL_FAILURE_MARKER_NOT_CONFIRMED") from None


def replace_stopped_attempt(db, context, *, stopped_owner_confirmed=False):
    """No automatic recovery or time-based takeover in 1A.

    Caller must independently establish that the old child has stopped.
    This only fences stale updates; it does not restart crawling.
    """
    if not stopped_owner_confirmed:
        raise TrackingAbort("OLD_OWNER_STOP_NOT_CONFIRMED")
    new_attempt = uuid4()
    try:
        _bounded(db)
        _cas(db, context, "RUNNING", attempt_id=new_attempt,
             tracking_integrity="INVALID", run_status="PARTIAL",
             crawl_status="PARTIAL", finished_at=func.now(),
             failure_stage="CRAWL", error_code="INTERRUPTED_CRAWL")
        db.commit()
    except Exception:
        db.rollback()
        raise
    return new_attempt
