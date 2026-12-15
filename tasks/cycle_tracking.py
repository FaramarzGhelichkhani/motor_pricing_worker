"""Phase 1A: durable crawl identity, ownership and atomic membership.

No processor verification or opportunity eligibility is implemented here.
Only caller-approved migration creates the operational tables.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import select, update, insert, func, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from core.operational_models import cycle_runs as runs, cycle_members as members

from core.crawl_schedule import JOB_NAME, SCHEDULE_VERSION, SLOTS, TEHRAN, operational_day, validate_slot, active_version, SCHEDULES


class TrackingAbort(RuntimeError):
    """Stop tracked crawl without entering the page/network retry handler."""


class RollbackUnconfirmed(TrackingAbort):
    """Rollback failed; the session has already been invalidated or discarded."""


class DuplicateSlot(TrackingAbort):
    pass


class TrackingUnavailable(TrackingAbort):
    """Registration failed. Never authorizes an untracked crawl."""


class OwnershipLost(TrackingAbort):
    pass


class RegistrationUnconfirmed(TrackingAbort):
    pass


class CompletionUnconfirmed(TrackingAbort):
    pass


class RawStorageFailed(TrackingAbort):
    pass


@dataclass
class RunContext:
    run_id: UUID
    attempt_id: UUID
    scheduled_slot: datetime | None
    trigger_type: str
    valid: bool = True
    schedule_version: str = SCHEDULE_VERSION
    # Explicit child-local mode after preflight; direct callers keep ENV default.
    continuation_enabled: bool | None = None


def _sqlstate(exc):
    original = getattr(exc, "orig", exc)
    return getattr(original, "pgcode", None) or getattr(original, "sqlstate", None)


def _registration_code(exc):
    code = _sqlstate(exc)
    if code in ("55P03", "57014", "40001", "40P01"):
        return {"55P03": "REGISTRATION_LOCK_CONTENTION", "57014": "REGISTRATION_TIMEOUT",
                "40001": "REGISTRATION_SERIALIZATION", "40P01": "REGISTRATION_DEADLOCK"}[code]
    if code == "42P01":
        return "REGISTRATION_TABLE_UNAVAILABLE"
    if code and code.startswith("08"):
        return "REGISTRATION_CONNECTION_FAILED"
    return "RUN_REGISTRATION_FAILED"


def _rollback_or_abort(db, code):
    try:
        db.rollback()
    except Exception:
        try:
            db.invalidate()
        except Exception:
            pass
        raise RollbackUnconfirmed(code) from None


def _stored_slot(db, slot):
    # SQLite drops offsets. Only synthetic SQLite timestamps are interpreted
    # as UTC, because create_run stores UTC. PostgreSQL must return aware values.
    if slot is not None and (slot.tzinfo is None or slot.utcoffset() is None):
        if db.get_bind().dialect.name != "sqlite":
            raise ValueError("Stored scheduled slot is naive")
        slot = slot.replace(tzinfo=timezone.utc)
    return slot


def _validate_run_row(db, row):
    slot = _stored_slot(db, row["scheduled_slot"])
    if row["job_name"] != JOB_NAME or row["schedule_version"] not in SCHEDULES:
        raise OwnershipLost("RUN_SCHEDULE_CONTRACT_MISMATCH")
    if row["trigger_type"] == "SCHEDULED":
        if slot is None:
            raise OwnershipLost("RUN_SLOT_MISSING")
        validate_slot(slot, row['schedule_version'])
        if operational_day(slot) != row["operational_day"]:
            raise OwnershipLost("RUN_OPERATIONAL_DAY_MISMATCH")
    elif row["trigger_type"] != "MANUAL" or slot is not None:
        raise OwnershipLost("RUN_TRIGGER_MISMATCH")
    return slot

def _dialect_insert(db, table):
    return {"postgresql": pg_insert, "sqlite": sqlite_insert}[db.get_bind().dialect.name](table)


def _bounded(db):
    if db.get_bind().dialect.name == "postgresql":
        db.execute(text("SET LOCAL lock_timeout = '2s'"))
        db.execute(text("SET LOCAL statement_timeout = '10s'"))


def _owner(context):
    return (runs.c.run_id == context.run_id, runs.c.attempt_id == context.attempt_id,
            runs.c.run_status == "RUNNING")


def _cas(db, context, expected_crawl, *, extra=(), **values):
    result = db.execute(update(runs).where(*_owner(context),
        runs.c.crawl_status == expected_crawl, *extra).values(updated_at=func.now(), **values))
    if result.rowcount != 1:
        raise OwnershipLost("RUN_OWNERSHIP_LOST")


def _locked_owner(db, context, *, require_valid=True):
    row = db.execute(select(runs.c.tracking_integrity).where(
        *_owner(context), runs.c.crawl_status == "RUNNING").with_for_update()).first()
    if row is None:
        raise OwnershipLost("RUN_OWNERSHIP_LOST")
    if require_valid and row[0] != "VALID":
        raise OwnershipLost("RUN_INTEGRITY_LOST")
    return row[0]


def _resolve_registration(db, context, expected_day):
    """Only positive evidence for our exact, unstarted attempt permits spawn.

    An absent row may still be an in-flight COMMIT. Never insert again here.
    """
    try:
        db.invalidate()
        _bounded(db)
        row = db.execute(select(runs).where(runs.c.run_id == context.run_id)
                         .with_for_update()).mappings().one_or_none()
        if (row is None or row["attempt_id"] != context.attempt_id
                or row["run_status"] != "RUNNING" or row["crawl_status"] != "NOT_STARTED"
                or row["tracking_integrity"] != "VALID"
                or row["processing_status"] != "NOT_VERIFIED" or row["evaluation_status"] != "BLOCKED"
                or row["trigger_type"] != context.trigger_type
                or row["operational_day"] != expected_day
                or _validate_run_row(db, row) != context.scheduled_slot):
            raise RegistrationUnconfirmed("RUN_REGISTRATION_COMMIT_UNKNOWN")
        db.rollback()
        return context
    except Exception:
        _rollback_or_abort(db, "REGISTRATION_RESOLUTION_ROLLBACK_UNKNOWN")
        # Identifiers are intentionally included, never DSNs or exception payloads.
        raise RegistrationUnconfirmed(
            f"RUN_REGISTRATION_COMMIT_UNKNOWN run={context.run_id} attempt={context.attempt_id}"
        ) from None


def create_run(db, scheduled_slot=None):
    """Register before spawn; no fallback, takeover or second insert on uncertainty."""
    version = active_version()
    trigger = "MANUAL" if scheduled_slot is None else "SCHEDULED"
    if scheduled_slot is not None:
        validate_slot(scheduled_slot, version)
        day = operational_day(scheduled_slot)
        scheduled_slot = scheduled_slot.astimezone(timezone.utc)
    else:
        day = datetime.now(ZoneInfo(TEHRAN)).date()
    context = RunContext(uuid4(), uuid4(), scheduled_slot, trigger, schedule_version=version)
    try:
        _bounded(db)
        stmt = _dialect_insert(db, runs).values(
            run_id=context.run_id, attempt_id=context.attempt_id,
            job_name=JOB_NAME, trigger_type=trigger,
            scheduled_slot=scheduled_slot, operational_day=day,
            schedule_version=version, tracking_integrity="VALID",
            run_status="RUNNING", crawl_status="NOT_STARTED",
            processing_status="NOT_VERIFIED", evaluation_status="BLOCKED",
        ).on_conflict_do_nothing(index_elements=["job_name", "scheduled_slot"]).returning(runs.c.run_id)
        if db.execute(stmt).scalar_one_or_none() is None:
            db.rollback()
            raise DuplicateSlot("SCHEDULED_SLOT_ALREADY_REGISTERED")
    except DuplicateSlot:
        raise
    except Exception as exc:
        # Even a definitely rolled-back INSERT does not prove a competing
        # transaction does not own this slot. Fail closed, no legacy spawn.
        code = _registration_code(exc)
        _rollback_or_abort(db, "REGISTRATION_ROLLBACK_UNKNOWN")
        raise TrackingUnavailable(code) from None
    try:
        db.commit()
    except Exception:
        return _resolve_registration(db, context, day)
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
            raise OwnershipLost("RUN_NOT_OWNED")
        slot = _validate_run_row(db, row)
        context = RunContext(run_id, attempt_id, slot, row["trigger_type"],
                             schedule_version=row["schedule_version"])
        _cas(db, context, "NOT_STARTED", extra=(
            runs.c.tracking_integrity == "VALID",
            runs.c.job_name == JOB_NAME,
            runs.c.schedule_version == context.schedule_version,
            runs.c.trigger_type == context.trigger_type,
            runs.c.scheduled_slot == slot,
            runs.c.operational_day == row["operational_day"],
            runs.c.processing_status == "NOT_VERIFIED", runs.c.evaluation_status == "BLOCKED",
        ), crawl_status="RUNNING")
        db.commit()
        return context
    except OwnershipLost:
        _rollback_or_abort(db, "CRAWL_START_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "CRAWL_START_ROLLBACK_UNKNOWN")
        raise TrackingAbort("CRAWL_START_NOT_CONFIRMED") from None


def verify_processing_owner(db, context):
    """Short read before processing, not a distributed processor lock.

    A completed PARTIAL crawl may process its existing general queue, but
    only the same attempt may do so. Recovery still requires old child stopped.
    """
    try:
        _bounded(db)
        row = db.execute(select(runs).where(
            runs.c.run_id == context.run_id, runs.c.attempt_id == context.attempt_id
        )).mappings().one_or_none()
        if row is None:
            raise OwnershipLost("PROCESSOR_OWNERSHIP_LOST")
        if (_validate_run_row(db, row) != context.scheduled_slot
                or row["trigger_type"] != context.trigger_type
                or row["schedule_version"] != context.schedule_version
                or row["crawl_finished_at"] is None
                or row["evaluation_status"] != "BLOCKED" or row["processing_status"] != "NOT_VERIFIED"
                or (row["run_status"], row["crawl_status"]) not in
                    (("RUNNING", "COMPLETE"), ("PARTIAL", "PARTIAL"))
                or row["tracking_integrity"] != ("VALID" if context.valid else "INVALID")):
            raise OwnershipLost("PROCESSOR_OWNERSHIP_OR_COMPLETION_LOST")
        db.rollback()
    except OwnershipLost:
        _rollback_or_abort(db, "PROCESSOR_OWNER_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "PROCESSOR_OWNER_ROLLBACK_UNKNOWN")
        raise CompletionUnconfirmed("PROCESSOR_OWNERSHIP_UNCONFIRMED") from None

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


def _store_invalid_batch(db, context, stmt):
    try:
        _bounded(db)
        if _locked_owner(db, context, require_valid=False) != "INVALID":
            raise OwnershipLost("INVALIDATION_NOT_CONFIRMED")
        count = db.execute(stmt).rowcount
        db.commit()
        return count
    except OwnershipLost:
        _rollback_or_abort(db, "FALLBACK_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "FALLBACK_ROLLBACK_UNKNOWN")
        raise RawStorageFailed("LEGACY_FALLBACK_STORAGE_UNCONFIRMED") from None


def _fallback(db, context, stmt):
    try:
        _invalidate_run(db, context)
    except OwnershipLost:
        _rollback_or_abort(db, "INVALIDATION_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        # No fallback on ambiguous invalidation, even if it might have committed.
        _rollback_or_abort(db, "INVALIDATION_ROLLBACK_UNKNOWN")
        raise TrackingAbort("TRACKING_INVALIDATION_UNCONFIRMED") from None
    return _store_invalid_batch(db, context, stmt)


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
            # Release the observation lock; _fallback reacquires and rechecks ownership.
            db.rollback()
            return _fallback(db, context, stmt)
        raise TrackingAbort("RAW_MEMBERSHIP_COMMIT_UNKNOWN")
    except TrackingAbort:
        _rollback_or_abort(db, "COMMIT_RESOLUTION_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "COMMIT_RESOLUTION_ROLLBACK_UNKNOWN")
        raise TrackingAbort("RAW_MEMBERSHIP_COMMIT_UNKNOWN") from None


def save_tracked_batch(db, context, raw_table, stmt):
    """One transaction: lock owner, INSERT Raw RETURNING, insert Membership."""
    opportunity_enabled = getattr(context, "continuation_enabled", None)
    if opportunity_enabled is None:
        opportunity_enabled = os.getenv("OPPORTUNITY_ENABLED", "false").strip().lower() in ("1", "true", "yes")
    if not context.valid:
        if opportunity_enabled:
            raise TrackingAbort("CONTINUATION_REQUIRES_VALID_MEMBERSHIP")
        return _store_invalid_batch(db, context, stmt)
    try:
        _bounded(db)
        _locked_owner(db, context)
    except OwnershipLost:
        _rollback_or_abort(db, "TRACKING_LOCK_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "TRACKING_LOCK_ROLLBACK_UNKNOWN")
        raise TrackingAbort("TRACKING_LOCK_UNCONFIRMED") from None
    try:
        returned = db.execute(stmt.returning(raw_table.c.token, raw_table.c.crawled_at)).mappings().all()
    except Exception:
        _rollback_or_abort(db, "RAW_STORAGE_ROLLBACK_UNKNOWN")
        # Canonical storage failure: do not refetch the already received page.
        raise RawStorageFailed("TRACKED_RAW_INSERT_FAILED") from None
    if not returned:
        db.rollback()
        return 0
    try:
        if any(row["crawled_at"] is None for row in returned):
            raise ValueError("Raw observation timestamp missing")
        if opportunity_enabled:
            from opportunities.continuation_recovery import insert_members
            insert_members(db, context, returned)
        else:
            db.execute(insert(members), [
                {"run_id": context.run_id, "token": row["token"],
                 "first_seen_at": row["crawled_at"], "processing_status": "NOT_VERIFIED"}
                for row in returned
            ])
    except Exception:
        _rollback_or_abort(db, "MEMBERSHIP_ROLLBACK_UNKNOWN")
        if opportunity_enabled:
            raise TrackingAbort("CONTINUATION_MEMBERSHIP_UNCONFIRMED") from None
        return _fallback(db, context, stmt)
    try:
        db.commit()
    except Exception:
        if opportunity_enabled:
            # Do not use the legacy fallback: it cannot prove the new state.
            _rollback_or_abort(db, "CONTINUATION_MEMBERSHIP_ROLLBACK_UNKNOWN")
            raise TrackingAbort("CONTINUATION_MEMBERSHIP_COMMIT_UNKNOWN") from None
        return _resolve_commit(db, context, raw_table, returned, stmt)
    return len(returned)


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _has_value(value):
    return ((isinstance(value, str) and bool(value.strip()))
            or (isinstance(value, (int, float)) and not isinstance(value, bool)))


def _optional_object(parent, key, *, nullable=False):
    """Missing keys are allowed; explicit null only where supported."""
    return (key not in parent or isinstance(parent[key], dict)
            or (nullable and parent[key] is None))


def _optional_objects(parent, key):
    """An existing collection must be a list of objects, not null/scalars."""
    return key not in parent or (
        isinstance(parent[key], list) and all(isinstance(item, dict) for item in parent[key])
    )


def _detail_structure_valid(raw):
    """Validate known consumed container shapes before considering evidence.

    No feature extraction, business validation, or required optional fields.
    Ignore unknown fields and widget types. Nullable mappings match the
    existing extractor's null-tolerant paths; direct .get/iteration paths
    require their expected container when present.
    """
    if not isinstance(raw, dict):
        return False
    if not all(_optional_object(raw, key, nullable=True)
               for key in ("seo", "webengage", "city")):
        return False
    if not _optional_object(raw, "share") or not _optional_objects(raw, "sections"):
        return False
    seo = _mapping(raw.get("seo"))
    if not all(_optional_object(seo, key, nullable=True)
               for key in ("post_seo_schema", "web_info")):
        return False
    schema = _mapping(seo.get("post_seo_schema"))
    if not all(_optional_object(schema, key, nullable=True)
               for key in ("web_info", "offers", "mileageFromOdometer")):
        return False

    # Inspect the known widget containers, including nested selector modals.
    # An explicit stack avoids recursion in this diagnostic.
    stack = []
    for section in raw.get("sections", []):
        if not _optional_objects(section, "widgets"):
            return False
        stack.extend((section.get("section_name"), w) for w in section.get("widgets", []))
    while stack:
        section_name, widget = stack.pop()
        kind = widget.get("widget_type")
        if section_name == "TITLE" and kind == "EXPANDABLE_SECTION":
            if not _optional_object(widget, "data"):
                return False
            data = widget.get("data", {})
            if not _optional_objects(data, "widget_list"):
                return False
            for inner in data.get("widget_list", []):
                if inner.get("widget_type") == "DESCRIPTION_ROW":
                    if not _optional_object(inner, "data"):
                        return False
                    value = inner.get("data", {}).get("text")
                    if value is not None and not isinstance(value, str):
                        return False
        elif section_name == "DESCRIPTION" and kind == "DESCRIPTION_ROW":
            if not _optional_object(widget, "data"):
                return False
        elif section_name == "LIST_DATA" and kind in (
                "GROUP_INFO_ROW", "UNEXPANDABLE_ROW", "DESCRIPTION_ROW",
                "WRAPPER_ROW", "SELECTOR_ROW"):
            if not _optional_object(widget, "data"):
                return False
            data = widget.get("data", {})
            if kind == "GROUP_INFO_ROW":
                if not _optional_objects(data, "items"):
                    return False
                if any(isinstance(item.get("title"), (dict, list))
                       for item in data.get("items", [])):
                    return False
            elif kind == "UNEXPANDABLE_ROW":
                if isinstance(data.get("title"), (dict, list)):
                    return False
                # Known optional action-log identity path.
                node = widget
                for key in ("action_log", "server_side_info", "info", "jli", "brand_model"):
                    if not _optional_object(node, key, nullable=True):
                        return False
                    node = _mapping(node.get(key))
            elif kind == "DESCRIPTION_ROW":
                if isinstance(data.get("text"), (dict, list)):
                    return False
            elif kind == "WRAPPER_ROW":
                if not _optional_object(data, "chip_list"):
                    return False
                chip_list = data.get("chip_list", {})
                if not _optional_objects(chip_list, "chips"):
                    return False
                if any(not isinstance(chip.get("text", ""), str)
                       for chip in chip_list.get("chips", [])):
                    return False
            elif kind == "SELECTOR_ROW":
                node = data
                for key in ("action", "payload", "modal_page"):
                    if not _optional_object(node, key, nullable=(key == "modal_page")):
                        return False
                    node = _mapping(node.get(key))
                if not _optional_objects(node, "widget_list"):
                    return False
                stack.extend(("LIST_DATA", w) for w in node.get("widget_list", []))
    return True


def _detail_has_evidence(raw):
    """Diagnostic only; validate all known shapes before accepting evidence."""
    if not _detail_structure_valid(raw):
        return False
    schema = _mapping(_mapping(raw.get("seo")).get("post_seo_schema"))
    if any(_has_value(schema.get(key)) for key in ("model", "description")):
        return True
    if _has_value(_mapping(schema.get("offers")).get("price")):
        return True
    we = _mapping(raw.get("webengage"))
    if any(_has_value(we.get(key)) for key in ("price", "brand_model")):
        return True
    sections = raw.get("sections")
    for section in sections if isinstance(sections, list) else ():
        section = _mapping(section)
        widgets = section.get("widgets")
        for widget in widgets if isinstance(widgets, list) else ():
            widget = _mapping(widget)
            data = _mapping(widget.get("data"))
            kind = widget.get("widget_type")
            if section.get("section_name") == "LIST_DATA":
                if kind == "UNEXPANDABLE_ROW" and _has_value(data.get("title")) and _has_value(data.get("value")):
                    return True
                items = data.get("items")
                if kind == "GROUP_INFO_ROW" and isinstance(items, list) and any(
                    _has_value(_mapping(item).get("title")) and _has_value(_mapping(item).get("value"))
                    for item in items
                ):
                    return True
            if (section.get("section_name") == "DESCRIPTION" and kind == "DESCRIPTION_ROW"
                    and data.get("is_primary") and _has_value(data.get("text"))):
                return True
    return False


@dataclass
class CrawlObservation:
    requested_pages: set = field(default_factory=set)
    completed_pages: set = field(default_factory=set)
    discovered: set = field(default_factory=set)
    existing: set = field(default_factory=set)
    accounted: set = field(default_factory=set)
    unresolved_details: set = field(default_factory=set)
    schema_details: set = field(default_factory=set)
    pagination_seen: set = field(default_factory=set)
    insert_conflicts: int = 0
    page_failures: int = 0
    retries_scheduled: int = 0
    retry_attempts: int = 0
    schema_failures: int = 0
    completion_reason: str = "NOT_COMPLETED"
    pagination_unverified: bool = False

    def record_detail(self, token, raw):
        if raw is None:
            self.unresolved_details.add(token)
        elif not _detail_has_evidence(raw):
            self.schema_details.add(token)
            self.unresolved_details.add(token)
        else:
            self.unresolved_details.discard(token)
            self.schema_details.discard(token)

    def record_pagination(self, pagination, saved_payload):
        cursor = _mapping(pagination).get("data")
        # No captured terminal-page contract is currently verified. Empty or
        # malformed cursors remain unverified; never generate extra HTTP calls.
        if not isinstance(cursor, dict) or not cursor:
            self.pagination_unverified = True
            return
        fingerprint = json.dumps(cursor, sort_keys=True, separators=(",", ":"))
        if cursor == saved_payload or fingerprint in self.pagination_seen:
            self.pagination_unverified = True
        self.pagination_seen.add(fingerprint)

    def result(self):
        return {
            "pages_requested": len(self.requested_pages),
            "pages_completed": len(self.completed_pages),
            "http_attempts": None,
            "unique_discovered": len(self.discovered),
            "existing_tokens": len(self.existing),
            "insert_conflicts": self.insert_conflicts,
            "detail_unavailable": None,
            "detail_transient_unresolved": len(self.unresolved_details),
            "unaccounted_tokens": len(self.discovered - self.existing - self.accounted),
            "pagination_unverified": self.pagination_unverified,
            "schema_failures": self.schema_failures + len(self.schema_details),
            "page_failures": self.page_failures,
            "retries_scheduled": self.retries_scheduled,
            "retry_attempts": self.retry_attempts,
            "retries": self.retry_attempts,
            "completion_reason": self.completion_reason,
            "complete": (self.completion_reason == "PAGE_LIMIT"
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
    except OwnershipLost:
        _rollback_or_abort(db, "COMPLETION_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "COMPLETION_ROLLBACK_UNKNOWN")
        raise CompletionUnconfirmed("CRAWL_COMPLETION_NOT_CONFIRMED") from None


def mark_crawl_failed(db, context, result=None, *, error_code="CRAWL_NOT_COMPLETED"):
    try:
        db.rollback()
        _bounded(db)
        _locked_owner(db, context, require_valid=False)
        prior = db.execute(select(runs.c.failure_stage, runs.c.error_code).where(*_owner(context))).one()
        count = db.execute(select(func.count()).select_from(members).where(
            members.c.run_id == context.run_id)).scalar_one()
        metrics = dict(result or {}, inserted_tokens=count, complete=False,
                       final_error_code=error_code,
                       completion_reason="CRAWL_NOT_COMPLETED")
        status = "PARTIAL" if count or (result and result.get("pages_completed")) else "FAILED"
        _cas(db, context, "RUNNING", run_status=status, crawl_status=status,
             finished_at=func.now(), crawl_finished_at=func.now(),
             failure_stage=prior.failure_stage or "CRAWL", error_code=prior.error_code or error_code, metrics=metrics,
             completion_reason="CRAWL_NOT_COMPLETED")
        db.commit()
    except OwnershipLost:
        _rollback_or_abort(db, "FAILURE_MARKER_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "FAILURE_MARKER_ROLLBACK_UNKNOWN")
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
