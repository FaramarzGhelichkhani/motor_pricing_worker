"""Phase 1B: reconcile committed cohort outcomes, never re-run the crawler.

Only operational tables are written here. Recovery reconciles committed
evidence after explicit stopped-owner attestation; it never consumes the queue.
"""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from threading import Lock
from uuid import UUID, uuid4

from sqlalchemy import select, update, func, text
from core.models import RawListing, ProcessedListing
from core.operational_models import cycle_runs as runs, cycle_members as members
from tasks.cycle_tracking import (
    TrackingAbort, OwnershipLost, CompletionUnconfirmed,
    _bounded, _rollback_or_abort, _validate_run_row, _stored_slot,
)

LOCAL_REJECTIONS = frozenset(("INVALID_TITLE_SPAM", "INVALID_PRICE_RANGE", "INVALID_OLD_YEAR"))
TERMINAL = LOCAL_REJECTIONS | {"INVALID_AD", "QUARANTINE", "PROCESSED_OK"}
_SQLITE_TEST_LOCK = Lock()
# Two-int namespace, distinct from cleanup's single bigint advisory lock.
_LOCK_ARGS = "192784102, 1"


def require_single_writer():
    # Operational attestation, NOT automatic discovery of other replicas.
    if os.getenv("WORKER_SINGLE_PROCESSOR_CONFIRMED", "").strip().lower() != "true":
        raise TrackingAbort("SINGLE_PROCESSOR_NOT_CONFIRMED")


def require_completion_schema(db):
    """Refuse tracked 1B before crawling if draft migration 002 is not applied."""
    if db.get_bind().dialect.name == "sqlite":
        return  # SQLite is synthetic; its metadata supplies the latest check.
    try:
        _bounded(db)
        schema = db.get_bind().get_execution_options().get("schema_translate_map", {}).get("public", "public")
        definition = db.execute(text("""
            SELECT pg_get_constraintdef(c.oid)
            FROM pg_constraint c
            JOIN pg_class t ON t.oid = c.conrelid
            JOIN pg_namespace n ON n.oid = t.relnamespace
            WHERE n.nspname = :schema AND t.relname = 'worker_cycle_runs'
            AND c.conname = 'ck_worker_cycle_run_status' AND c.contype = 'c'
            AND c.convalidated
        """), {"schema": schema}).scalar_one_or_none()
        db.rollback()
        if not definition or not all(word in definition for word in (
                "'SUCCESS'", "crawl_status", "tracking_integrity", "processing_status",
                "crawl_finished_at", "finished_at")):
            raise TrackingAbort("PHASE_1B_SCHEMA_NOT_CONFIRMED")
    except TrackingAbort:
        _rollback_or_abort(db, "SCHEMA_CHECK_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "SCHEMA_CHECK_ROLLBACK_UNKNOWN")
        raise TrackingAbort("PHASE_1B_SCHEMA_NOT_CONFIRMED") from None


class ProcessorGate:
    def __init__(self, connection=None, pid=None):
        self.connection = connection
        self.pid = pid

    def check(self):
        if self.connection is None:  # SQLite test-only cooperative lock
            return
        try:
            if self.connection.invalidated:
                raise RuntimeError("connection invalidated")
            actual, locked = self.connection.execute(text("""
                SELECT pg_backend_pid(), EXISTS (
                    SELECT 1 FROM pg_locks WHERE locktype = 'advisory'
                    AND pid = pg_backend_pid() AND classid = 192784102
                    AND objid = 1 AND objsubid = 2 AND granted
                )
            """)).one()
            self.connection.commit()
            if actual != self.pid or not locked or self.connection.invalidated:
                raise RuntimeError("lock session changed")
        except Exception:
            raise TrackingAbort("PROCESSOR_GATE_UNCONFIRMED") from None


@contextmanager
def processor_gate(db):
    """Cooperative tracked-child/recovery exclusion.

    Does not fence unmodified legacy callers or a process already in an API
    call when its lock connection dies. Single-writer rollout/stop evidence
    remains mandatory. SQLite exclusion is only within one test process.
    """
    require_single_writer()
    bind = db.get_bind()
    if bind.dialect.name == "sqlite":
        if not _SQLITE_TEST_LOCK.acquire(blocking=False):
            raise TrackingAbort("PROCESSOR_BUSY")
        try:
            yield ProcessorGate()
        finally:
            _SQLITE_TEST_LOCK.release()
        return
    if bind.dialect.name != "postgresql":
        raise TrackingAbort("PROCESSOR_GATE_UNSUPPORTED_DB")
    conn = None
    acquired = False
    try:
        try:
            conn = bind.connect()
            acquired, pid = conn.execute(text(
                f"SELECT pg_try_advisory_lock({_LOCK_ARGS}), pg_backend_pid()"
            )).one()
            conn.commit()
        except Exception:
            if conn is not None:
                conn.invalidate()
            raise TrackingAbort("PROCESSOR_GATE_UNAVAILABLE") from None
        if not acquired:
            raise TrackingAbort("PROCESSOR_BUSY")
        yield ProcessorGate(conn, pid)
    finally:
        if conn is not None:
            try:
                if acquired and not conn.invalidated:
                    unlocked = conn.execute(text(
                        f"SELECT pg_advisory_unlock({_LOCK_ARGS})"
                    )).scalar_one()
                    conn.commit()
                    if not unlocked:
                        conn.invalidate()
                elif acquired:
                    conn.invalidate()
            except Exception:
                # Never return a possibly locked connection to the pool.
                conn.invalidate()
            finally:
                conn.close()


@dataclass
class ProcessingMetrics:
    """Attempt-only counters; durable member results come from canonical SQL."""
    counts: Counter = field(default_factory=Counter)
    extraction_health: Counter = field(default_factory=Counter)
    selected: set = field(default_factory=set)
    finalized: set = field(default_factory=set)
    valid: bool = True

    def record(self, event, token=None):
        self.counts[event] += 1
        if event == "selected_attempts":
            self.selected.add(token)
        if event in ("locally_rejected", "ai_finalized"):
            self.finalized.add(token)

    def summary(self, cohort):
        if not self.valid:
            return {"scope": "attempt", "available": False}
        names = ("selected_attempts", "locally_rejected", "ai_submitted",
                 "ai_returned", "ai_finalized", "processed_ok", "invalid",
                 "quarantine", "db_failed", "preparation_failed", "ai_empty_batches")
        return {
            "scope": "attempt", "available": True,
            **{name: self.counts[name] for name in names},
            "unique_selected": len(self.selected),
            "unique_finalized": len(self.finalized),
            "member_finalized": len(self.finalized & cohort),
            "backlog_finalized": len(self.finalized - cohort),
            "extraction_health_attempts": dict(self.extraction_health),
        }


def _lock_run(db, run_id, attempt_id):
    _bounded(db)
    row = db.execute(select(runs).where(
        runs.c.run_id == run_id, runs.c.attempt_id == attempt_id
    ).with_for_update()).mappings().one_or_none()
    if row is None:
        raise OwnershipLost("PROCESSING_ATTEMPT_LOST")
    _validate_run_row(db, row)
    if row["evaluation_status"] != "BLOCKED":
        raise TrackingAbort("EVALUATION_STATE_OUTSIDE_PHASE_1B")
    return row


def _member_outcomes(db, run_id):
    raw, processed = RawListing.__table__, ProcessedListing.__table__
    rows = db.execute(select(
        members.c.token, members.c.first_seen_at,
        raw.c.token.label("raw_token"), raw.c.crawled_at, raw.c.is_processed,
        processed.c.token.label("processed_token"), processed.c.status,
        processed.c.is_valid_ad, processed.c.created_at,
    ).select_from(members.outerjoin(raw, raw.c.token == members.c.token)
                  .outerjoin(processed, processed.c.token == members.c.token))
        .where(members.c.run_id == run_id)).mappings()
    outcomes = {}
    for row in rows:
        status = row["status"]
        if row["raw_token"] is None:
            result = "MISSING_RAW"
        elif row["crawled_at"] is None or row["crawled_at"] != row["first_seen_at"]:
            result = "RAW_IDENTITY_MISMATCH"
        elif row["is_processed"] == 0:
            result = "PENDING"
        elif row["is_processed"] == -1:
            result = "RAW_FAILED"
        elif row["is_processed"] != 1:
            result = "RAW_STATE_UNKNOWN"
        elif row["processed_token"] is None:
            result = "MISSING_PROCESSED"
        elif row["created_at"] is None or row["created_at"] < row["first_seen_at"]:
            # An old orphan/reused processed row is not this observation's result.
            result = "PROCESSED_IDENTITY_UNCONFIRMED"
        elif (status in TERMINAL and row["is_valid_ad"] ==
              (1 if status in ("PROCESSED_OK", "QUARANTINE") else 0)):
            result = status
        else:
            result = "PROCESSED_STATE_UNKNOWN"
        outcomes[row["token"]] = result
    return outcomes


def _verified_crawl(row, count):
    metrics = row["metrics"] or {}
    return (row["tracking_integrity"] == "VALID"
            and row["crawl_status"] == "COMPLETE"
            and row["crawl_finished_at"] is not None
            and row["completion_reason"] == "PAGE_LIMIT"
            and metrics.get("complete") is True
            and type(metrics.get("inserted_tokens")) is int
            and metrics["inserted_tokens"] == count)


def _write_outcomes(db, row, outcomes, metrics, *, processing_error=False,
                    queue_pending=None, recovery=False):
    """Atomic sidecar-only finalization under the run lock and old-attempt CAS."""
    counts = Counter(outcomes.values())
    terminal = sum(counts[s] for s in TERMINAL)
    all_done = terminal == len(outcomes)
    verified = _verified_crawl(row, len(outcomes))
    proc_status = "COMPLETE" if all_done and not processing_error else "PARTIAL"
    if processing_error and not terminal:
        proc_status = "FAILED"
    if recovery and row["crawl_finished_at"] is None:
        # A stopped pre-crawl/in-flight crawl never completed its processing stage.
        proc_status = "PARTIAL" if outcomes else "NOT_VERIFIED"
    status = "SUCCESS" if verified and proc_status == "COMPLETE" else "PARTIAL"
    new_attempt = uuid4() if recovery else row["attempt_id"]
    evidence = dict(row["metrics"] or {})
    evidence["member_outcomes"] = {
        "total": len(outcomes), "finalized": terminal,
        "unresolved": len(outcomes) - terminal, "by_status": dict(counts),
    }
    evidence["verified_crawl"] = verified
    if not recovery:
        evidence["processing_attempt"] = metrics.summary(set(outcomes)) if metrics is not None else {
            "scope": "attempt", "available": False}
        evidence["queue_pending_at_exit"] = queue_pending
    else:
        previous = evidence.get("recovery", {})
        evidence["recovery"] = {
            "count": previous.get("count", 0) + 1,
            "previous_attempt_id": str(row["attempt_id"]),
            "previous_run_status": row["run_status"],
            "previous_processing_status": row["processing_status"],
            "mode": "RECONCILE_ONLY",
            "attempt_metrics_available": False,
            "stopped_owner_confirmed": True,
        }
    failure_stage, error_code = row["failure_stage"], row["error_code"]
    crawl_status, integrity = row["crawl_status"], row["tracking_integrity"]
    if not verified:
        # An inconsistent COMPLETE marker permanently loses tracking integrity.
        # Preserve its original marker for audit; never repair missing members.
        if crawl_status == "COMPLETE":
            integrity = "INVALID"
        # Never invent a completed crawl or promote incomplete/invalid history.
        if recovery and crawl_status in ("RUNNING", "NOT_STARTED"):
            crawl_status = "PARTIAL" if outcomes or (row["metrics"] or {}).get("pages_completed") else "FAILED"
            integrity = "INVALID"
        if crawl_status == "FAILED":
            status = "FAILED"
        failure_stage = failure_stage or "CRAWL"
        error_code = error_code or "CRAWL_NOT_VERIFIED"
    elif status != "SUCCESS":
        failure_stage = failure_stage or "PROCESSING"
        error_code = error_code or ("PROCESSING_INTERRUPTED" if processing_error else "MEMBERS_NOT_FINALIZED")
    # Keep prior failure reason as audit history even after a successful recovery.
    for member_status in counts:
        tokens = [token for token, state in outcomes.items() if state == member_status]
        for offset in range(0, len(tokens), 500):
            chunk = tokens[offset:offset + 500]
            result = db.execute(update(members).where(
                members.c.run_id == row["run_id"], members.c.token.in_(chunk)
            ).values(processing_status=member_status))
            if result.rowcount != len(chunk):
                raise OwnershipLost("MEMBERSHIP_CHANGED")
    result = db.execute(update(runs).where(
        runs.c.run_id == row["run_id"], runs.c.attempt_id == row["attempt_id"],
        runs.c.run_status == row["run_status"], runs.c.crawl_status == row["crawl_status"],
        runs.c.processing_status == row["processing_status"],
        runs.c.tracking_integrity == row["tracking_integrity"],
        runs.c.evaluation_status == "BLOCKED",
    ).values(
        attempt_id=new_attempt, run_status=status, crawl_status=crawl_status,
        tracking_integrity=integrity, processing_status=proc_status,
        finished_at=func.now(), updated_at=func.now(), metrics=evidence,
        failure_stage=failure_stage, error_code=error_code,
    ))
    if result.rowcount != 1:
        raise OwnershipLost("PROCESSING_FINALIZE_CAS_FAILED")
    return {"run_status": status, "processing_status": proc_status,
            "attempt_id": str(new_attempt), "members": evidence["member_outcomes"]}


def finalize_run(db, context, metrics, *, processing_error=False, queue_pending=None, gate=None):
    """No blind retry after an unknown COMMIT. Explicit recovery can reconcile."""
    try:
        row = _lock_run(db, context.run_id, context.attempt_id)
        if (_stored_slot(db, row["scheduled_slot"]) != context.scheduled_slot
                or row["trigger_type"] != context.trigger_type
                or row["schedule_version"] != context.schedule_version
                or row["tracking_integrity"] != ("VALID" if context.valid else "INVALID")
                or row["crawl_finished_at"] is None
                or row["processing_status"] != "NOT_VERIFIED"
                or (row["run_status"], row["crawl_status"]) not in
                   (("RUNNING", "COMPLETE"), ("PARTIAL", "PARTIAL"))):
            raise OwnershipLost("PROCESSING_FINALIZE_NOT_OWNED")
        outcome = _write_outcomes(db, row, _member_outcomes(db, context.run_id),
                                  metrics, processing_error=processing_error,
                                  queue_pending=queue_pending)
        if gate is not None:
            gate.check()
        db.commit()
        return outcome
    except TrackingAbort:
        _rollback_or_abort(db, "PROCESSING_FINALIZE_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "PROCESSING_FINALIZE_ROLLBACK_UNKNOWN")
        raise CompletionUnconfirmed("PROCESSING_FINALIZE_UNCONFIRMED") from None


def recover_run(db, run_id, stopped_attempt_id, *, stopped_owner_confirmed=False):
    """Reconcile one stopped attempt, never start a new crawl or processor.

    Pending members remain pending for the normal queue. An operator can
    reconcile again after ordinary processing, using the new attempt ID.
    No age/time-based takeover or opportunity evaluation.
    """
    if stopped_owner_confirmed is not True:
        raise TrackingAbort("OLD_OWNER_STOP_NOT_CONFIRMED")
    run_id, attempt_id = UUID(str(run_id)), UUID(str(stopped_attempt_id))
    with processor_gate(db) as gate:
        try:
            gate.check()
            require_completion_schema(db)
            row = _lock_run(db, run_id, attempt_id)
            if row["run_status"] not in ("RUNNING", "PARTIAL"):
                raise TrackingAbort("RUN_NOT_RECOVERABLE")
            if row["run_status"] == "PARTIAL" and (
                    row["crawl_status"] != "COMPLETE" or row["tracking_integrity"] != "VALID"
            ) and row["processing_status"] != "NOT_VERIFIED":
                raise TrackingAbort("RUN_ALREADY_TERMINAL")
            outcome = _write_outcomes(db, row, _member_outcomes(db, run_id),
                                      None, recovery=True)
            gate.check()
            db.commit()
            return outcome
        except TrackingAbort:
            _rollback_or_abort(db, "RECOVERY_ROLLBACK_UNKNOWN")
            raise
        except Exception:
            _rollback_or_abort(db, "RECOVERY_ROLLBACK_UNKNOWN")
            raise CompletionUnconfirmed("RECOVERY_COMMIT_UNCONFIRMED") from None
