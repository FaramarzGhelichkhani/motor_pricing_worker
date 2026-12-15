"""Phase 1B: committed processing outcomes and explicit stopped-owner recovery.

Only operational tables are written. No crawl, AI, canonical retries or
opportunity evaluation here. A single scheduler/processor across all replicas
is a prerequisite; row locks are not a distributed lock across Gemini calls.
"""
from collections import Counter, defaultdict
from uuid import UUID, uuid4

from sqlalchemy import select, update, func, bindparam
from sqlalchemy.exc import DBAPIError
from tasks.extraction_health import observe, load_baseline, unavailable_report, log_summary
from core.models import RawListing, ProcessedListing
from core.operational_models import cycle_runs as runs, cycle_members as members, CLOSED_CRAWL_REASONS
from tasks.cycle_tracking import (
    RunContext, TrackingAbort, OwnershipLost, CompletionUnconfirmed,
    _bounded, _validate_run_row, _rollback_or_abort,
)

LOCAL_REJECTIONS = frozenset(("INVALID_TITLE_SPAM", "INVALID_PRICE_RANGE", "INVALID_OLD_YEAR"))
TERMINAL = frozenset(("LOCAL_REJECTED", "INVALID_AD", "QUARANTINE", "PROCESSED_OK"))
NORMAL_STOPS = frozenset(("QUEUE_EMPTY", "NO_PROGRESS", "MEMBERS_COMPLETE"))
EVENTS = ("selected", "local_finalized", "ai_submitted", "ai_returned", "ai_finalized",
          "db_failed", "prep_failed", "ai_empty_response")


class ProcessingMetrics:
    """In-memory attempts, separate from verified durable member outcomes."""
    def __init__(self):
        self.attempts = Counter()
        self.tokens = defaultdict(set)
        self.observation_failed = False
        self.returned_finalized = 0
        self.health_monitor = None
        # Opt-in recovery callback; runs inside the canonical terminal commit.
        self.before_terminal_commit = None

    def note(self, event, tokens=()):
        for token in tokens:
            self.attempts[event] += 1
            self.tokens[event].add(token)

    def summary(self, cohort):
        return {
            "attempts": {event: self.attempts[event] for event in EVENTS},
            "unique": {event: len(self.tokens[event]) for event in EVENTS},
            "member_selected": len(self.tokens["selected"] & cohort),
            "backlog_selected": len(self.tokens["selected"] - cohort),
            "member_unique": {event: len(self.tokens[event] & cohort) for event in EVENTS},
            "backlog_unique": {event: len(self.tokens[event] & (self.tokens["selected"] - cohort))
                               for event in EVENTS},
            "unmatched_ai_returned": len(self.tokens["ai_returned"] - self.tokens["ai_submitted"]),
            "processor_returned_finalized": self.returned_finalized,
            "collector_complete": not self.observation_failed,
        }


def _row(db, context, *, lock=False):
    stmt = select(runs).where(runs.c.run_id == context.run_id,
                              runs.c.attempt_id == context.attempt_id)
    row = db.execute(stmt.with_for_update() if lock else stmt).mappings().one_or_none()
    if row is None:
        raise OwnershipLost("PROCESSING_OWNER_LOST")
    if (_validate_run_row(db, row) != context.scheduled_slot
            or row["trigger_type"] != context.trigger_type
            or row["schedule_version"] != context.schedule_version
            or row["tracking_integrity"] != ("VALID" if context.valid else "INVALID")
            or row["evaluation_status"] != "BLOCKED"):
        raise OwnershipLost("PROCESSING_CONTRACT_MISMATCH")
    return row


def _change(db, row, **values):
    result = db.execute(update(runs).where(
        runs.c.run_id == row["run_id"], runs.c.attempt_id == row["attempt_id"],
        runs.c.run_status == row["run_status"], runs.c.crawl_status == row["crawl_status"],
        runs.c.processing_status == row["processing_status"],
        runs.c.tracking_integrity == row["tracking_integrity"],
        runs.c.evaluation_status == "BLOCKED",
    ).values(updated_at=func.now(), **values))
    if result.rowcount != 1:
        raise OwnershipLost("PROCESSING_CAS_LOST")


def _crawl_closed(row):
    return (row["crawl_finished_at"] is not None and
            (row["run_status"], row["crawl_status"]) in
            (("RUNNING", "COMPLETE"), ("PARTIAL", "PARTIAL")))


def start_processing(db, context):
    """Claim processing once after the durable crawl marker."""
    try:
        _bounded(db)
        row = _row(db, context, lock=True)
        if not _crawl_closed(row) or row["processing_status"] != "NOT_VERIFIED":
            raise OwnershipLost("PROCESSING_START_REFUSED")
        _change(db, row, processing_status="RUNNING", finished_at=None)
        db.commit()
    except OwnershipLost:
        _rollback_or_abort(db, "PROCESSING_START_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "PROCESSING_START_ROLLBACK_UNKNOWN")
        raise CompletionUnconfirmed("PROCESSING_START_UNCONFIRMED") from None


def verify_processing_attempt(db, context):
    """Check before each batch; do not hold transaction across AI."""
    try:
        _bounded(db)
        row = _row(db, context)
        if not _crawl_closed(row) or row["processing_status"] != "RUNNING":
            raise OwnershipLost("PROCESSING_ATTEMPT_NOT_ACTIVE")
        db.rollback()
    except OwnershipLost:
        _rollback_or_abort(db, "PROCESSING_OWNER_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "PROCESSING_OWNER_ROLLBACK_UNKNOWN")
        raise CompletionUnconfirmed("PROCESSING_OWNER_UNCONFIRMED") from None


def _outcome(row, *, member):
    # The canonical flag alone is insufficient. Verify exact membership
    # provenance and that the Processed record is not older than the Raw.
    if row["raw_token"] is None or row["crawled_at"] is None:
        return "INCONSISTENT"
    if member and row["crawled_at"] != row["first_seen_at"]:
        return "INCONSISTENT"
    flag = row["is_processed"]
    if flag == 0:
        return "PENDING"
    if flag == -1:
        return "DB_FAILED"
    if flag != 1 or row["processed_token"] is None or row["created_at"] is None:
        return "INCONSISTENT"
    if row["created_at"] < row["crawled_at"]:
        return "INCONSISTENT"
    status, valid = row["status"], row["is_valid_ad"]
    if status in LOCAL_REJECTIONS and valid == 0:
        return "LOCAL_REJECTED"
    if status == "INVALID_AD" and valid == 0:
        return status
    if status in ("PROCESSED_OK", "QUARANTINE") and valid == 1:
        return status
    return "INCONSISTENT"


def _canonical_columns():
    raw, processed = RawListing.__table__, ProcessedListing.__table__
    return (raw.c.token.label("raw_token"), raw.c.crawled_at, raw.c.is_processed,
            processed.c.token.label("processed_token"), processed.c.created_at,
            processed.c.status, processed.c.is_valid_ad)


def _members_snapshot(db, run_id, *, local_reasons=None):
    raw, processed = RawListing.__table__, ProcessedListing.__table__
    query = select(members.c.token, members.c.first_seen_at, *_canonical_columns()).select_from(
        members.outerjoin(raw, raw.c.token == members.c.token)
               .outerjoin(processed, processed.c.token == members.c.token)
    ).where(members.c.run_id == run_id)
    outcomes = {}
    for row in db.execute(query).mappings():
        outcome = _outcome(row, member=True)
        outcomes[row["token"]] = outcome
        if outcome == "LOCAL_REJECTED" and local_reasons is not None:
            local_reasons[row["status"]] += 1
    return outcomes


def _backlog_snapshot(db, tokens):
    raw, processed = RawListing.__table__, ProcessedListing.__table__
    counts = Counter()
    tokens = sorted(tokens)
    for offset in range(0, len(tokens), 500):
        chunk = tokens[offset:offset+500]
        rows = db.execute(select(*_canonical_columns()).select_from(
            raw.outerjoin(processed, processed.c.token == raw.c.token)
        ).where(raw.c.token.in_(chunk))).mappings().all()
        counts.update(_outcome(row, member=False) for row in rows)
        counts["INCONSISTENT"] += len(chunk) - len(rows)
    return counts


def _optional_snapshot(db, read, *, monitor=None, name="read"):
    """Isolate an optional read in a savepoint, never mask lost connection.

    Savepoint creation, release, or rollback failure propagates: the outer
    finalization transaction must still be usable before it may commit.
    """
    nested = db.begin_nested()
    try:
        value = read()
    except Exception as exc:
        nested.rollback()
        if (isinstance(exc, DBAPIError) and exc.connection_invalidated
                or not db.is_active or not db.in_transaction()):
            raise
        observe(monitor, "note_optional_error", name, exc)
        return None
    nested.commit()
    return value


def _pending_queue_count(db):
    raw = RawListing.__table__
    return db.execute(select(func.count()).select_from(raw).where(
        raw.c.is_processed == 0)).scalar_one()


def _write_members(db, run_id, outcomes):
    if not outcomes:
        return
    stmt = update(members).where(members.c.run_id == run_id,
        members.c.token == bindparam("member_token")).values(processing_status=bindparam("outcome"))
    result = db.execute(stmt, [{"member_token": t, "outcome": s} for t, s in outcomes.items()])
    if result.rowcount != len(outcomes):
        raise OwnershipLost("MEMBER_OUTCOME_COUNT_CHANGED")


def _finish(db, row, metrics, stop_reason, *, recovery=False, new_attempt=None):
    """Called under row lock; snapshot + member statuses + final CAS in one transaction."""
    local_reasons = Counter()
    outcomes = _members_snapshot(db, row["run_id"], local_reasons=local_reasons)
    counts = Counter(outcomes.values())
    finalized = sum(counts[s] for s in TERMINAL)
    all_final = finalized == len(outcomes)
    previous = dict(row["metrics"] or {})
    expected_count = previous.get("inserted_tokens")
    count_verified = type(expected_count) is int and expected_count == len(outcomes)
    crawl_ok = (row["crawl_status"] == "COMPLETE" and row["crawl_finished_at"] is not None
                and row["tracking_integrity"] == "VALID"
                and previous.get("complete") is True
                and count_verified
                and row["completion_reason"] == "PAGE_LIMIT")
    # Membership/processing evidence is independent of complete list coverage.
    # An interrupted or unconfirmed owner must not acquire evaluation rights.
    member_scope_ok = (not recovery and count_verified and _crawl_closed(row)
                       and row["tracking_integrity"] == "VALID"
                       and previous.get("complete") is (row["crawl_status"] == "COMPLETE")
                       and row["completion_reason"] in CLOSED_CRAWL_REASONS)
    clean_stop = stop_reason in NORMAL_STOPS or (recovery and stop_reason == "RECOVERED_SNAPSHOT")
    success = crawl_ok and all_final and clean_stop
    # Recovery never repairs invalid/unknown crawl integrity or promotes a
    # finalized PARTIAL/FAILED run. A verified empty cohort is valid.
    if success:
        overall = "SUCCESS"
    elif row["crawl_status"] == "NOT_STARTED" and not outcomes:
        overall = "FAILED"
    elif row["crawl_status"] == "FAILED" and not outcomes:
        overall = "FAILED"
    elif not outcomes and not previous.get("pages_completed") and row["crawl_status"] == "RUNNING":
        overall = "FAILED"
    else:
        overall = "PARTIAL"
    proc_status = "COMPLETE" if count_verified and all_final and clean_stop and _crawl_closed(row) else (
        "PARTIAL" if finalized else "FAILED" if stop_reason == "PROCESSOR_EXCEPTION" else "PARTIAL")
    if not count_verified and _crawl_closed(row):
        proc_status = "UNVERIFIED"
    if recovery and (not _crawl_closed(row) or row["completion_reason"] in
                     ("CRAWL_NOT_COMPLETED", "INTERRUPTED_BEFORE_VERIFIED_CRAWL_END")):
        proc_status = "UNVERIFIED"
    summary = {
        "stop_reason": stop_reason, "member_count": len(outcomes),
        "expected_member_count": expected_count if type(expected_count) is int else None,
        "member_count_verified": count_verified,
        "member_finalized": finalized,
        "remaining_member_pending": counts["PENDING"],
        "member_outcomes": {s: counts[s] for s in sorted(TERMINAL | {"PENDING", "DB_FAILED", "INCONSISTENT"})},
        "local_rejection_reasons": dict(sorted(local_reasons.items())),
        "crawl_evidence_valid": crawl_ok,
        "member_scope_verified": member_scope_ok,
        "attempt_metrics": None, "backlog_outcomes": None, "backlog_finalized": None,
        "backlog_scope": "OBSERVED_SELECTED_TOKENS_ONLY",
        "backlog_snapshot_available": False,
        "global_pending_at_finalization": None,
        "global_queue_empty_at_finalization": None,
        "recovered": recovery,
    }
    monitor = getattr(metrics, "health_monitor", None)
    if metrics is not None:
        summary["attempt_metrics"] = metrics.summary(set(outcomes))
        if not metrics.observation_failed:
            backlog = _optional_snapshot(db, lambda: _backlog_snapshot(
                db, metrics.tokens["selected"] - set(outcomes)), monitor=monitor, name="backlog")
            if backlog is not None:
                summary["backlog_outcomes"] = dict(backlog)
                summary["backlog_finalized"] = sum(backlog[s] for s in TERMINAL)
                summary["backlog_snapshot_available"] = True
    # Global pending count is an independent optional snapshot, not a SUCCESS
    # condition and not a count of all historical failures.
    pending = _optional_snapshot(db, lambda: _pending_queue_count(db), monitor=monitor, name="queue")
    if pending is not None:
        summary["global_pending_at_finalization"] = pending
        summary["global_queue_empty_at_finalization"] = pending == 0
    if recovery:
        summary["previous_attempt_id"] = str(row["attempt_id"])
        summary["recovery_policy"] = "STOPPED_OWNER_SNAPSHOT_ONLY"
        # This is the time of reconciliation, not the actual historical
        # processor exit time. No opportunity or replay authorization here.
        summary["process_finished_at_is_reconciliation"] = proc_status != "UNVERIFIED"
    if monitor is not None:
        baseline = _optional_snapshot(db, lambda: load_baseline(db, row), monitor=monitor, name="baseline")
        try:
            previous["health"] = monitor.report(outcomes, baseline,
                natural=member_scope_ok and row["trigger_type"] == "SCHEDULED",
                collector_complete=not metrics.observation_failed,
                evidence_valid=member_scope_ok)
        except Exception:
            # Unknown diagnostics cannot roll back already verified outcomes.
            previous["health"] = unavailable_report(previous.get("health"))
    elif recovery and isinstance(previous.get("health"), dict):
        # No reconstruction of lost extraction attempts or timing.
        previous["health"] = dict(previous["health"], collection_complete=False,
                                  baseline_sample=None, recovered=True)
    previous["processing"] = summary
    _write_members(db, row["run_id"], outcomes)
    values = dict(run_status=overall, processing_status=proc_status,
                  evaluation_status="BLOCKED", finished_at=func.now(), metrics=previous)
    if _crawl_closed(row) and proc_status != "UNVERIFIED":
        values["process_finished_at"] = func.now()
    if recovery:
        values["attempt_id"] = new_attempt
        if not _crawl_closed(row):
            values.update(crawl_status="FAILED" if overall == "FAILED" else "PARTIAL",
                          tracking_integrity="INVALID",
                          crawl_finished_at=row["crawl_finished_at"] or func.now(),
                          completion_reason="INTERRUPTED_BEFORE_VERIFIED_CRAWL_END")
    if overall != "SUCCESS":
        values["failure_stage"] = row["failure_stage"] or ("RECOVERY" if recovery else "PROCESSING")
        values["error_code"] = row["error_code"] or (
            "MEMBER_COUNT_UNVERIFIED" if not count_verified and _crawl_closed(row) else
            "CRAWL_EVIDENCE_INCOMPLETE" if not crawl_ok else
            "MEMBER_OUTCOMES_INCOMPLETE" if not all_final else stop_reason)
    _change(db, row, **values)
    db.commit()
    # Only emit committed, verified canonical outcomes here.
    log_summary(f"PROCESSING SUMMARY: members={len(outcomes)} count_verified={count_verified} "
          f"finalized={finalized} outcomes={summary['member_outcomes']} "
          f"local_reasons={summary['local_rejection_reasons']} "
          f"global_pending={summary['global_pending_at_finalization']}")
    if monitor is not None:
        assessment = (previous.get("health") or {}).get("assessment") or {}
        log_summary(f"HEALTH SUMMARY: severity={assessment.get('severity')} "
                    f"baseline_runs={assessment.get('baseline_runs')} reasons={assessment.get('reason_codes')}")
    return dict(summary, run_status=overall, processing_status=proc_status)


def finalize_run(db, context, metrics, stop_reason):
    if stop_reason not in NORMAL_STOPS | {"PROCESSOR_EXCEPTION"}:
        raise ValueError("Unknown processing stop reason")
    try:
        db.rollback()
        _bounded(db)
        row = _row(db, context, lock=True)
        if not _crawl_closed(row) or row["processing_status"] != "RUNNING":
            raise OwnershipLost("PROCESSING_FINALIZATION_REFUSED")
        return _finish(db, row, metrics, stop_reason)
    except OwnershipLost:
        _rollback_or_abort(db, "PROCESSING_FINALIZE_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "PROCESSING_FINALIZE_ROLLBACK_UNKNOWN")
        # No blind replay after ambiguous COMMIT. Explicit recovery requires
        # exact old attempt and refuses already terminal results.
        raise CompletionUnconfirmed("PROCESSING_FINALIZATION_UNCONFIRMED") from None


def recover_stopped_run(db, run_id, attempt_id, *, stopped_owner_confirmed=False):
    """Explicit reconciliation ONLY after externally verified stop of all writers.

    No automatic takeover, no re-crawl, no AI calls, no resets of -1/PENDING.
    Pending rows continue through the existing general queue in later slots.
    Run snapshot is final; a still-incomplete cohort is not auto-promoted later.
    """
    if stopped_owner_confirmed is not True:
        raise TrackingAbort("ALL_OLD_WRITERS_STOP_NOT_CONFIRMED")
    run_id, attempt_id = UUID(str(run_id)), UUID(str(attempt_id))
    try:
        _bounded(db)
        row = db.execute(select(runs).where(runs.c.run_id == run_id,
            runs.c.attempt_id == attempt_id).with_for_update()).mappings().one_or_none()
        if (row is None or row["job_name"] != "crawl_and_process"
                or row["evaluation_status"] != "BLOCKED"
                or row["run_status"] not in ("RUNNING", "PARTIAL")
                or row["processing_status"] not in ("NOT_VERIFIED", "RUNNING")
                or (row["run_status"] == "PARTIAL" and not _crawl_closed(row))):
            raise OwnershipLost("RECOVERY_NOT_ALLOWED")
        _validate_run_row(db, row)
        return _finish(db, row, None, "RECOVERED_SNAPSHOT", recovery=True, new_attempt=uuid4())
    except OwnershipLost:
        _rollback_or_abort(db, "RECOVERY_ROLLBACK_UNKNOWN")
        raise
    except Exception:
        _rollback_or_abort(db, "RECOVERY_ROLLBACK_UNKNOWN")
        raise CompletionUnconfirmed("RECOVERY_UNCONFIRMED") from None
