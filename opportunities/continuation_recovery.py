"""Bounded preparation inside the existing crawl child; no provider reranking.

Only newly registered continuation members are eligible. Original Run outcomes
and canonical processing logic are immutable. Recovered extraction evidence is
appended to the source Run, not fabricated from a processed flag after a crash.
"""
from datetime import datetime, timezone
import os
from uuid import UUID
from sqlalchemy import select, update, func, insert, text
from core.operational_models import cycle_runs as runs, verified_member_scope, CLOSED_CRAWL_REASONS
from core.crawl_schedule import compatible_source_versions
from .continuation_members import M, read_state, registration_values, _stamp
from .continuation_state import OPEN, ContinuationUnavailable as Error, review_ttl_minutes
from . import continuation_ledger as ledger

FLAG = 'OPPORTUNITY_ENABLED'
EVIDENCE = 'continuation_member_health'
RECOVERY_FIELD = 'continuation_recovery'
HEALTH_OK = {'NORMAL', 'WARNING', 'INSUFFICIENT_DATA'}
MAX_MEMBERS = 20000
TERMINAL = {'LOCAL_REJECTED', 'INVALID_AD', 'QUARANTINE', 'PROCESSED_OK'}


def enabled(name=FLAG, default='false'):
    return os.getenv(name, default).strip().lower() in ('true', '1', 'yes')


class UnsafePass(Error):
    """Ownership, replay or canonical proof failure: do not drain backlog."""


def pass_host(db, context):
    from tasks.cycle_tracking import _validate_run_row
    try:
        row = ledger._host(db, context.run_id, context.attempt_id)
        if (not context.valid or row['trigger_type'] != context.trigger_type
                or row['schedule_version'] != context.schedule_version
                or _validate_run_row(db,row) != context.scheduled_slot):
            raise UnsafePass('CONTINUATION_HOST_UNVERIFIED')
        return row
    except Error as exc:
        # A failed host contract is not an ordinary opportunity query failure.
        raise UnsafePass('CONTINUATION_HOST_UNVERIFIED') from exc


def rollback_pass(db):
    from tasks.cycle_tracking import _rollback_or_abort
    _rollback_or_abort(db, 'CONTINUATION_ROLLBACK_UNCONFIRMED')


def commit_pass(db, code):
    from tasks.cycle_tracking import CompletionUnconfirmed
    try:
        db.commit()
    except Exception:
        rollback_pass(db)
        raise CompletionUnconfirmed(code) from None


def batch_limit():
    try:
        value = int(os.getenv('WORKER_RECOVERY_MAX_BATCHES', '2'))
    except ValueError:
        raise Error('RECOVERY_BATCH_LIMIT_INVALID') from None
    if not 0 <= value <= 1000:
        raise Error('RECOVERY_BATCH_LIMIT_INVALID')
    return value


def preflight(db):
    """Scientific preparation is independent of notification delivery gates."""
    required = ('WORKER_RUN_TRACKING_ENABLED', 'WORKER_PROCESSING_TRACKING_ENABLED',
                'WORKER_FRESH_FIRST_ENABLED', 'DIVAR_HEALTH_MONITORING_ENABLED',
                'WORKER_ENRICHMENT_ENABLED')
    if not enabled() or not all(enabled(k) for k in required):
        raise Error('CONTINUATION_PREPARATION_CONFIGURATION_REQUIRED')
    review_ttl_minutes()
    batch_limit()
    # Disable optional preparation for this child if the approved migration is absent.
    try:
        db.execute(select(M).limit(0))
        if db.get_bind().dialect.name == 'postgresql':
            connection = db.connection()
            mapping = connection.get_execution_options().get('schema_translate_map') or {}
            schema = mapping.get(M.schema, M.schema)
            preparer = connection.dialect.identifier_preparer
            relation = preparer.quote(M.name)
            if schema is not None:
                relation = preparer.quote_schema(schema) + '.' + relation
            migrated = db.execute(text("SELECT 1 FROM pg_constraint WHERE "
                "conrelid = to_regclass(:relation) AND "
                "conname = 'ck_worker_member_opportunity_state_v2' AND convalidated"),
                {'relation': relation}).scalar_one_or_none()
            if migrated != 1:
                raise Error('CONTINUATION_MIGRATION_005_REQUIRED')
    finally:
        db.rollback()


def insert_members(db, context, returned):
    """Same Raw INSERT transaction; never initialize historical members."""
    now = datetime.now(timezone.utc)
    rows = []
    for r in returned:
        first = _stamp(db, r['crawled_at'])
        rows.append(dict(run_id=context.run_id, token=r['token'],
                         first_seen_at=first, processing_status='NOT_VERIFIED',
                         **registration_values(first, max(first, now))))
    db.execute(insert(M), rows)


def _health_ok(health):
    return (isinstance(health, dict) and health.get('collection_complete') is True
            and health.get('cohort_evidence_valid') is True
            and isinstance(health.get('assessment'), dict)
            and health['assessment'].get('severity') in HEALTH_OK
            and isinstance(health.get('member_evidence'), dict))


def source_valid(row, host, actual_count):
    """A naturally finalized partial cohort may supply verified individual members."""
    metrics = row['metrics']
    proc = metrics.get('processing') if isinstance(metrics, dict) else None
    return (row['job_name'] == host['job_name'] and row['trigger_type'] == host['trigger_type']
            and row['schedule_version'] in compatible_source_versions(host['schedule_version'])
            and verified_member_scope(row)
            and row['crawl_finished_at'] is not None and row['completion_reason'] in CLOSED_CRAWL_REASONS
            and type(metrics.get('inserted_tokens')) is int
            and type(proc.get('member_count')) is int
            and metrics['inserted_tokens'] == actual_count == proc['member_count']
            and 0 <= actual_count <= MAX_MEMBERS and _health_ok(metrics.get('health')))


def selection(db, host, now, *, old_limit, exclude=()):
    """Current membership first; old work bounded by number of batches only."""
    if type(old_limit) is not int or not 0 <= old_limit <= MAX_MEMBERS:
        raise Error('RECOVERY_MEMBER_LIMIT_INVALID')
    due = (M.c.opportunity_status.in_(tuple(sorted(OPEN))), M.c.first_seen_at <= now,
           M.c.opportunity_updated_at <= now, M.c.opportunity_expires_at >= now)
    fresh = list(db.execute(select(M).where(M.c.run_id == host['run_id'], *due)
                 .order_by(M.c.token).limit(MAX_MEMBERS+1)).mappings())
    if len(fresh) > MAX_MEMBERS:
        raise Error('MEMBER_COHORT_LIMIT')
    old = []
    if old_limit:
        query = select(M).select_from(M.join(runs, runs.c.run_id == M.c.run_id)).where(
            M.c.run_id != host['run_id'], *due,
            runs.c.finished_at.is_not(None), runs.c.finished_at <= host['started_at'],
            runs.c.trigger_type == host['trigger_type'], runs.c.job_name == host['job_name'],
            runs.c.schedule_version.in_(compatible_source_versions(host['schedule_version'])))
        if exclude:
            query = query.where(M.c.token.not_in(tuple(exclude)))
        old = list(db.execute(query.order_by(M.c.opportunity_expires_at, M.c.token)
                              .limit(old_limit)).mappings())
    if len(fresh)+len(old) > MAX_MEMBERS:
        raise Error('MEMBER_COHORT_LIMIT')
    return fresh + old


def source_rows(db, host, rows, *, lock=False):
    from tasks.cycle_tracking import _validate_run_row
    ids = sorted({r['run_id'] for r in rows})
    if not ids:
        return {}
    stmt = select(runs).where(runs.c.run_id.in_(ids)).order_by(runs.c.run_id)
    found = {r['run_id']: r for r in db.execute(stmt.with_for_update() if lock else stmt).mappings()}
    counts = dict(db.execute(select(M.c.run_id, func.count()).where(M.c.run_id.in_(ids))
                             .group_by(M.c.run_id)).all())
    valid = {}
    for rid, row in found.items():
        if not source_valid(row, host, counts.get(rid, 0)):
            continue
        try:
            _validate_run_row(db, row)
        except Exception:
            continue
        valid[rid] = row
    return valid


def canonical_rows(db, tokens, *, lock=False):
    from core.models import RawListing, ProcessedListing
    from tasks.processing_tracking import _canonical_columns, _outcome
    if not tokens:
        return {}
    raw, p = RawListing.__table__, ProcessedListing.__table__
    # Outer join is required for pending or inconsistent members. In PostgreSQL
    # lock actual raw/processed rows separately, not nullable join sides.
    if lock and db.get_bind().dialect.name == 'postgresql':
        for table in (raw, p):
            db.execute(select(table.c.token).where(table.c.token.in_(tokens)).order_by(table.c.token)
                       .with_for_update(read=True)).all()
    stmt = select(M.c.token, M.c.first_seen_at, *_canonical_columns(), p.c.is_real_price).select_from(
        M.outerjoin(raw, raw.c.token == M.c.token).outerjoin(p, p.c.token == M.c.token)
    ).where(M.c.token.in_(tokens)).order_by(M.c.token)
    return {r['token']: (dict(r), _outcome(r, member=True)) for r in db.execute(stmt).mappings()}


def member_health(db, member, source, canonical, outcome):
    """Positive terminal evidence only; no inference from a raw processed flag."""
    try:
        metrics = source['metrics']
        if member['processing_status'] == outcome:
            evidence = metrics['health']['member_evidence'].get(member['token'])
            end = _stamp(db, source['finished_at'])
        else:
            proof = metrics.get(EVIDENCE, {}).get(member['token'])
            if (not isinstance(proof, dict) or proof.get('outcome') != outcome
                    or UUID(proof['recovery_run_id']) == member['run_id']
                    or proof.get('collection_complete') is not True
                    or proof.get('severity') not in HEALTH_OK):
                return None
            if proof.get('created_at') != _stamp(db, canonical['created_at']).isoformat():
                return None
            evidence, end = proof.get('member_evidence'), datetime.fromisoformat(proof['observed_at'])
        if (not isinstance(evidence, dict) or evidence.get('outcome') != outcome
                or not isinstance(evidence.get('last_signals'), list)
                or not all(isinstance(s, str) for s in evidence['last_signals'])
                or _stamp(db, canonical['created_at']) > end):
            return None
        first = _stamp(db, member['first_seen_at'])
        if not first <= datetime.fromisoformat(evidence['last_at']) <= end:
            return None
        return evidence
    except (KeyError, ValueError, TypeError, AttributeError):
        return None


def expire_open(db, now, *, limit=MAX_MEMBERS):
    """Never expire an in-flight reservation or touch canonical processing."""
    tokens = list(db.execute(select(M.c.token).where(
        M.c.opportunity_status.in_(tuple(sorted(OPEN))), M.c.opportunity_expires_at < now)
        .order_by(M.c.opportunity_expires_at, M.c.token).limit(limit)).scalars())
    if tokens:
        db.execute(update(M).where(M.c.token.in_(tokens), M.c.opportunity_status.in_(tuple(sorted(OPEN))),
            M.c.opportunity_expires_at < now, M.c.opportunity_updated_at <= now).values(
            opportunity_status='EXPIRED', opportunity_reason='REVIEW_EXPIRED',
            opportunity_updated_at=now, opportunity_revision=M.c.opportunity_revision+1))


def atomic_member_evidence(db, context, metrics, token, expected, batch_tokens):
    """Append proof in the SAME transaction as Raw and Processed writes.

    A source Run is historical; only supplemental evidence is changed.
    No begin_write/commit/rollback here: those would split the transaction.
    """
    from tasks.cycle_tracking import _validate_run_row
    if not db.in_transaction() or token not in expected or token not in batch_tokens:
        raise Error('RECOVERY_MEMBER_NOT_SELECTED')
    host = db.execute(select(runs).where(runs.c.run_id == context.run_id,
        runs.c.attempt_id == context.attempt_id).with_for_update()).mappings().one_or_none()
    if (host is None or not context.valid or _validate_run_row(db,host) != context.scheduled_slot
            or host['trigger_type'] != context.trigger_type
            or host['schedule_version'] != context.schedule_version
            or host['run_status'] not in ('SUCCESS','PARTIAL')
            or host['finished_at'] is None or host['tracking_integrity'] != 'VALID'
            or host['evaluation_status'] != 'BLOCKED'):
        raise Error('RECOVERY_HOST_CHANGED')
    marker = host['metrics'].get(RECOVERY_FIELD)
    if (not isinstance(marker,dict) or marker.get('status') != 'STARTED'
            or marker.get('attempt_id') != str(context.attempt_id)
            or token not in marker.get('old_tokens',())):
        raise Error('RECOVERY_HOST_CHANGED')
    member = db.execute(select(M).where(M.c.token==token).with_for_update()).mappings().one()
    source_id,state = expected[token]
    if (member['run_id'] != source_id or source_id == context.run_id
            or read_state(db,member) != state or member['processing_status'] != 'PENDING'
            or state.stage != 'PROCESSING' or state.status not in OPEN):
        raise Error('RECOVERY_MEMBER_CHANGED')
    sources = source_rows(db,host,[member],lock=True)
    if source_id not in sources:
        raise Error('RECOVERY_SOURCE_UNVERIFIED')
    canonical,outcome = canonical_rows(db,[token])[token]
    monitor = metrics.health_monitor
    if outcome not in TERMINAL or monitor is None or metrics.observation_failed:
        raise Error('RECOVERY_CANONICAL_EVIDENCE_UNVERIFIED')
    # Preserve the existing batch health assessment over observed extraction
    # signals; other tokens' terminal outcomes are not needed for that rate.
    report = monitor.report({t:outcome if t==token else 'PENDING' for t in batch_tokens},
                            None,natural=False,collector_complete=True,evidence_valid=True)
    evidence = report['member_evidence'].get(token)
    now = datetime.now(timezone.utc)
    if (report['collection_complete'] is not True or report['cohort_evidence_valid'] is not True
            or not isinstance(evidence,dict) or evidence.get('outcome') != outcome
            or not state.first_seen_at <= datetime.fromisoformat(evidence['last_at']) <= now
            or _stamp(db,canonical['created_at']) > now):
        raise Error('RECOVERY_HEALTH_EVIDENCE_UNVERIFIED')
    row = sources[source_id]
    old = row['metrics'].get(EVIDENCE,{})
    if not isinstance(old,dict) or token in old:
        raise Error('RECOVERY_EVIDENCE_ALREADY_RECORDED')
    proof = dict(outcome=outcome,member_evidence=evidence,
        created_at=_stamp(db,canonical['created_at']).isoformat(),observed_at=now.isoformat(),
        recovery_run_id=str(context.run_id),collection_complete=True,
        severity=report['assessment']['severity'],atomic_terminal_commit=True)
    changed = db.execute(update(runs).where(runs.c.run_id==source_id,
        runs.c.attempt_id==row['attempt_id']).values(metrics=dict(row['metrics'],
            **{EVIDENCE:dict(old,**{token:proof})}),updated_at=now))
    if changed.rowcount != 1:
        raise Error('RECOVERY_SOURCE_CHANGED')


def start_fresh_only(db, context, confirmed_marker):
    """Continue fresh preparation only after an ordinary recovery failure.
    Never resume an existing marker unless this invocation committed it.
    """
    ledger.begin_write(db)
    host = pass_host(db, context)
    current = host["metrics"].get(RECOVERY_FIELD)
    if (current != confirmed_marker
            or (confirmed_marker is None and RECOVERY_FIELD in host["metrics"])
            or any(k in host["metrics"] for k in ("continuation_preparation", "llm_reranking", "opportunity"))):
        raise UnsafePass("RECOVERY_PASS_ALREADY_RECORDED")
    if current is not None and (current.get("status") != "STARTED"
                                or current.get("attempt_id") != str(context.attempt_id)):
        raise UnsafePass("RECOVERY_PASS_ALREADY_RECORDED")
    now = datetime.now(timezone.utc)
    marker = dict(status="STARTED", old_tokens=[], attempt_id=str(context.attempt_id),
                  recorded_at=now.isoformat(), recovery_status="UNAVAILABLE",
                  abandoned_old_count=len(current["old_tokens"]) if current else 0)
    result = db.execute(update(runs).where(runs.c.run_id == context.run_id,
        runs.c.attempt_id == context.attempt_id).values(
        metrics=dict(host["metrics"], **{RECOVERY_FIELD: marker}), updated_at=now))
    if result.rowcount != 1:
        raise UnsafePass("RECOVERY_HOST_CHANGED")
    commit_pass(db, "RECOVERY_FRESH_ONLY_COMMIT_UNCONFIRMED")


def recover_pending(db, context, processor, *, batch_size, max_batches, pause=None,
                    backlog_exclude=None, stats=None, progress=None):
    """Process at most max_batches of older, verified, still-pending members.

    Caller owns the existing single worker. Recheck before each batch. No DB
    transaction across the processor/HTTP. Terminal canonical writes and
    their supplemental health proof commit together, one token at a time.
    """
    from tasks.cycle_tracking import TrackingAbort, CompletionUnconfirmed
    from tasks.processing_tracking import ProcessingMetrics
    from tasks.extraction_health import HealthMonitor
    from tasks.processing_selection import verify_backlog_owner
    if (type(batch_size) is not int or batch_size < 1 or type(max_batches) is not int
            or not 0 <= max_batches <= 1000 or batch_size*max_batches > MAX_MEMBERS):
        raise Error('RECOVERY_BATCH_LIMIT_INVALID')
    ledger.begin_write(db)
    host = pass_host(db, context)
    now = datetime.now(timezone.utc)
    if any(k in host['metrics'] for k in (RECOVERY_FIELD, 'continuation_preparation', 'llm_reranking', 'opportunity')):
        rollback_pass(db)
        raise UnsafePass('RECOVERY_PASS_ALREADY_RECORDED')
    expire_open(db, now)
    chosen = selection(db, host, now, old_limit=batch_size*max_batches)
    old = [r for r in chosen if r['run_id'] != context.run_id]
    old_tokens = tuple(r['token'] for r in old)
    if backlog_exclude is not None:
        # Keep the whole selected old scope out of the same host's backlog,
        # even if a later query fails or its opportunity TTL expires mid-pass.
        backlog_exclude.update(old_tokens)
    pending = [r for r in old if r['opportunity_stage'] == 'PROCESSING'
               and r['processing_status'] == 'PENDING']
    marker = dict(status='STARTED', old_tokens=list(old_tokens),
                  attempt_id=str(context.attempt_id), recorded_at=now.isoformat())
    result = db.execute(update(runs).where(runs.c.run_id == context.run_id,
        runs.c.attempt_id == context.attempt_id).values(
        metrics=dict(host['metrics'], **{RECOVERY_FIELD: marker}), updated_at=now))
    if result.rowcount != 1:
        raise UnsafePass('RECOVERY_HOST_CHANGED')
    commit_pass(db, 'RECOVERY_START_COMMIT_UNCONFIRMED')
    if progress is not None:
        progress['marker'] = marker
    if stats is not None:
        stats.update(recovery_selected=len(old_tokens),recovery_attempted=0,recovery_finalized=0)
    attempted = set()
    for offset in range(0, len(pending), batch_size):
        ledger.begin_write(db)
        host = pass_host(db, context)
        now = datetime.now(timezone.utc)
        original = {r['token']: read_state(db, r) for r in pending[offset:offset+batch_size]}
        selected = list(db.execute(select(M).where(M.c.token.in_(tuple(original)),
            M.c.opportunity_status.in_(tuple(sorted(OPEN))), M.c.opportunity_expires_at >= now)
            .order_by(M.c.token).with_for_update()).mappings())
        sources = source_rows(db, host, selected, lock=True)
        canonical = canonical_rows(db, tuple(original), lock=True)
        tokens = [r['token'] for r in selected if r['run_id'] in sources
                  and read_state(db, r) == original[r['token']]
                  and canonical[r['token']][1] == 'PENDING']
        attempted.update(tokens)
        rollback_pass(db)
        if not tokens:
            continue
        verify_backlog_owner(db, context)
        metrics = ProcessingMetrics()
        metrics.health_monitor = HealthMonitor()
        expected = {r['token']:(r['run_id'],read_state(db,r)) for r in selected if r['token'] in tokens}
        metrics.before_terminal_commit = lambda session,token: atomic_member_evidence(
            session,context,metrics,token,expected,tuple(tokens))
        # The canonical processor invokes the callback before EVERY successful
        # terminal commit. A commit error stops this pass, with no second write
        # or automatic retry based on an uncertain result.
        if stats is not None:
            stats['recovery_attempted'] = len(attempted)
        try:
            processor(db,batch_size=batch_size,metrics=metrics,tokens=tokens)
        except TrackingAbort:
            raise
        except Exception:
            # An escaping processor error has no reliable per-token commit
            # acknowledgement; do not assume the batch had no side effects.
            raise CompletionUnconfirmed('RECOVERY_PROCESSOR_OUTCOME_UNCONFIRMED') from None
        rollback_pass(db)
        # Read-only contract check; never manufacture proof after the fact.
        try:
            canonical = canonical_rows(db,tokens)
            if set(canonical) != set(tokens):
                raise UnsafePass('RECOVERY_ATOMIC_PROOF_MISSING')
            terminal = [t for t in tokens if canonical[t][1] in TERMINAL]
            owners = dict(db.execute(select(M.c.token,M.c.run_id).where(
                M.c.token.in_(terminal))).all()) if terminal else {}
            if set(owners) != set(terminal):
                raise UnsafePass('RECOVERY_ATOMIC_PROOF_MISSING')
            sources = dict(db.execute(select(runs.c.run_id,runs.c.metrics).where(
                runs.c.run_id.in_(set(owners.values())))).all()) if owners else {}
            verified_finalized = 0
            for token in terminal:
                row,outcome = canonical[token]
                proof = sources.get(owners[token],{}).get(EVIDENCE,{}).get(token)
                if (not isinstance(proof,dict) or proof.get('atomic_terminal_commit') is not True
                        or proof.get('recovery_run_id') != str(context.run_id) or proof.get('outcome') != outcome
                        or proof.get('created_at') != _stamp(db,row['created_at']).isoformat()):
                    raise UnsafePass('RECOVERY_ATOMIC_PROOF_MISSING')
                verified_finalized += 1
        except (TrackingAbort, UnsafePass):
            raise
        except Exception:
            # A post-write proof read failure is not an ordinary selection failure.
            raise UnsafePass('RECOVERY_ATOMIC_PROOF_UNAVAILABLE') from None
        rollback_pass(db)
        if stats is not None:
            stats['recovery_finalized'] += verified_finalized
        if pause:
            pause()
    return old_tokens, attempted
