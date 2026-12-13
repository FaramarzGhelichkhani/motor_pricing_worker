"""Durable Shadow reservation, one provider attempt, no automatic recovery.

Provider/model tariffs and enforceable billing/deadline limits must be approved
before connecting a real transport. The default Worker supplies no transport.
"""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import os
import time
from uuid import uuid4
from sqlalchemy import select, update, func, text
from . import reranker as llm, runner as op, detector as d, market as m, enrichment as en

FIELD = 'llm_reranking'
BUDGET_LOCK = 730046
MAX_DAY_ROWS = 128


def _blocked(reason):
    return dict(version=llm.VERSION, mode='SHADOW', status='BLOCKED', reason=reason,
                evaluation_authorized=False, delivery_authorized=False, fallback_authorized=False)


def _row(db, context, lock=False):
    from core.operational_models import cycle_runs as runs
    from tasks.cycle_tracking import _validate_run_row
    stmt = select(runs).where(runs.c.run_id == context.run_id, runs.c.attempt_id == context.attempt_id)
    row = db.execute(stmt.with_for_update() if lock else stmt).mappings().one_or_none()
    if (row is None or not context.valid or _validate_run_row(db, row) != context.scheduled_slot
            or row['trigger_type'] != context.trigger_type or row['schedule_version'] != context.schedule_version
            or (row['run_status'], row['crawl_status'], row['processing_status'], row['tracking_integrity'], row['evaluation_status']) !=
               ('SUCCESS', 'COMPLETE', 'COMPLETE', 'VALID', 'BLOCKED')):
        raise llm.RerankUnavailable('RUN_NOT_AUTHORIZED')
    metrics = row['metrics']
    prior = metrics.get('opportunity') if isinstance(metrics, dict) else None
    proc = metrics.get('processing') if isinstance(metrics, dict) else None
    if (not isinstance(prior, dict) or prior.get('version') != d.VERSION or prior.get('status') != 'COMPLETE'
            or prior.get('mode') != 'SHADOW' or any(prior.get(k) is not False for k in
                ('evaluation_authorized', 'delivery_authorized', 'fallback_authorized'))
            or not isinstance(proc, dict) or proc.get('recovered') is not False
            or proc.get('crawl_evidence_valid') is not True or proc.get('member_count_verified') is not True):
        raise llm.RerankUnavailable('OPPORTUNITY_NOT_AUTHORIZED')
    return row


def _read(db, context, config, *, existing=False):
    """Rebuild shortlist from same frozen evidence, not from an additional fit."""
    m.begin_read(db)
    try:
        row = _row(db, context)
        if FIELD in row['metrics'] and not existing:
            return row, None, None, None
        report = row['metrics']['opportunity']
        snapshot = op._snapshot(db, row)
        now = datetime.now(timezone.utc)
        if now - op._stamp(row['started_at']) > timedelta(minutes=180):
            raise llm.RerankUnavailable('RUN_TOO_OLD')
        bundle, publication_id = en._load_pin(now)
        candidates, decisions, watch_hash, reference = op._candidate_inputs(row, snapshot, bundle, publication_id)
        if watch_hash != report['watchlist_hash'] or reference != report['reference']:
            raise llm.RerankUnavailable('OPPORTUNITY_INPUT_CHANGED')
        expected = []
        if candidates:
            pin = m.parse_release_pin(os.environ['OPPORTUNITY_RELEASE_PIN'], row['operational_day'], op._stamp(row['started_at']), now)
            if report['release']['pin_hash'] != d.digest(pin):
                raise llm.RerankUnavailable('RELEASE_CHANGED')
            cells, histories, pinned = m.read_prices(db, [c['key'] for c in candidates], pin)
            expected, _, _ = d.shortlist(candidates, cells, pinned)
            for rank, c in enumerate(expected, 1):
                group = c['key'][:len(d.GROUP)]
                gid = d.digest(list(group))
                if report['groups'][gid] != m.group_context(histories.get(group, []), pin['date']):
                    raise llm.RerankUnavailable('GROUP_CONTEXT_CHANGED')
                c.update(rank=rank, group_id=gid, key=list(c['key']))
        observed = report['shortlist']
        if len(expected) != len(observed) or any(
                {k: v for k, v in stored.items() if k != 'local_market'} != c
                for c, stored in zip(expected, observed)):
            raise llm.RerankUnavailable('SHORTLIST_CHANGED')
        request, mapping = llm.build_request(report, snapshot[0], config)
        return row, snapshot, request, mapping
    finally:
        db.rollback()


def _fresh_deadlines(row):
    now = datetime.now(timezone.utc)
    report = row['metrics']['opportunity']
    if (now - op._stamp(row['started_at']) > timedelta(minutes=180)
            or now >= m.aware(report['release']['expires_at'])
            or now - m.aware(report['reference']['cutoff']) > timedelta(minutes=int(os.environ['WORKER_ENRICHMENT_MAX_AGE_MINUTES']))):
        raise llm.RerankUnavailable('INPUT_DEADLINE_EXPIRED')


def _begin_write(db, day):
    from tasks.cycle_tracking import _bounded
    db.rollback()
    dialect = db.get_bind().dialect.name
    if dialect == 'sqlite':
        db.execute(text('BEGIN IMMEDIATE'))
    elif dialect != 'postgresql':
        raise llm.RerankUnavailable('DIALECT_UNSUPPORTED')
    _bounded(db)
    if dialect == 'postgresql':
        # All reservations for one operational day serialize, independent of Run.
        db.execute(text('SELECT pg_advisory_xact_lock(:namespace, :day)'),
                   {'namespace': BUDGET_LOCK, 'day': day.toordinal()})


def _charge(db, day, daily_budget):
    from core.operational_models import cycle_runs as runs
    metrics = runs.c.metrics
    if db.get_bind().dialect.name == 'postgresql':
        root_kind, kind = func.jsonb_typeof(metrics), func.jsonb_typeof(metrics[FIELD])
    else:
        root_kind, kind = func.json_type(metrics), func.json_type(metrics, '$.' + FIELD)
    values = db.execute(select(root_kind, kind, metrics[FIELD].as_json()).where(
        runs.c.operational_day == day).limit(MAX_DAY_ROWS + 1)).all()
    if len(values) > MAX_DAY_ROWS:
        raise llm.RerankUnavailable('BUDGET_SCAN_LIMIT')
    total = 0
    for root, kind, value in values:
        if root != 'object':
            raise llm.RerankUnavailable('BUDGET_LEDGER_UNVERIFIED')
        if kind is None and value is None:
            continue
        if (kind != 'object' or not isinstance(value, dict) or value.get('version') != llm.VERSION
                or type(value.get('reserved_microusd')) is not int or value['reserved_microusd'] < 0
                or value.get('budget_overrun') is not False
                or (value['reserved_microusd'] and value.get('daily_budget_microusd') != daily_budget)):
            raise llm.RerankUnavailable('BUDGET_LEDGER_UNVERIFIED')
        total += value['reserved_microusd']  # no refunds; unknown charged in full
    return total


def _save(db, context, row, report):
    from core.operational_models import cycle_runs as runs
    changed = db.execute(update(runs).where(runs.c.run_id == context.run_id, runs.c.attempt_id == context.attempt_id,
        runs.c.run_status == 'SUCCESS', runs.c.evaluation_status == 'BLOCKED').values(
        metrics=dict(row['metrics'], **{FIELD: report}), updated_at=func.now()))
    if changed.rowcount != 1:
        raise llm.RerankUnavailable('LLM_OWNER_LOST')
    db.commit()


def run_shadow_reranking(db, context, *, config=None, transport=None):
    """No provider by default. An explicitly supplied adapter is a single attempt.

    No DB transaction across transport. No live/fallback/send authority, even
    for a valid result. An unconfirmed reservation is never dispatched again.
    """
    if not op._enabled('OPPORTUNITY_LLM_ENABLED'):
        return _blocked('LLM_DISABLED')
    if (not op._enabled('OPPORTUNITY_ENABLED') or not op._enabled('OPPORTUNITY_SHADOW_MODE', 'true')
            or op._enabled('OPPORTUNITY_SEND_ENABLED') or op._enabled('OPPORTUNITY_MATH_FALLBACK_ENABLED')):
        return _blocked('SHADOW_CONFIGURATION_REQUIRED')
    if not isinstance(config, llm.Config) or not callable(transport):
        return _blocked('PROVIDER_NOT_APPROVED')
    try:
        row, snapshot, request, mapping = _read(db, context, config)
        if FIELD in row['metrics']:
            stored = row['metrics'][FIELD]
            return stored if isinstance(stored, dict) and stored.get('status') in ('VALID', 'FAILED', 'SKIPPED_EMPTY', 'SKIPPED_LIMIT') else _blocked('REQUEST_OUTCOME_UNKNOWN')
        day = row['operational_day']
        _begin_write(db, day)
        current = _row(db, context, lock=True)
        if current['metrics'] != row['metrics']:
            raise llm.RerankUnavailable('RUN_EVIDENCE_CHANGED')
        op._compare_snapshots(snapshot, op._snapshot(db, current, lock=True))
        skip = 'SKIPPED_EMPTY' if not mapping else 'SKIPPED_LIMIT' if not config.max_selected else None
        reserve = 0 if skip else config.reservation_microusd
        if reserve and _charge(db, day, config.daily_microusd) + reserve > config.daily_microusd:
            raise llm.RerankUnavailable('DAILY_SHADOW_BUDGET_EXHAUSTED')
        if mapping:
            _fresh_deadlines(current)
        marker = dict(_blocked(None), status=skip or 'REQUEST_RESERVED', request_id=uuid4().hex,
                      attempt=0 if skip else 1, requested_at=datetime.now(timezone.utc).isoformat(), model=config.model,
                      prompt_version=llm.PROMPT_VERSION, schema_version=llm.SCHEMA_VERSION,
                      input_sha256=d.digest(request), candidate_set_sha256=d.digest(mapping), candidate_ids=mapping,
                      opportunity_sha256=d.digest(row['metrics']['opportunity']), reserved_microusd=reserve,
                      daily_budget_microusd=config.daily_microusd, input_token_limit=config.input_tokens,
                      output_token_limit=config.output_tokens, timeout_seconds=config.timeout_seconds,
                      usage_status='NOT_REQUESTED' if skip else 'UNKNOWN', budget_overrun=False,
                      decision=None, fallback_ids=[])
        _save(db, context, current, marker)  # may raise despite commit: do not contact provider
        if skip:
            return marker
        if db.in_transaction():
            raise llm.RerankUnavailable('OPEN_TRANSACTION_BEFORE_TRANSPORT')
        started = time.monotonic()
        try:
            reply = transport(deepcopy(request), config)
        except TimeoutError:
            reply = llm.Reply('TIMEOUT')
        except Exception:
            reply = llm.Reply('TRANSPORT_UNKNOWN')
        elapsed = time.monotonic()-started
        outcome = llm.assess(reply, request, config)
        if elapsed > config.timeout_seconds:
            outcome.update(status='FAILED', reason='TIMEOUT', decision=None)
        final = dict(marker, **outcome, latency_seconds=round(elapsed, 6), finished_at=datetime.now(timezone.utc).isoformat())
        # A valid response can only be recorded as such if all evidence still
        # matches; failed attempts retain their conservative budget reservation.
        fresh_snapshot = None
        if outcome['status'] == 'VALID':
            try:
                fresh, fresh_snapshot, new_request, new_mapping = _read(db, context, config, existing=True)
                if fresh['metrics'][FIELD] != marker or new_mapping != mapping or d.digest(new_request) != marker['input_sha256']:
                    raise llm.RerankUnavailable('INPUT_CHANGED_AFTER_REQUEST')
            except Exception:
                final.update(status='FAILED', reason='INPUT_CHANGED_AFTER_REQUEST', decision=None)
                fresh_snapshot = None
        _begin_write(db, day)
        current = _row(db, context, lock=True)
        if current['metrics'].get(FIELD) != marker:
            raise llm.RerankUnavailable('REQUEST_OWNER_LOST')
        if final['status'] == 'VALID':
            try:
                op._compare_snapshots(fresh_snapshot, op._snapshot(db, current, lock=True))
                _fresh_deadlines(current)
                if (current['metrics'] != fresh['metrics']
                        or d.digest(current['metrics']['opportunity']) != marker['opportunity_sha256']):
                    raise llm.RerankUnavailable('INPUT_CHANGED_AFTER_REQUEST')
            except (AssertionError, llm.RerankUnavailable, d.OpportunityUnavailable, en.EnrichmentUnavailable):
                final.update(status='FAILED', reason='INPUT_CHANGED_AFTER_REQUEST', decision=None)
        final['experiments'] = llm.experiments(request, final)
        _save(db, context, current, final)
        return final
    except Exception as exc:
        try:
            db.rollback()
        except Exception:
            try:
                db.invalidate()
            except Exception:
                pass
        safe = str(exc) if isinstance(exc, llm.RerankUnavailable) and str(exc) in (
            'DAILY_SHADOW_BUDGET_EXHAUSTED', 'BUDGET_LEDGER_UNVERIFIED', 'BUDGET_SCAN_LIMIT',
            'RUN_TOO_OLD', 'RUN_NOT_AUTHORIZED', 'OPPORTUNITY_NOT_AUTHORIZED', 'SHORTLIST_CHANGED',
            'RELEASE_CHANGED', 'GROUP_CONTEXT_CHANGED', 'OPPORTUNITY_INPUT_CHANGED', 'INPUT_BUDGET_EXCEEDED', 'INPUT_DEADLINE_EXPIRED') else 'LLM_NOT_CONFIRMED'
        return _blocked(safe)
