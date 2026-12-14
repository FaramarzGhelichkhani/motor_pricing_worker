"""Phase 6: durable attempts, simple Free Tier quota and one reserve model."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone, time as clock_time
from zoneinfo import ZoneInfo
import os
import time
from uuid import uuid4
from sqlalchemy import select, update, func, text
from . import reranker as llm, runner as op, detector as d, market as m, enrichment as en

FIELD = 'llm_reranking'
BUDGET_LOCK = 730046
MAX_DAY_ROWS = 128
PACIFIC = ZoneInfo('America/Los_Angeles')
from .provider_policy import (MAX_ATTEMPTS, POLICY_VERSION, LEGACY_POLICY_VERSION,
                              next_model, retry_delay, valid_attempt_order)
from .provider_diagnostics import diagnostic_code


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
            return row, None, None, None, None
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
        submitted = observed[:config.max_candidates]
        # Exactly one new market SELECT, on initial preparation only. After
        # transport revalidate canonical inputs and release; reuse observed market.
        market = (row['metrics'][FIELD]['market_context'] if existing else
                  m.read_comparable_market(db, submitted, row['run_id'], op._stamp(row['started_at']))
                  if submitted and config.max_per_run else {})
        if not config.max_per_run and submitted:
            return row, snapshot, None, {}, market
        request, mapping = llm.build_request(report, snapshot[0], snapshot[3], market, config)
        return row, snapshot, request, mapping, market
    finally:
        db.rollback()


def _fresh_deadlines(row):
    now = datetime.now(timezone.utc)
    report = row['metrics']['opportunity']
    if (now - op._stamp(row['started_at']) > timedelta(minutes=180)
            or now >= m.aware(report['release']['expires_at'])
            or now - m.aware(report['reference']['cutoff']) > timedelta(minutes=int(os.environ['WORKER_ENRICHMENT_MAX_AGE_MINUTES']))):
        raise llm.RerankUnavailable('INPUT_DEADLINE_EXPIRED')


def _begin_write(db):
    from tasks.cycle_tracking import _bounded
    db.rollback()
    dialect = db.get_bind().dialect.name
    if dialect == 'sqlite':
        db.execute(text('BEGIN IMMEDIATE'))
    elif dialect != 'postgresql':
        raise llm.RerankUnavailable('DIALECT_UNSUPPORTED')
    _bounded(db)
    if dialect == 'postgresql':
        # One small lock for both approved models, including day boundaries.
        db.execute(text('SELECT pg_advisory_xact_lock(:namespace, 0)'), {'namespace': BUDGET_LOCK})


def _quota(db, config, now, size, *, pending_completion=None):
    """Use the shared reader for legacy and mixed-source reservations."""
    from .provider_budget import quota, QuotaUnavailable, LEDGER_VERSION
    if llm.VERSION != LEDGER_VERSION:
        raise llm.RerankUnavailable('QUOTA_LEDGER_UNVERIFIED')
    try:
        return quota(db, config, now, size, pending_completion=pending_completion)
    except QuotaUnavailable as exc:
        raise llm.RerankUnavailable(str(exc)) from None


def _reservation(model, now, size):
    return dict(model=model, requested_at=now.isoformat(), input_bytes=size, status='RESERVED',
                usage_status='UNKNOWN')


def _save(db, context, row, report):
    from core.operational_models import cycle_runs as runs
    changed = db.execute(update(runs).where(runs.c.run_id == context.run_id, runs.c.attempt_id == context.attempt_id,
        runs.c.run_status == 'SUCCESS', runs.c.evaluation_status == 'BLOCKED').values(
        metrics=dict(row['metrics'], **{FIELD: report}), updated_at=func.now()))
    if changed.rowcount != 1:
        raise llm.RerankUnavailable('LLM_OWNER_LOST')
    db.commit()


def _recheck(db, context, config, marker, initial_snapshot):
    fresh, snapshot, request, mapping, _ = _read(db, context, config, existing=True)
    if (fresh['metrics'][FIELD] != marker or mapping != marker['candidate_ids']
            or d.digest(request) != marker['input_sha256']
            or llm.report_evidence(fresh['metrics']['opportunity'], snapshot[3], mapping) != marker['report_evidence']):
        raise llm.RerankUnavailable('INPUT_CHANGED_AFTER_REQUEST')
    op._compare_snapshots(initial_snapshot, snapshot)
    return fresh, snapshot


def _locked_recheck(db, context, fresh, snapshot):
    current = _row(db, context, lock=True)
    if current['metrics'] != fresh['metrics']:
        raise llm.RerankUnavailable('RUN_EVIDENCE_CHANGED')
    op._compare_snapshots(snapshot, op._snapshot(db, current, lock=True))
    _fresh_deadlines(current)
    return current


def run_shadow_reranking(db, context, *, config=None, transport=None):
    """One batch, at most three primary attempts and two reserve attempts."""
    if not op._enabled('OPPORTUNITY_LLM_ENABLED'):
        return _blocked('LLM_DISABLED')
    if (not op._enabled('OPPORTUNITY_ENABLED') or not op._enabled('OPPORTUNITY_SHADOW_MODE', 'true')
            or op._enabled('OPPORTUNITY_SEND_ENABLED') or op._enabled('OPPORTUNITY_MATH_FALLBACK_ENABLED')):
        return _blocked('SHADOW_CONFIGURATION_REQUIRED')
    if not isinstance(config, llm.Config) or not callable(transport):
        return _blocked('PROVIDER_NOT_APPROVED')
    try:
        row, snapshot, request, mapping, market = _read(db, context, config)
        if FIELD in row['metrics']:
            stored = row['metrics'][FIELD]
            if isinstance(stored, dict) and stored.get('version') == llm.VERSION and stored.get('status') in (
                    'VALID', 'FAILED', 'SKIPPED_EMPTY', 'SKIPPED_LIMIT'):
                return stored
            return _blocked('REQUEST_OUTCOME_UNKNOWN')
        _begin_write(db)
        current = _row(db, context, lock=True)
        if current['metrics'] != row['metrics']:
            raise llm.RerankUnavailable('RUN_EVIDENCE_CHANGED')
        op._compare_snapshots(snapshot, op._snapshot(db, current, lock=True))
        skip = 'SKIPPED_LIMIT' if not config.max_per_run else 'SKIPPED_EMPTY' if not mapping else None
        now = datetime.now(timezone.utc)
        model, size, attempts = config.model, 0, []
        if not skip:
            _fresh_deadlines(current)
            size = llm.request_size(request)
            quota = _quota(db, config, now, size)
            if quota[model] == 'RPD':
                model = config.reserve_model
            if quota[model] is not None:
                db.rollback()
                return _blocked('MODEL_QUOTA_EXHAUSTED')
            attempts.append(_reservation(model, now, size))
        marker = dict(_blocked(None), status=skip or 'REQUEST_RESERVED', request_id=uuid4().hex,
                      access_policy=POLICY_VERSION, primary_model=config.model, reserve_model=config.reserve_model,
                      model=model, attempts=attempts, requested_at=now.isoformat(),
                      prompt_version=llm.PROMPT_VERSION, schema_version=llm.SCHEMA_VERSION,
                      input_sha256=d.digest(request), candidate_set_sha256=d.digest(mapping), candidate_ids=mapping,
                      opportunity_sha256=d.digest(row['metrics']['opportunity']),
                      market_context=market, market_observed_at=now.isoformat(),
                      report_evidence=llm.report_evidence(row['metrics']['opportunity'], snapshot[3], mapping),
                      max_per_run=config.max_per_run, max_candidates=config.max_candidates,
                      input_byte_limit=config.input_byte_limit, output_token_limit=None,
                      timeout_seconds=config.timeout_seconds, decision=None, fallback_ids=[],
                      usage_status='NOT_REQUESTED' if skip else 'UNKNOWN')
        _save(db, context, current, marker)
        if skip:
            return marker
        retry_stop = None
        while True:
            if db.in_transaction():
                raise llm.RerankUnavailable('OPEN_TRANSACTION_BEFORE_TRANSPORT')
            _fresh_deadlines(row)
            # Do not dispatch a reservation across the provider day reset.
            if datetime.now(timezone.utc).astimezone(PACIFIC).date() != m.aware(
                    marker['attempts'][-1]['requested_at']).astimezone(PACIFIC).date():
                return _blocked('QUOTA_DAY_CHANGED_BEFORE_DISPATCH')
            started = time.monotonic()
            try:
                reply = transport(deepcopy(request), model, config)
            except TimeoutError:
                reply = llm.Reply('TIMEOUT')
            except Exception:
                reply = llm.Reply('TRANSPORT_UNKNOWN')
            elapsed = time.monotonic()-started
            outcome = llm.assess(reply, request, config)
            if elapsed > config.timeout_seconds:
                outcome.update(status='FAILED', reason='TIMEOUT', decision=None)
            completed = dict(marker['attempts'][-1], status=outcome['reason'] or 'OK',
                             finished_at=datetime.now(timezone.utc).isoformat(),
                             usage_status=outcome['usage_status'], usage=outcome['usage'],
                             latency_seconds=round(elapsed, 6))
            completed['diagnostic_code'] = diagnostic_code(outcome['reason'] or 'OK')
            # Only fixed categories and numeric HTTP status are persisted;
            # arbitrary provider messages/headers remain outside the ledger.
            info = getattr(reply, 'diagnostics', None)
            if isinstance(info, dict):
                code = info.get('http_status')
                if type(code) is int and 100 <= code <= 599:
                    completed['http_status'] = code
            attempts = marker['attempts'][:-1]+[completed]
            model_attempts = sum(a['model'] == model for a in attempts)
            target = next_model(model, config.model, config.reserve_model, outcome['reason'], model_attempts)
            if target is None:
                break
            if target == model:
                time.sleep(retry_delay(outcome['reason'], model_attempts))
            # Recheck immutable inputs, TTL and quota before EACH new attempt.
            # The completed prior attempt and new reservation are committed
            # together; crash or ambiguous commit never resumes an old batch.
            ready = False
            for check in range(2):
                try:
                    fresh, fresh_snapshot = _recheck(db, context, config, marker, snapshot)
                    _begin_write(db)
                    current = _locked_recheck(db, context, fresh, fresh_snapshot)
                    now = datetime.now(timezone.utc)
                    quota = _quota(db, config, now, size,
                                   pending_completion=(marker['request_id'], completed))
                    if target == config.model and quota[target] == 'RPD':
                        target = config.reserve_model
                    if quota[target] is None:
                        ready = True
                        break
                    blocked = quota[target]
                    db.rollback()
                    if check == 0 and blocked in ('RPM','TPM'):
                        # No transaction or lock held during bounded wait.
                        time.sleep(61)
                        continue
                    retry_stop = 'RETRY_BUDGET_' + blocked
                    break
                except Exception:
                    db.rollback()
                    retry_stop = 'RETRY_EVIDENCE_OR_QUOTA_UNVERIFIED'
                    break
            if not ready:
                break
            model = target
            marker = dict(marker, model=model, attempts=attempts+[_reservation(model, now, size)])
            _save(db, context, current, marker)  # unknown commit => never dispatch
        final = dict(marker, **outcome, attempts=attempts, finished_at=datetime.now(timezone.utc).isoformat())
        if retry_stop is not None:
            final['access_retry_stopped_reason'] = retry_stop
        fresh = fresh_snapshot = None
        if outcome['status'] == 'VALID':
            try:
                fresh, fresh_snapshot = _recheck(db, context, config, marker, snapshot)
            except Exception:
                final.update(status='FAILED', reason='INPUT_CHANGED_AFTER_REQUEST', decision=None)
        _begin_write(db)
        current = _row(db, context, lock=True)
        if current['metrics'].get(FIELD) != marker:
            raise llm.RerankUnavailable('REQUEST_OWNER_LOST')
        if final['status'] == 'VALID':
            try:
                current = _locked_recheck(db, context, fresh, fresh_snapshot)
            except (AssertionError, llm.RerankUnavailable, d.OpportunityUnavailable, en.EnrichmentUnavailable):
                final.update(status='FAILED', reason='INPUT_CHANGED_AFTER_REQUEST', decision=None)
        final['experiments'] = llm.experiments(row['metrics']['opportunity'], mapping, final, config.max_per_run)
        # Pure preview only: no outbox, quota reservation or network.
        try:
            from .notification_shadow import mixed_opportunity_preview
            with db.begin_nested():
                final['notification_preview'] = mixed_opportunity_preview(
                    db, current, current['metrics']['opportunity'], final, now=datetime.now(timezone.utc))
        except Exception:
            final['notification_preview'] = dict(status='UNAVAILABLE', delivery_authorized=False)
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
            'QUOTA_LEDGER_UNVERIFIED', 'QUOTA_SCAN_LIMIT', 'RUN_TOO_OLD', 'RUN_NOT_AUTHORIZED',
            'OPPORTUNITY_NOT_AUTHORIZED', 'SHORTLIST_CHANGED', 'RELEASE_CHANGED', 'GROUP_CONTEXT_CHANGED',
            'OPPORTUNITY_INPUT_CHANGED', 'INPUT_BUDGET_EXCEEDED', 'INPUT_DEADLINE_EXPIRED') else 'LLM_NOT_CONFIRMED'
        return _blocked(safe)
