"""Draft mixed-source Shadow ledger, one evaluation per CURRENT Run.

Uses the existing llm_reranking field and shared provider budget. No calls to
Gemini, Outbox, Crawler or Scheduler. Scientific and member-health gates must
be supplied by the future integration; a ledger reservation alone is NOT
permission to dispatch. The caller must commit before any external effect and
must never dispatch from a reservation merely rediscovered after a crash.
"""
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
import math
from uuid import UUID, uuid4
from sqlalchemy import select, update, text
from core.operational_models import cycle_runs as runs, verified_member_scope
from core.crawl_schedule import JOB_NAME, SCHEDULE_VERSION, operational_day, validate_slot, active_version
from . import provider_budget as budget, provider_policy as policy
from .continuation_members import M, _advance, read_state, _stamp
from .continuation_state import MemberState, ContinuationUnavailable as Error, CODE, eligible_for_review
from .continuation_reference import digest, hash_ok, stamp, validate_metadata, require_same_frozen

VERSION = 'mixed-source-evaluation-v1'
PROMPT_VERSION = 'fa-opportunity-ranking-v5.1'
SCHEMA_VERSION = 'rank-all-score-v3'
# Owner-approved successor-only recovery allowance. Freeze it at the
# FIRST reservation; historical zero-allowance ledgers are not upgraded.
MAX_EXTRA_ATTEMPTS = 2
APPROVED_EXTRA_ATTEMPTS = 2
KNOWN_RETRYABLE = policy.ACCESS_FAILURES - {'TRANSPORT_UNKNOWN'}


@dataclass(frozen=True)
class Binding:
    source_run_id: UUID
    token: str
    state: MemberState
    evidence_sha256: str


def begin_write(db):
    """Use the SAME global budget lock as the legacy LLM path."""
    budget.begin_write(db)
    db.info['continuation_write_tx'] = db.get_transaction()


def _require_write(db):
    if not db.in_transaction() or db.info.get('continuation_write_tx') is not db.get_transaction():
        raise Error('LEDGER_WRITE_TRANSACTION_REQUIRED')


def _locked_run(db, run_id):
    _require_write(db)
    dialect = db.get_bind().dialect.name
    if dialect == 'postgresql':
        # Also lock here so an accidental caller cannot use a different lock.
        db.execute(text('SELECT pg_advisory_xact_lock(:namespace, 0)'), {'namespace': budget.BUDGET_LOCK})
    elif dialect != 'sqlite':
        raise Error('DIALECT_UNSUPPORTED')
    row = db.execute(select(runs).where(runs.c.run_id == run_id).with_for_update()).mappings().one_or_none()
    if row is None:
        raise Error('EVALUATION_RUN_MISSING')
    return row


def _host(db, run_id, attempt_id):
    row = _locked_run(db, run_id)
    if (row['attempt_id'] != attempt_id or row['job_name'] != JOB_NAME
            or row['schedule_version'] != active_version()
            or row['evaluation_status'] != 'BLOCKED' or not verified_member_scope(row)):
        raise Error('EVALUATION_HOST_NOT_VERIFIED')
    slot = _stamp(db, row['scheduled_slot'])
    if row['trigger_type'] == 'SCHEDULED':
        if slot is None or operational_day(validate_slot(slot, row['schedule_version'])) != row['operational_day']:
            raise Error('EVALUATION_SLOT_INVALID')
    elif row['trigger_type'] != 'MANUAL' or slot is not None:
        raise Error('EVALUATION_SLOT_INVALID')
    return row


def _members(db, tokens):
    rows = db.execute(select(M).where(M.c.token.in_(tuple(tokens))).order_by(M.c.token)
                      .with_for_update()).mappings().all()
    if len(rows) != len(tokens):
        raise Error('EVALUATION_MEMBER_MISSING')
    states = {}
    for row in rows:
        state = read_state(db, row)
        if state is None:
            raise Error('MEMBER_STATE_UNINITIALIZED')
        states[row['token']] = (row['run_id'], state)
    return states


def _origin(binding, previous, extra):
    s = binding.state
    return dict(source_run_id=str(binding.source_run_id), first_seen_at=s.first_seen_at.isoformat(),
                expires_at=s.expires_at.isoformat(), member_revision=s.revision,
                input_evidence_sha256=binding.evidence_sha256,
                predecessor=str(s.evaluation_id) if s.evaluation_id else None,
                prior_attempts=previous, extra_attempts=extra)


def _chain(db, token, source, first, expiry, predecessor, primary, reserve, now, *, cache, seen=()):
    """Derive cumulative counts from immutable predecessor records, never reset.

    At most seven total charged attempts under this draft. Reject cycles,
    inconsistent counts, old non-continuation ledgers and uncertain outcomes.
    """
    zero = {primary: 0, reserve: 0}
    if predecessor is None:
        return zero, None
    if predecessor in seen or len(seen) >= policy.MAX_ATTEMPTS + MAX_EXTRA_ATTEMPTS:
        raise Error('EVALUATION_PREDECESSOR_INVALID')
    if predecessor not in cache:
        row = db.execute(select(runs.c.metrics).where(runs.c.run_id == predecessor)).scalar_one_or_none()
        cache[predecessor] = row.get(budget.FIELD) if isinstance(row, dict) else None
    record = cache[predecessor]
    if (not isinstance(record, dict) or record.get('continuation_version') != VERSION
            or record.get('evaluation_id') != str(predecessor) or record.get('version') != budget.LEDGER_VERSION
            or record.get('mode') != 'SHADOW'
            or any(record.get(k) is not False for k in ('evaluation_authorized','delivery_authorized','fallback_authorized'))
            or record.get('status') != 'FAILED' or record.get('reason') not in KNOWN_RETRYABLE
            or record.get('decision') is not None or record.get('primary_model') != primary
            or record.get('reserve_model') != reserve or record.get('access_policy') != policy.POLICY_VERSION):
        raise Error('EVALUATION_PREDECESSOR_UNVERIFIED')
    origins, mapping = record.get('origins'), record.get('candidate_ids')
    if (not isinstance(origins,dict) or not isinstance(mapping,dict) or len(mapping) != len(origins)
            or not all(isinstance(t,str) for t in mapping.values()) or set(mapping.values()) != set(origins)
            or record.get('candidate_set_sha256') != digest(mapping) or not hash_ok(record.get('input_sha256'))):
        raise Error('EVALUATION_PREDECESSOR_UNVERIFIED')
    member = origins.get(token)
    if (not isinstance(member, dict) or member.get('source_run_id') != str(source)
            or member.get('first_seen_at') != first.isoformat() or member.get('expires_at') != expiry.isoformat()):
        raise Error('EVALUATION_PREDECESSOR_UNVERIFIED')
    attempts = record.get('attempts')
    if (not isinstance(attempts, list) or not attempts or not all(isinstance(a, dict) for a in attempts)
            or not policy.valid_attempt_order([a.get('model') for a in attempts], primary, reserve)
            or any(a.get('status') not in policy.ACCESS_FAILURES for a in attempts)
            or attempts[-1].get('status') != record['reason']):
        raise Error('EVALUATION_PREDECESSOR_UNVERIFIED')
    try:
        for a in attempts:
            if (not first <= stamp(a['requested_at']) <= expiry
                    or not stamp(a['requested_at']) <= stamp(a['finished_at']) <= now):
                raise Error('EVALUATION_PREDECESSOR_UNVERIFIED')
        prior_id = UUID(member['predecessor']) if member.get('predecessor') else None
    except (KeyError, ValueError, TypeError):
        raise Error('EVALUATION_PREDECESSOR_UNVERIFIED') from None
    counts, previous_extra = _chain(db, token, source, first, expiry, prior_id, primary, reserve, now,
                                    cache=cache, seen=seen+(predecessor,))
    extra = member.get('extra_attempts')
    recorded_counts = member.get('prior_attempts')
    if (not isinstance(recorded_counts, dict) or set(recorded_counts) != set(counts)
            or any(type(n) is not int or n < 0 for n in recorded_counts.values())):
        raise Error('EVALUATION_PREDECESSOR_UNVERIFIED')
    if (type(extra) is not int or not 0 <= extra <= MAX_EXTRA_ATTEMPTS
            or recorded_counts != counts or (previous_extra is not None and previous_extra != extra)):
        raise Error('EVALUATION_PREDECESSOR_UNVERIFIED')
    counts = {model: count+sum(a['model'] == model for a in attempts) for model,count in counts.items()}
    if (not _within_budget(counts, primary, reserve, extra)
            or (sum(recorded_counts.values()) < policy.MAX_ATTEMPTS
                and not _within_budget(counts, primary, reserve, 0))):
        raise Error('EVALUATION_PREDECESSOR_UNVERIFIED')
    return counts, extra


def _within_budget(counts, primary, reserve, extra):
    return (sum(counts.values()) <= policy.MAX_ATTEMPTS+extra
            and max(0, counts[primary]-policy.PRIMARY_ATTEMPTS)
            + max(0, counts[reserve]-policy.RESERVE_ATTEMPTS) <= extra)


def _can_add(origins, attempts, model, config):
    primary, reserve = config.model, config.reserve_model
    for origin in origins.values():
        counts = {m: origin['prior_attempts'][m]+sum(a['model'] == m for a in attempts)
                  for m in (primary, reserve)}
        counts[model] += 1
        # No model may borrow from the extra allowance in the evaluation
        # that consumes the fifth base attempt. Only a verified successor
        # with five previously charged attempts may spend the allowance.
        allowance = origin['extra_attempts'] if sum(origin['prior_attempts'].values()) >= policy.MAX_ATTEMPTS else 0
        if not _within_budget(counts, primary, reserve, allowance):
            return False
    return True


def remaining_models(db, binding, config, now, *, extra_attempts=0, cache=None):
    """Read-only preselection hint; reserve repeats the proof under the lock.

    Future selector excludes an exhausted member before building a mixed batch.
    No new allowance is granted to an existing predecessor.
    """
    now = stamp(now)
    if type(extra_attempts) is not int or not 0 <= extra_attempts <= MAX_EXTRA_ATTEMPTS:
        raise Error('EVALUATION_LIMIT_INVALID')
    s = binding.state
    if not eligible_for_review(s, now) or s.stage != 'RANKING':
        return ()
    counts, old_extra = _chain(db, binding.token, binding.source_run_id, s.first_seen_at, s.expires_at,
        s.evaluation_id, config.model, config.reserve_model, now, cache={} if cache is None else cache)
    extra = extra_attempts if old_extra is None else old_extra
    origin = _origin(binding, counts, extra)
    return tuple(m for m in (config.model,config.reserve_model)
                 if _can_add({binding.token:origin}, [], m, config))


def _reservation(model, now, size):
    return dict(model=model, requested_at=now.isoformat(), input_bytes=size, status='RESERVED', usage_status='UNKNOWN')


def _save(db, row, marker, now):
    # Host row already locked; owner and terminal canonical status stay intact.
    changed = db.execute(update(runs).where(runs.c.run_id == row['run_id'],
        runs.c.attempt_id == row['attempt_id'], runs.c.run_status == row['run_status'],
        runs.c.evaluation_status == 'BLOCKED').values(
        metrics=dict(row['metrics'], **{budget.FIELD: marker}), updated_at=now))
    if changed.rowcount != 1:
        raise Error('EVALUATION_OWNER_CHANGED')


def _request_contract(request, config):
    from . import reranker as llm
    if (not isinstance(config, llm.Config) or request.get('instruction') != llm.PROMPT
            or llm.PROMPT_VERSION != PROMPT_VERSION or llm.SCHEMA_VERSION != SCHEMA_VERSION):
        raise Error('EVALUATION_REQUEST_CONTRACT_INVALID')
    return llm.request_size(request)


def reserve(db, run_id, attempt_id, bindings, request, mapping, reference, config, now,
            *, extra_attempts=0):
    """Atomically reserve members AND first provider attempt; no commit/dispatch.

    Input must already have passed the future scientific/health/locked recheck
    gate. Call begin_write, recheck, reserve, then commit exactly once. A failed
    or uncertain commit MUST NOT be replayed as a new request.
    """
    size = _request_contract(request, config)
    return _reserve(db, run_id, attempt_id, bindings, request, mapping, reference,
                    config, now, size=size, extra_attempts=extra_attempts)


def _reserve(db, run_id, attempt_id, bindings, request, mapping, reference, config, now,
             *, size, extra_attempts=0):
    _require_write(db)
    now = stamp(now)
    validate_metadata(reference, now)
    if (type(extra_attempts) is not int or not 0 <= extra_attempts <= MAX_EXTRA_ATTEMPTS
            or type(size) is not int or not 1 <= size <= config.input_byte_limit
            or not 1 <= len(bindings) <= min(30, config.max_candidates) or not 1 <= config.max_per_run <= 15):
        raise Error('EVALUATION_LIMIT_INVALID')
    by_token = {b.token: b for b in bindings}
    ids = [c['candidate_id'] for c in request['candidates']]
    if (len(by_token) != len(bindings) or len(ids) != len(bindings) or len(mapping) != len(bindings)
            or set(ids) != set(mapping) or set(mapping.values()) != set(by_token)
            or set(ids) != {f'c{i:02d}' for i in range(1,len(ids)+1)}):
        raise Error('EVALUATION_MEMBER_COVERAGE_INVALID')
    with db.begin_nested():
        row = _host(db, run_id, attempt_id)
        if budget.FIELD in row['metrics']:
            raise Error('EVALUATION_ALREADY_RECORDED')
        if (reference['evaluation_day'] != row['operational_day'].isoformat()
                or stamp(reference['evaluation_cutoff']) < _stamp(db, row['started_at'])):
            raise Error('EVALUATION_REFERENCE_HOST_MISMATCH')
        origins, cache = {}, {}
        current_states = _members(db, by_token)
        source_ids = {b.source_run_id for b in bindings}
        source_rows = {r['run_id']:r for r in db.execute(select(runs).where(
            runs.c.run_id.in_(source_ids))).mappings()}
        for token, binding in sorted(by_token.items()):
            s = binding.state
            if (not isinstance(binding.source_run_id, UUID) or not isinstance(token, str) or not token
                    or not isinstance(s, MemberState) or not hash_ok(binding.evidence_sha256)
                    or s.stage != 'RANKING' or s.status != 'PENDING' or s.reason != 'SHORTLISTED'
                    or not eligible_for_review(s, now) or current_states[token] != (binding.source_run_id,s)):
                raise Error('EVALUATION_MEMBER_NOT_READY')
            source_row = source_rows.get(binding.source_run_id)
            if source_row is None or not verified_member_scope(source_row):
                raise Error('EVALUATION_SOURCE_UNVERIFIED')
            counts, old_extra = _chain(db, token, binding.source_run_id, s.first_seen_at, s.expires_at,
                s.evaluation_id, config.model, config.reserve_model, now, cache=cache)
            # Never grant a new budget to an already attempted member.
            extra = extra_attempts if old_extra is None else old_extra
            origins[token] = _origin(binding, counts, extra)
        available = budget.quota(db, config, now, size)
        model = config.model
        if available[model] == 'RPD' or not _can_add(origins, [], model, config):
            model = config.reserve_model
        if available[model] is not None or not _can_add(origins, [], model, config):
            raise Error('EVALUATION_BUDGET_EXHAUSTED')
        marker = dict(version=budget.LEDGER_VERSION, continuation_version=VERSION,
            evaluation_id=str(run_id), mode='SHADOW', status='REQUEST_RESERVED', request_id=uuid4().hex,
            evaluation_authorized=False, delivery_authorized=False, fallback_authorized=False,
            access_policy=policy.POLICY_VERSION, primary_model=config.model, reserve_model=config.reserve_model,
            model=model, attempts=[_reservation(model, now, size)], requested_at=now.isoformat(),
            input_sha256=digest(request), candidate_set_sha256=digest(mapping), candidate_ids=dict(mapping),
            reference=deepcopy(reference), origins=origins, prompt_version=PROMPT_VERSION, schema_version=SCHEMA_VERSION,
            max_candidates=config.max_candidates, max_per_run=config.max_per_run, timeout_seconds=config.timeout_seconds,
            input_byte_limit=config.input_byte_limit, output_token_limit=None,
            quota_limits=dict(rpd=config.rpd, rpm=config.rpm, tpm=config.tpm), usage_status='UNKNOWN',
            decision=None, reason=None, fallback_ids=[])
        for token,binding in sorted(by_token.items()):
            _advance(db, binding.source_run_id, token, binding.state, 'RESERVE', now,
                     evaluation_id=run_id, predecessor_id=binding.state.evaluation_id)
        _save(db, row, marker, now)
        return deepcopy(marker)


def _reserved(db, run_id, attempt_id, expected):
    row = _host(db, run_id, attempt_id)
    marker = row['metrics'].get(budget.FIELD)
    if (not isinstance(marker, dict) or marker != expected or marker.get('continuation_version') != VERSION
            or marker.get('evaluation_id') != str(run_id) or marker.get('status') != 'REQUEST_RESERVED'
            or marker['attempts'][-1]['status'] != 'RESERVED'):
        raise Error('EVALUATION_RESERVATION_CHANGED')
    states = {}
    current_states = _members(db, marker['origins'])
    for token,origin in sorted(marker['origins'].items()):
        source = UUID(origin['source_run_id'])
        current_source, state = current_states[token]
        if current_source != source:
            raise Error('EVALUATION_MEMBER_OWNERSHIP_CHANGED')
        if (state.status != 'RESERVED' or state.evaluation_id != run_id
                or state.revision != origin['member_revision']+1
                or state.first_seen_at.isoformat() != origin['first_seen_at']
                or state.expires_at.isoformat() != origin['expires_at']):
            raise Error('EVALUATION_MEMBER_OWNERSHIP_CHANGED')
        states[token] = (source, state)
    return row, marker, states


def _finish(db, row, marker, states, completed, outcome, now, *, stopped=None, fallback_ids=()):
    final = dict(marker, **outcome, attempts=marker['attempts'][:-1]+[completed], finished_at=now.isoformat())
    if stopped:
        final['access_retry_stopped_reason'] = stopped
    # The provider outcome remains FAILED; mathematical decisions are not AI replies.
    if fallback_ids and final['status'] == 'FAILED':
        if len(set(fallback_ids)) != len(fallback_ids) or not set(fallback_ids).issubset(marker['candidate_ids']):
            raise Error('FALLBACK_CANDIDATES_INVALID')
        final['fallback_ids'] = list(fallback_ids)
    fallback_tokens = {marker['candidate_ids'][cid] for cid in final.get('fallback_ids', ())}
    for token,(source,state) in states.items():
        event = ('DECIDED' if final['status'] == 'VALID' else
                 'MATH_DECIDED' if token in fallback_tokens else 'RANKING_FAILED')
        kwargs = {'reason': final['reason']} if event == 'RANKING_FAILED' else {}
        _advance(db, source, token, state, event, now, evaluation_id=row['run_id'], **kwargs)
    _save(db, row, final, now)
    return deepcopy(final)


def complete_reply(db, run_id, attempt_id, expected, reply, request, reference, config,
                   finished_at, now, *, latency_seconds, retry=False, fallback_ids=()):
    """Assess through the existing Validator, then atomically persist outcome.

    For a same-request retry, pass revalidated identical evidence after the
    existing backoff. No sleep, dispatch or auto-commit here.
    """
    from . import reranker as llm
    size = _request_contract(request, config)
    if size != expected['attempts'][-1]['input_bytes']:
        raise Error('EVALUATION_REQUEST_CHANGED')
    if digest(request) != expected['input_sha256']:
        raise Error('EVALUATION_REQUEST_CHANGED')
    outcome = llm.assess(reply, request, config)
    return _complete(db, run_id, attempt_id, expected, outcome, request, reference,
                     config, finished_at, now, latency_seconds=latency_seconds, retry=retry,
                     fallback_ids=fallback_ids)


def _complete(db, run_id, attempt_id, expected, outcome, request, reference, config,
              finished_at, now, *, latency_seconds, retry=False, fallback_ids=()):
    _require_write(db)
    now, finished_at = stamp(now), stamp(finished_at)
    with db.begin_nested():
        row, marker, states = _reserved(db, run_id, attempt_id, expected)
        if (digest(request) != marker['input_sha256'] or config.model != marker['primary_model']
                or config.reserve_model != marker['reserve_model'] or config.max_candidates != marker['max_candidates']
                or config.max_per_run != marker['max_per_run'] or config.timeout_seconds != marker['timeout_seconds']
                or config.input_byte_limit != marker['input_byte_limit']
                or marker['quota_limits'] != dict(rpd=config.rpd,rpm=config.rpm,tpm=config.tpm)):
            raise Error('EVALUATION_REQUEST_CHANGED')
        last = marker['attempts'][-1]
        if not stamp(last['requested_at']) <= finished_at <= now:
            raise Error('EVALUATION_ATTEMPT_TIME_INVALID')
        outcome = deepcopy(outcome)
        if (outcome['status'] not in ('VALID','FAILED') or
                (outcome['status'] == 'VALID') != (outcome['reason'] is None and outcome['decision'] is not None)):
            raise Error('EVALUATION_OUTCOME_INVALID')
        # Same per-request timeout as legacy; not a new job time budget.
        if type(latency_seconds) not in (int,float) or not math.isfinite(latency_seconds) or latency_seconds < 0:
            raise Error('EVALUATION_ATTEMPT_TIME_INVALID')
        if latency_seconds > config.timeout_seconds:
            outcome.update(status='FAILED', reason='TIMEOUT', decision=None)
        completed = dict(last, status=outcome['reason'] or 'OK', finished_at=finished_at.isoformat(),
                         usage_status=outcome['usage_status'], usage=outcome['usage'], latency_seconds=round(latency_seconds,6))
        attempts = marker['attempts'][:-1]+[completed]
        evidence_ok = True
        try:
            require_same_frozen(marker['reference'], reference, now)
        except Error:
            evidence_ok = False
        if outcome['status'] == 'VALID' and not evidence_ok:
            outcome.update(status='FAILED', reason='INPUT_CHANGED_AFTER_REQUEST', decision=None)
        if retry and outcome['status'] == 'FAILED' and evidence_ok:
            current = last['model']
            n = sum(a['model'] == current for a in attempts)
            target = policy.next_model(current, config.model, config.reserve_model, outcome['reason'], n)
            # Unknown external outcomes are only retried under the existing
            # within-request access policy. Across evaluations they are final.
            if target and any(now <= s.expires_at for _,s in states.values()):
                available = budget.quota(db, config, now, last['input_bytes'],
                    pending_completion=(marker['request_id'], completed))
                if target == config.model and (available[target] == 'RPD' or not _can_add(marker['origins'], attempts, target, config)):
                    target = config.reserve_model
                if (available[target] is None and _can_add(marker['origins'], attempts, target, config)
                        and policy.valid_attempt_order([a['model'] for a in attempts]+[target], config.model, config.reserve_model)):
                    if target == current and now < finished_at+timedelta(seconds=policy.retry_delay(outcome['reason'], n)):
                        raise Error('EVALUATION_BACKOFF_NOT_ELAPSED')
                    updated = dict(marker, model=target, attempts=attempts+[_reservation(target, now, last['input_bytes'])])
                    _save(db, row, updated, now)
                    return deepcopy(updated)
        return _finish(db, row, marker, states, completed, outcome, now,
                       stopped='RETRY_NOT_RESERVED' if retry and outcome['status']=='FAILED' else None,
                       fallback_ids=fallback_ids if evidence_ok else ())


def finish_math(db, row, bindings, result, now):
    """Record a verified math result without fabricating a provider reservation."""
    _require_write(db)
    if budget.FIELD in row['metrics'] or result['status'] != 'SKIPPED_PROVIDER':
        raise Error('EVALUATION_ALREADY_RECORDED')
    with db.begin_nested():
        for binding in bindings:
            if not eligible_for_review(binding.state, now):
                raise Error('EVALUATION_MEMBER_NOT_READY')
            _advance(db, binding.source_run_id, binding.token, binding.state,
                     'MATH_DECIDED', now, evaluation_id=row['run_id'])
        _save(db, row, result, now)


def mark_unknown(db, run_id, attempt_id, expected, now, *, stopped_owner_confirmed=False):
    """Explicit stopped-owner reconciliation only; never a replay path."""
    if stopped_owner_confirmed is not True:
        raise Error('STOPPED_OWNER_REQUIRED')
    _require_write(db)
    now = stamp(now)
    with db.begin_nested():
        row, marker, states = _reserved(db, run_id, attempt_id, expected)
        last = marker['attempts'][-1]
        if now < stamp(last['requested_at']):
            raise Error('EVALUATION_ATTEMPT_TIME_INVALID')
        usage = dict(input_tokens=None, output_tokens=None)
        completed = dict(last, status='TRANSPORT_UNKNOWN', finished_at=now.isoformat(), usage_status='UNKNOWN', usage=usage)
        outcome = dict(status='FAILED', reason='REQUEST_OUTCOME_UNKNOWN', decision=None, usage_status='UNKNOWN', usage=usage)
        return _finish(db, row, marker, states, completed, outcome, now)
