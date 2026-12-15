"""One quota reader for legacy and mixed-source Shadow evaluations.

Reads only worker_cycle_runs.metrics.llm_reranking. Caller serializes writers
using the existing advisory lock (or SQLite BEGIN IMMEDIATE). No network.
"""
from datetime import datetime, timedelta, timezone, time as clock_time
from zoneinfo import ZoneInfo
from sqlalchemy import select, func, text
from core.operational_models import cycle_runs as runs
from .provider_policy import (MAX_ATTEMPTS, POLICY_VERSION, LEGACY_POLICY_VERSION,
                              valid_attempt_order)

FIELD = 'llm_reranking'
LEDGER_VERSION = 'reranking-shadow-v2'
BUDGET_LOCK = 730046
MAX_DAY_ROWS = 128
PACIFIC = ZoneInfo('America/Los_Angeles')


class QuotaUnavailable(RuntimeError):
    pass


def aware(value):
    value = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
    return value.astimezone(timezone.utc)


def begin_write(db):
    """Fresh short transaction; never call with uncommitted evidence to keep."""
    db.rollback()
    dialect = db.get_bind().dialect.name
    if dialect == 'sqlite':
        db.execute(text('BEGIN IMMEDIATE'))
    elif dialect == 'postgresql':
        db.execute(text("SET LOCAL lock_timeout = '2s'"))
        db.execute(text("SET LOCAL statement_timeout = '10s'"))
        db.execute(text('SELECT pg_advisory_xact_lock(:namespace, 0)'), {'namespace': BUDGET_LOCK})
    else:
        raise QuotaUnavailable('DIALECT_UNSUPPORTED')


def quota(db, config, now, size, *, pending_completion=None):
    """Same conservative RPD/RPM/input-TPM accounting for every evaluation.

    Include recently updated rows as well as the old start-time horizon: an
    evaluation can belong to a long-running host cycle and cross a quota day.
    Unknown reservations are charged. Actual external use is not visible.
    """
    now = aware(now)
    if type(size) is not int or not 1 <= size <= 120000:
        raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
    midnight = datetime.combine(now.astimezone(PACIFIC).date(), clock_time.min,
                                tzinfo=PACIFIC).astimezone(timezone.utc)
    minute = now-timedelta(seconds=60)
    horizon = min(midnight, minute)
    metrics = runs.c.metrics
    dialect = db.get_bind().dialect.name
    if dialect == 'postgresql':
        root_kind, kind = func.jsonb_typeof(metrics), func.jsonb_typeof(metrics[FIELD])
    elif dialect == 'sqlite':
        root_kind, kind = func.json_type(metrics), func.json_type(metrics, '$.' + FIELD)
    else:
        raise QuotaUnavailable('DIALECT_UNSUPPORTED')
    records = db.execute(select(root_kind, kind, metrics[FIELD].as_json()).where(
        (runs.c.started_at >= horizon-timedelta(minutes=180)) |
        (runs.c.updated_at >= horizon)).limit(MAX_DAY_ROWS+1)).all()
    if len(records) > MAX_DAY_ROWS:
        raise QuotaUnavailable('QUOTA_SCAN_LIMIT')
    counts = {model: dict(day=0, minute=0, bytes=0, daily_block=False,
                          minute_block=False, token_block=False)
              for model in (config.model, config.reserve_model)}
    replaced = 0
    for root, kind, value in records:
        if root != 'object':
            raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
        if kind is None and value is None:
            continue
        if (kind != 'object' or not isinstance(value, dict) or value.get('version') != LEDGER_VERSION
                or type(value.get('attempts')) is not list or len(value['attempts']) > MAX_ATTEMPTS):
            raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
        status = value.get('status')
        if (status not in ('VALID', 'FAILED', 'REQUEST_RESERVED', 'SKIPPED_EMPTY', 'SKIPPED_LIMIT', 'SKIPPED_PROVIDER')
                or bool(value['attempts']) == status.startswith('SKIPPED')):
            raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
        models = [a.get('model') if isinstance(a, dict) else None for a in value['attempts']]
        policy = value.get('access_policy')
        if policy is None:
            if (len(models) > 2 or any(not isinstance(model, str) or model not in counts for model in models)
                    or len(set(models)) != len(models)):
                raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
        elif policy in (LEGACY_POLICY_VERSION, POLICY_VERSION):
            primary, reserve = value.get('primary_model'), value.get('reserve_model')
            if (not isinstance(primary, str) or not isinstance(reserve, str)
                    or primary == reserve or primary not in counts or reserve not in counts
                    or (models and not valid_attempt_order(models, primary, reserve, policy=policy))):
                raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
        else:
            raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
        for index, attempt in enumerate(value['attempts']):
            if pending_completion is not None and value.get('request_id') == pending_completion[0] and index == len(models)-1:
                replacement = pending_completion[1]
                if (not isinstance(attempt, dict) or attempt.get('status') != 'RESERVED'
                        or any(attempt.get(k) != replacement.get(k) for k in ('model','requested_at','input_bytes'))):
                    raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
                attempt = replacement
                replaced += 1
            if not isinstance(attempt, dict):
                raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
            model, bound = attempt.get('model'), attempt.get('input_bytes')
            if model not in counts or type(bound) is not int or not 1 <= bound <= 120000:
                raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
            if index < len(models)-1 and attempt.get('status') in ('RESERVED','OK'):
                raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
            try:
                stamp = aware(attempt['requested_at'])
                finish = aware(attempt.get('finished_at', attempt['requested_at']))
            except (KeyError, ValueError, TypeError):
                raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED') from None
            if not stamp <= finish <= now:
                raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
            counter = counts[model]
            if stamp >= midnight:
                counter['day'] += 1
            if stamp >= minute:
                counter['minute'] += 1
                usage_data = attempt.get('usage', {})
                if not isinstance(usage_data, dict):
                    raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
                usage = usage_data.get('input_tokens')
                counter['bytes'] += max(bound, usage if type(usage) is int and usage >= 0 else 0)
            if attempt.get('status') == 'REQUEST_DAILY_QUOTA' and finish >= midnight:
                counter['daily_block'] = True
            if attempt.get('status') == 'REQUEST_MINUTE_QUOTA' and finish >= minute:
                counter['minute_block'] = True
            if attempt.get('status') == 'TOKEN_QUOTA_EXCEEDED' and finish >= minute:
                counter['token_block'] = True
    if pending_completion is not None and replaced != 1:
        raise QuotaUnavailable('QUOTA_LEDGER_UNVERIFIED')
    return {model: ('RPD' if c['daily_block'] or c['day'] >= config.rpd else
                    'RPM' if c['minute_block'] or c['minute'] >= config.rpm else
                    'TPM' if c['token_block'] or c['bytes']+size > config.tpm else None)
            for model, c in counts.items()}
