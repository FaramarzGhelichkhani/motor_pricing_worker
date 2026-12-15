"""Explicit projection of the additive member columns (draft migration 004).

Do not import these columns into the legacy cycle_members Table: legacy SELECTs
must keep working before migration and with continuation disabled. No commits,
DDL or automatic backfill here; one owning transaction per state transition.
"""
from datetime import timezone
from sqlalchemy import Column, DateTime, Integer, MetaData, String, Table, Uuid, select, update
from .continuation_state import MemberState, OPEN, ContinuationUnavailable, aware, transition, new_member, review_ttl_minutes

# A separate Table (not TableClause) preserves the legacy projection while
# honoring SQLAlchemy's schema_translate_map in isolated PG test schemas.
M = Table('worker_cycle_members', MetaData(schema='public'),
          Column('run_id', Uuid()), Column('token', String),
          Column('first_seen_at', DateTime(timezone=True)),
          Column('processing_status', String),
          Column('opportunity_expires_at', DateTime(timezone=True)),
          Column('opportunity_updated_at', DateTime(timezone=True)),
          Column('opportunity_stage', String), Column('opportunity_status', String),
          Column('opportunity_reason', String), Column('opportunity_revision', Integer),
          Column('opportunity_evaluation_id', Uuid()))
FIELDS = {'expires_at': 'opportunity_expires_at', 'updated_at': 'opportunity_updated_at',
          'stage': 'opportunity_stage', 'status': 'opportunity_status',
          'reason': 'opportunity_reason', 'revision': 'opportunity_revision',
          'evaluation_id': 'opportunity_evaluation_id'}


def values(state):
    """For atomic initial membership insertion or CAS; no backfill helper."""
    return {col: getattr(state, field) for field, col in FIELDS.items()}


def registration_values(first_seen_at, now, *, ttl_minutes=None):
    """Values for the SAME insert transaction as a genuinely new membership.

    No UPDATE/backfill of legacy rows: their historical evaluation state must
    first be reconciled by the future integration.
    """
    ttl = review_ttl_minutes() if ttl_minutes is None else ttl_minutes
    return values(new_member(first_seen_at, now, ttl_minutes=ttl))


def _stamp(db, stamp):
    # SQLite synthetic tests lose timezone offsets; PostgreSQL must be aware.
    if stamp is not None and stamp.tzinfo is None and db.get_bind().dialect.name == 'sqlite':
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp


def read_state(db, row):
    fields = {field: row[col] for field, col in FIELDS.items()}
    if all(value is None for value in fields.values()):
        return None  # pre-migration historical state, not permission to replay
    for name in ('expires_at', 'updated_at'):
        fields[name] = _stamp(db, fields[name])
    return MemberState(_stamp(db, row['first_seen_at']), **fields)


def eligible_members(db, now, *, limit):
    """Bounded due-member metadata only; excludes legacy NULL and final states."""
    now = aware(now)
    if type(limit) is not int or not 1 <= limit <= 20000:
        raise ContinuationUnavailable('MEMBER_SCAN_LIMIT_INVALID')
    stmt = select(M).where(M.c.opportunity_status.in_(tuple(sorted(OPEN))),
                           M.c.first_seen_at <= now, M.c.opportunity_updated_at <= now,
                           M.c.opportunity_expires_at >= now).order_by(
                           M.c.opportunity_expires_at, M.c.token).limit(limit)
    return [(row['run_id'], row['token'], read_state(db, row)) for row in db.execute(stmt).mappings()]


def advance(db, run_id, token, expected, event, now, **kwargs):
    """Non-provider transitions only. Ranking writes belong to the ledger."""
    if event in ('RESERVE', 'RANKING_FAILED', 'OUTCOME_UNKNOWN', 'DECIDED', 'NOT_SELECTED', 'MATH_DECIDED'):
        raise ContinuationUnavailable('EVALUATION_LEDGER_REQUIRED')
    return _advance(db, run_id, token, expected, event, now, **kwargs)


def _advance(db, run_id, token, expected, event, now, **kwargs):
    """CAS on original membership, immutable first-seen/expiry and exact state.

    No auto-commit/retry; caller rolls back on conflict or reconciles ambiguous
    commits. Reservation and result callers MUST also write the same ledger
    transaction.
    """
    if not isinstance(expected, MemberState):
        raise ContinuationUnavailable('MEMBER_STATE_UNINITIALIZED')
    updated = transition(expected, event, now, **kwargs)
    return _persist_state(db, run_id, token, expected, updated)


def _persist_state(db, run_id, token, expected, updated):
    """Persist already validated transitions as one exact original-state CAS."""
    # Match the entire prior state, including NULL evaluation ownership.
    new_values = values(updated)
    del new_values['opportunity_expires_at']  # immutable after registration
    stmt = update(M).where(M.c.run_id == run_id, M.c.token == token,
                           M.c.first_seen_at == expected.first_seen_at,
                           *(M.c[name] == value for name, value in values(expected).items())).values(**new_values)
    if db.execute(stmt).rowcount != 1:
        raise ContinuationUnavailable('MEMBER_STATE_CHANGED')
    return updated
