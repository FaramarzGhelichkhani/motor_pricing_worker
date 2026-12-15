"""Opt-in continuation contracts. No dispatch, scheduling or scientific changes.

The caller must validate canonical/health/reference evidence and own the write
transaction. State alone never authorizes evaluation or delivery.
"""
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import os
import re
from uuid import UUID
from .provider_policy import ACCESS_FAILURES

DEFAULT_TTL_MINUTES = 1440
# Bound configuration and index horizon; not a new processing time budget.
MAX_TTL_MINUTES = 7 * 1440
STAGES = ('PROCESSING', 'ENRICHMENT', 'DETECTOR', 'RANKING')
OPEN = frozenset({'PENDING', 'RETRY_WAIT'})
FINAL = frozenset({'INELIGIBLE', 'NOT_SHORTLISTED', 'DECIDED', 'NOT_SELECTED',
                   'EXPIRED', 'BLOCKED', 'OUTCOME_UNKNOWN'})
STATUSES = OPEN | FINAL | {'RESERVED'}
# Only explicit business decisions. Missing, inconsistent, or ambiguous
# scientific evidence must never be reported as a negative business decision.
REJECT_REASONS = frozenset({'WATCHLIST_NO_MATCH', 'EXPLICIT_NONTRANSFERABLE',
                            'SWAP_ONLY_EXPLICIT', 'ECONOMIC_FILTER_NOT_MET'})
RETRY_REFERENCE_REASONS = frozenset({'NO_SURFACE', 'PIN_SCOPE_MISSING', 'MODEL_BUDGET_DEFERRED'})
CODE = re.compile(r'[A-Z][A-Z0-9_]{0,95}')


class ContinuationUnavailable(RuntimeError):
    pass


def aware(value):
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ContinuationUnavailable('AWARE_TIME_REQUIRED')
    return value.astimezone(timezone.utc)


def review_ttl_minutes(env=None):
    value = (os.environ if env is None else env).get(
        'OPPORTUNITY_REVIEW_TTL_MINUTES', str(DEFAULT_TTL_MINUTES))
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{1,5}', value):
        raise ContinuationUnavailable('REVIEW_TTL_INVALID')
    minutes = int(value)
    if not 1 <= minutes <= MAX_TTL_MINUTES:
        raise ContinuationUnavailable('REVIEW_TTL_INVALID')
    return minutes


@dataclass(frozen=True)
class MemberState:
    first_seen_at: datetime
    expires_at: datetime
    updated_at: datetime
    stage: str = 'PROCESSING'
    status: str = 'PENDING'
    reason: str = 'NEW_MEMBER'
    revision: int = 0
    evaluation_id: UUID | None = None

    def __post_init__(self):
        first, expiry, updated = map(aware, (self.first_seen_at, self.expires_at, self.updated_at))
        if not first < expiry <= first + timedelta(minutes=MAX_TTL_MINUTES) or updated < first:
            raise ContinuationUnavailable('MEMBER_TIME_INVALID')
        object.__setattr__(self, 'first_seen_at', first)
        object.__setattr__(self, 'expires_at', expiry)
        object.__setattr__(self, 'updated_at', updated)
        if (not isinstance(self.stage, str) or not isinstance(self.status, str)
                or self.stage not in STAGES or self.status not in STATUSES
                or not isinstance(self.reason, str) or not CODE.fullmatch(self.reason)
                or type(self.revision) is not int or self.revision < 0):
            raise ContinuationUnavailable('MEMBER_STATE_INVALID')
        if self.evaluation_id is not None and (not isinstance(self.evaluation_id, UUID) or self.stage != 'RANKING'):
            raise ContinuationUnavailable('EVALUATION_ID_INVALID')
        if self.status in {'RESERVED', 'DECIDED', 'NOT_SELECTED', 'OUTCOME_UNKNOWN'} and self.evaluation_id is None:
            raise ContinuationUnavailable('EVALUATION_ID_REQUIRED')
        if self.status == 'NOT_SHORTLISTED' and self.stage not in ('DETECTOR', 'RANKING'):
            raise ContinuationUnavailable('MEMBER_STATE_INVALID')


def new_member(first_seen_at, now, *, ttl_minutes):
    """Use at first registration only; never initialize legacy rows as pending."""
    first, now = aware(first_seen_at), aware(now)
    if type(ttl_minutes) is not int or not 1 <= ttl_minutes <= MAX_TTL_MINUTES:
        raise ContinuationUnavailable('REVIEW_TTL_INVALID')
    expiry = first + timedelta(minutes=ttl_minutes)
    return MemberState(first, expiry, now, status='EXPIRED' if now > expiry else 'PENDING',
                       reason='REVIEW_EXPIRED' if now > expiry else 'NEW_MEMBER')


def transition(state, event, now, *, reason=None, evaluation_id=None, predecessor_id=None):
    """Pure, monotonic transition. No retry budget or provider authorization.

    RESERVED/decision events must be committed with the future evaluation
    ledger, never independently of it. Final states cannot be reopened.
    """
    now = aware(now)
    if now < state.updated_at or state.status in FINAL:
        raise ContinuationUnavailable('MEMBER_TRANSITION_REFUSED')
    if reason is not None and (not isinstance(reason, str) or not CODE.fullmatch(reason)):
        raise ContinuationUnavailable('MEMBER_REASON_INVALID')
    changes = {}
    if state.status == 'RESERVED':
        if evaluation_id != state.evaluation_id:
            raise ContinuationUnavailable('EVALUATION_OWNER_CHANGED')
        if event == 'OUTCOME_UNKNOWN':
            changes = dict(status='OUTCOME_UNKNOWN', reason='REQUEST_OUTCOME_UNKNOWN')
        elif event == 'RANKING_FAILED' and reason:
            # A finalized unknown transport result is not automatic permission
            # for a successor. Within-batch 3+2 policy is unchanged.
            if reason in ('TRANSPORT_UNKNOWN', 'REQUEST_OUTCOME_UNKNOWN'):
                changes = dict(status='OUTCOME_UNKNOWN', reason=reason)
            elif reason not in ACCESS_FAILURES:
                changes = dict(status='BLOCKED', reason=reason)
            else:
                changes = dict(status='RETRY_WAIT' if now <= state.expires_at else 'EXPIRED',
                               reason=reason if now <= state.expires_at else 'REVIEW_EXPIRED')
        elif event == 'MATH_DECIDED':
            changes = dict(status='DECIDED', reason='MATH_FALLBACK')
        elif event in ('DECIDED', 'NOT_SELECTED'):
            # Keep the valid result terminal even if it arrives after expiry;
            # expiry still prevents its preview/delivery. Never re-rank it.
            changes = dict(status=event, reason='VALID_DECISION')
        else:
            raise ContinuationUnavailable('MEMBER_TRANSITION_REFUSED')
    elif event == 'EXPIRE' or now > state.expires_at:
        if now <= state.expires_at:
            raise ContinuationUnavailable('REVIEW_NOT_EXPIRED')
        changes = dict(status='EXPIRED', reason='REVIEW_EXPIRED')
    elif event == 'RETRY_WAIT' and reason and state.evaluation_id is None:
        changes = dict(status='RETRY_WAIT', reason=reason)
    elif event == 'BLOCKED' and reason:
        changes = dict(status='BLOCKED', reason=reason)
    elif event == 'PROCESSING_OK' and state.stage == 'PROCESSING':
        changes = dict(stage='ENRICHMENT', status='PENDING', reason='PROCESSING_OK')
    elif event == 'PROCESSING_REJECTED' and state.stage == 'PROCESSING' and reason in (
            'LOCAL_REJECTED', 'INVALID_AD', 'QUARANTINE'):
        changes = dict(status='INELIGIBLE', reason=reason)
    elif event == 'ENRICHMENT_OK' and state.stage == 'ENRICHMENT':
        changes = dict(stage='DETECTOR', status='PENDING', reason='ENRICHMENT_OK')
    elif (event == 'DETECTOR_RESULT' and state.stage == 'DETECTOR'
          or event == 'REASSESS_RESULT' and state.stage == 'RANKING'
          and state.status in OPEN and predecessor_id == state.evaluation_id):
        # New evidence at a later evaluation cutoff may reject a prior failed
        # candidate. Preserve its predecessor and all charged attempts.
        if reason == 'SHORTLISTED':
            changes = dict(stage='RANKING', status='PENDING', reason=reason)
        elif reason == 'SHORTLIST_LIMIT':
            changes = dict(status='NOT_SHORTLISTED', reason=reason)
        elif reason in REJECT_REASONS:
            changes = dict(status='INELIGIBLE', reason=reason)
        elif reason in RETRY_REFERENCE_REASONS:
            changes = dict(status='RETRY_WAIT', reason=reason)
        elif reason:
            changes = dict(status='BLOCKED', reason=reason)
    elif (event == 'MATH_DECIDED' and state.stage == 'RANKING'
          and state.status == 'PENDING' and state.reason == 'SHORTLISTED'
          and isinstance(evaluation_id, UUID)):
        changes = dict(status='DECIDED', reason='MATH_FALLBACK', evaluation_id=evaluation_id)
    elif event == 'RESERVE' and state.stage == 'RANKING' and isinstance(evaluation_id, UUID):
        # An explicit successor is required, not a reset of the old request.
        # The ledger must additionally verify known outcome and total budget.
        if predecessor_id != state.evaluation_id or evaluation_id == state.evaluation_id:
            raise ContinuationUnavailable('EVALUATION_PREDECESSOR_INVALID')
        changes = dict(status='RESERVED', reason='REQUEST_RESERVED', evaluation_id=evaluation_id)
    if not changes:
        raise ContinuationUnavailable('MEMBER_TRANSITION_REFUSED')
    return replace(state, **changes, updated_at=now, revision=state.revision + 1)


def eligible_for_review(state, now):
    """Selection hint only. The caller still needs source and scientific gates."""
    now = aware(now)
    return state.status in OPEN and state.first_seen_at <= state.updated_at <= now <= state.expires_at
