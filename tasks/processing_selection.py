"""Bounded selectors; no scientific processing or external calls."""
from sqlalchemy import select
from core.models import RawListing
from core.operational_models import cycle_members


def pending_tokens(db, *, run_id=None, exclude=(), limit=30, exclude_open_opportunities=False):
    if type(limit) is not int or limit < 1:
        raise ValueError('INVALID_BATCH_LIMIT')
    stmt = select(RawListing.token).where(RawListing.is_processed == 0)
    if run_id is not None:
        stmt = stmt.join(cycle_members, cycle_members.c.token == RawListing.token).where(
            cycle_members.c.run_id == run_id)
    if exclude:
        stmt = stmt.where(RawListing.token.not_in(tuple(exclude)))
    if exclude_open_opportunities:
        # Unexpired continuation members require a health-evidenced recovery,
        # not generic backlog processing that would lose their provenance.
        from datetime import datetime, timezone
        from opportunities.continuation_members import M
        from opportunities.continuation_state import OPEN
        protected = select(M.c.token).where(
            M.c.token == RawListing.token,
            ((M.c.opportunity_status.in_(tuple(sorted(OPEN))) &
              (M.c.opportunity_expires_at >= datetime.now(timezone.utc))) |
             (M.c.opportunity_status == 'RESERVED'))).exists()
        stmt = stmt.where(~protected)
    return list(db.execute(stmt.order_by(RawListing.crawled_at, RawListing.token).limit(limit)).scalars())


def process_selected(db, processor, *, run_id, batch_size, max_batches, metrics=None, verify=None, pause=None, exclude=(), exclude_open_opportunities=False):
    """Try each selected token once per pass; a poison row cannot monopolize it."""
    if type(max_batches) is not int or not 0 <= max_batches <= 1000:
        raise ValueError('INVALID_BATCH_BUDGET')
    seen, finalized = set(exclude), 0
    for _ in range(max_batches):
        if verify:
            verify()
        tokens = pending_tokens(db, run_id=run_id, exclude=seen, limit=batch_size,
                                exclude_open_opportunities=exclude_open_opportunities)
        if not tokens:
            break
        seen.update(tokens)
        finalized += processor(db, batch_size=batch_size, metrics=metrics, tokens=tokens)
        if pause:
            pause()
    return finalized, seen


def verify_backlog_owner(db, context):
    """The canonical run is final; only its unchanged owner may drain backlog."""
    from core.operational_models import cycle_runs
    from tasks.cycle_tracking import OwnershipLost, _bounded, _validate_run_row
    _bounded(db)
    row = db.execute(select(cycle_runs).where(
        cycle_runs.c.run_id == context.run_id,
        cycle_runs.c.attempt_id == context.attempt_id)).mappings().one_or_none()
    if (row is None or row['finished_at'] is None
            or _validate_run_row(db, row) != context.scheduled_slot
            or row['evaluation_status'] != 'BLOCKED'):
        db.rollback()
        raise OwnershipLost('BACKLOG_OWNER_LOST')
    db.rollback()
