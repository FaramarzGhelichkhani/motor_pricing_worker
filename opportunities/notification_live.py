"""Explicit live notification boundary; no scientific writes or direct replay.

The same serial Worker owns all calls. Outbox transactions never span HTTP.
Shadow evaluation status is intentionally unchanged; only a newly sealed
valid result authorizes notification, not any historical Shadow result.
"""
from datetime import datetime, timedelta, timezone
import os
from types import SimpleNamespace

from sqlalchemy import select, exists
from core.operational_models import cycle_runs as runs, verified_member_scope
from core.crawl_schedule import JOB_NAME
from .bale import BaleClient
from .notification_render import TEHRAN, aware, delivery_tokens, math_only
from .notification_reports import critical_text, expected_slots
from .notification_shadow import read_day_runs, _db_stamp
from .notification_outbox import Outbox, outbox, ACTIVE, OutboxUnavailable, ReservationUnconfirmed
from .continuation_reference import digest

# Operational defaults for review; do not extend immutable opportunity expiry.
CLOSING_GRACE = timedelta(minutes=90)
REPORT_TTL = timedelta(hours=24)
CRITICAL_TTL = timedelta(hours=3)
MAX_DISPATCH = 6  # shared bound across all recent days in one serial tick
VERSION = 'mixed-bale-v1'


def enabled(name, default='false'):
    return os.getenv(name, default).strip().lower() in ('true','1','yes')


def requested(typ=None):
    opportunity = (enabled('OPPORTUNITY_ENABLED') and enabled('OPPORTUNITY_SEND_ENABLED')
                   and not enabled('OPPORTUNITY_SHADOW_MODE','true'))
    report = enabled('DAILY_REPORT_ENABLED') and enabled('DAILY_REPORT_SEND_ENABLED')
    critical = (enabled('DIVAR_HEALTH_MONITORING_ENABLED') and enabled('DIVAR_HEALTH_ALERT_ENABLED')
                and enabled('DIVAR_HEALTH_ALERT_SEND_ENABLED'))
    flags = {'OPPORTUNITY':opportunity,'DAILY_REPORT':report,'EXTRACTION_CRITICAL':critical}
    return any(flags.values()) if typ is None else flags.get(typ,False)


def send_enabled(typ=None):
    return enabled('BALE_ENABLED') and requested(typ)


def destination():
    value = os.getenv('BALE_CHAT_ID','').strip()
    if not value or not value.removeprefix('-').isascii() or not value.removeprefix('-').isdigit():
        raise OutboxUnavailable('DESTINATION_INVALID')
    return value


def delivery_intent(context):
    if not send_enabled('OPPORTUNITY') or not context.valid or context.trigger_type!='SCHEDULED':
        return None
    try:
        return dict(version=VERSION,destination=destination(),attempt_id=str(context.attempt_id))
    except OutboxUnavailable:
        return None


def _scalar(value):
    from .enrichment import _scalar as scalar
    value = scalar(value)
    # A subset SQL frame can infer an integer column rather than float+NULL.
    return int(value) if type(value) is float and value.is_integer() else value


def snapshot_proofs(snapshot, tokens):
    wanted = set(tokens)
    result = {}
    for row in snapshot.frame.itertuples(index=False,name=None):
        data = dict(zip(snapshot.frame.columns,row))
        token = data['token']
        if token in wanted:
            result[token] = digest(dict(canonical={k:_scalar(v) for k,v in data.items()},
                extras={k:_scalar(v) for k,v in snapshot.extras[token].items()},
                health=snapshot.health[token],source=snapshot.origins[token],
                first_seen=snapshot.states[token].first_seen_at.isoformat()))
    if set(result)!=wanted:
        raise OutboxUnavailable('DELIVERY_INPUT_UNVERIFIED')
    return result


def seal_delivery(final, context, snapshot):
    """Seal only a new verified AI result or mathematical fallback."""
    intent = delivery_intent(context)
    if intent is None or final.get('delivery_intent')!=intent:
        return
    tokens = delivery_tokens(final)
    if not tokens:
        return
    proofs = snapshot_proofs(snapshot,tokens)
    final['delivery_ready'] = dict(version=VERSION,proofs=proofs,
        result_sha256=digest(dict(result=final,proofs=proofs)))


def sealed_result(row, dest):
    """Validate persisted permission, owner and immutable prepared result."""
    try:
        from . import continuation_ledger as ledger, continuation_cohort as cohort
        m = row['metrics']
        final, report = m['llm_reranking'],m[cohort.FIELD]
        ready = final['delivery_ready']
        tokens = delivery_tokens(final)
        return (row['trigger_type']=='SCHEDULED' and verified_member_scope(row)
                and row['evaluation_status']=='BLOCKED'
                and m['continuation_recovery']['status']=='COMPLETE'
                and report['version']==cohort.VERSION and report['status']=='COMPLETE'
                and final['continuation_version']==ledger.VERSION and bool(tokens)
                and final['evaluation_id']==str(row['run_id'])
                and final['delivery_intent']==dict(version=VERSION,destination=dest,attempt_id=str(row['attempt_id']))
                and ready['version']==VERSION and 1<=len(tokens)<=30 and len(set(tokens))==len(tokens)
                and set(ready['proofs'])==set(tokens)
                and set(final['candidate_ids'].values())==set(final['origins'])
                and (not math_only(final) or final.get('decision') is None)
                and set(tokens).issubset({c['token'] for c in report['shortlist']})
                and final['preparation_sha256']==digest(report)
                and ready['result_sha256']==digest(dict(result={k:v for k,v in final.items() if k!='delivery_ready'},
                                                      proofs=ready['proofs'])))
    except (KeyError,TypeError,ValueError,AttributeError):
        return False


def verify_run(db, context, day, now, *, tokens=None):
    """Under day lock: validate final result and original selected member inputs."""
    from . import continuation_cohort as cohort
    from tasks.cycle_tracking import _validate_run_row
    row = db.execute(select(runs).where(runs.c.run_id==context.run_id,
        runs.c.attempt_id==context.attempt_id).with_for_update()).mappings().one_or_none()
    if (row is None or row['operational_day']!=day or not sealed_result(row,destination())
            or not send_enabled('OPPORTUNITY')
            or _db_stamp(row['scheduled_slot'])>now or _db_stamp(row['finished_at'])>now):
        raise OutboxUnavailable('MIXED_LIVE_AUTHORIZATION_REQUIRED')
    _validate_run_row(db,row)
    final = row['metrics']['llm_reranking']
    report = row['metrics'][cohort.FIELD]
    eligible = set(delivery_tokens(final))
    selected = tuple(sorted(eligible if tokens is None else tokens))
    if not selected or len(set(selected))!=len(selected) or not set(selected).issubset(eligible):
        raise OutboxUnavailable('DELIVERY_INPUT_UNVERIFIED')
    snapshot = cohort.load_snapshot(db,row,(),aware(report['observation_cutoff']),
                                     lock=True,exact_tokens=selected)
    if snapshot.stopped or set(snapshot.states)!=set(selected):
        raise OutboxUnavailable('DELIVERY_INPUT_UNVERIFIED')
    for token in selected:
        state,origin = snapshot.states[token],final['origins'][token]
        if (state.status!='DECIDED' or state.evaluation_id!=row['run_id']
                or state.revision!=origin['member_revision']+(1 if final['status']=='SKIPPED_PROVIDER' else 2)
                or (math_only(final) and state.reason!='MATH_FALLBACK')
                or snapshot.origins[token]!=origin['source_run_id']
                or state.first_seen_at.isoformat()!=origin['first_seen_at']
                or state.expires_at.isoformat()!=origin['expires_at']
                or (tokens is not None and not state.first_seen_at<=now<=state.expires_at)):
            raise OutboxUnavailable('DELIVERY_MEMBER_CHANGED')
    observed = snapshot_proofs(snapshot,selected)
    if observed!={t:final['delivery_ready']['proofs'][t] for t in selected}:
        raise OutboxUnavailable('DELIVERY_INPUT_CHANGED')
    result = dict(row)
    result['scheduled_slot'] = _db_stamp(row['scheduled_slot'])
    return result


def verify_part(db, part, now):
    from .continuation_state import ContinuationUnavailable
    from .enrichment import EnrichmentUnavailable
    from tasks.cycle_tracking import TrackingAbort
    attempt = db.execute(select(runs.c.attempt_id).where(runs.c.run_id==part['run_id'])).scalar_one_or_none()
    if attempt is None:
        return False
    try:
        verify_run(db,SimpleNamespace(run_id=part['run_id'],attempt_id=attempt),
                   part['operational_day'],now,tokens=part['candidate_tokens'])
        return True
    except (OutboxUnavailable,ContinuationUnavailable,EnrichmentUnavailable,TrackingAbort,ValueError,KeyError,TypeError,AttributeError):
        return False


def _transport(box, days):
    """Verify group only when a due message exists; no transaction during HTTP."""
    if not days:
        return None
    now = box.now()
    rows = box.db.execute(select(outbox.c.event_type).where(
        outbox.c.operational_day.in_(days),outbox.c.destination_key==box.destination,
        outbox.c.status.in_(ACTIVE),outbox.c.next_attempt_at<=now,
        outbox.c.expires_at>=now).limit(384)).scalars().all()
    box.db.rollback()
    if not any(send_enabled(t) for t in rows):
        return None
    try:
        client = BaleClient(os.getenv('BALE_BOT_TOKEN',''))
    except ValueError:
        print('BALE: transport configuration invalid; no send',flush=True)
        return None
    if not client.verify_group(box.destination):
        print('BALE: group verification unavailable; no send',flush=True)
        return None
    return client.send_message


def _drain(box, day, transport, *, limit=MAX_DISPATCH, critical_only=False):
    if transport is None or limit<=0:
        return 0
    used = 0
    def gate(typ):
        if not send_enabled(typ) or (critical_only and typ not in (None,'EXTRACTION_CRITICAL')):
            return False
        return typ!='OPPORTUNITY' or box.now()<expected_slots(day)['00:00']+CLOSING_GRACE
    for _ in range(limit):
        result = box.dispatch_one(day,transport,enabled=gate,verify_opportunity=verify_part,
                                  cancel_unverified=True)
        if result is None:
            break
        used += 1
        if result in ('AUTHORIZATION_REQUIRED','STALE_ATTEMPT'):
            break
    return used


def _unreserved_runs(day):
    # Shared predicate for reservation and closing. No full metrics transfer.
    reserved = exists(select(outbox.c.id).where(outbox.c.operational_day==day,
        outbox.c.event_type=='OPPORTUNITY',outbox.c.run_id==runs.c.run_id))
    closed = exists(select(outbox.c.id).where(outbox.c.operational_day==day,
        outbox.c.event_type=='DAY_CLOSED'))
    return select(runs.c.run_id,runs.c.attempt_id).where(
        runs.c.operational_day==day,runs.c.job_name==JOB_NAME,runs.c.trigger_type=='SCHEDULED',
        runs.c.metrics['llm_reranking']['delivery_ready']['version'].as_string()==VERSION,
        ~reserved,~closed)


def _reserve_day(box, day):
    if not send_enabled('OPPORTUNITY'):
        return
    ids = box.db.execute(_unreserved_runs(day).order_by(runs.c.scheduled_slot).limit(9)).all()
    box.db.rollback()
    if len(ids)>8:
        raise OutboxUnavailable('DAY_RUN_LIMIT')
    for run_id,attempt_id in ids:
        ctx = SimpleNamespace(run_id=run_id,attempt_id=attempt_id,valid=True)
        try:
            box.reserve(day,ctx,verify_live=verify_run,mixed=True)
        except ReservationUnconfirmed:
            raise  # no network this tick on ambiguous reservation commit
        except Exception:
            # The verifier/INSERT failed before commit. Rollback must succeed
            # before allowing other independent reservations or reports.
            box.db.rollback()
            print('BALE: opportunity reservation unavailable',flush=True)

def _close_previous(box, day):
    if not (requested('DAILY_REPORT') or requested('OPPORTUNITY')):
        return
    if box.db.execute(select(outbox.c.id).where(outbox.c.operational_day==day,
            outbox.c.event_type=='DAY_CLOSED').limit(1)).first():
        box.db.rollback()
        return
    box.db.rollback()
    closing = expected_slots(day)['00:00']
    deadline = closing+CLOSING_GRACE
    # Before the deadline, let due or explicitly retryable live opportunities
    # finish. After it, closure is definitive, even on an all-missed day.
    pending = box.db.execute(select(outbox.c.id).where(outbox.c.operational_day==day,
        outbox.c.event_type=='OPPORTUNITY',outbox.c.status.in_(ACTIVE),
        outbox.c.expires_at>=box.now()).limit(1)).first()
    box.db.rollback()
    if pending and box.now()<deadline and send_enabled('OPPORTUNITY'):
        return
    prior = day-timedelta(days=1)
    closed_at = box.db.execute(select(outbox.c.created_at).where(outbox.c.operational_day==prior,
        outbox.c.event_type=='DAY_CLOSED',outbox.c.destination_key==box.destination)).scalar_one_or_none()
    late = None
    if closed_at is not None:
        late = sum(row['finished_at'] is not None and _db_stamp(row['finished_at'])>_db_stamp(closed_at)
                   for row in read_day_runs(box.db,prior))
    box.db.rollback()
    def may_close(db,d,now):
        if d != day or not (requested('DAILY_REPORT') or requested('OPPORTUNITY')):
            return False
        # Under the day lock: a failed reservation must not masquerade as
        # an empty Outbox. Retry on the next serial tick until the deadline.
        if now < deadline and send_enabled('OPPORTUNITY'):
            if db.execute(_unreserved_runs(d).limit(1)).first():
                print('DAILY REPORT: waiting for opportunity reservation',flush=True)
                return False
        return True
    box.close_day(day,deadline=deadline,report_ttl=REPORT_TTL,
        report_enabled=requested('DAILY_REPORT'),read_runs=lambda db,d:read_day_runs(db,d,lock=True),
        authorized=may_close,late_previous=late)


def tick(db, *, clock=None):
    """One bounded maintenance pass; current and previous day only for new work."""
    if not requested():
        return
    box = Outbox(db,destination(),clock=clock)
    today = box.now().astimezone(TEHRAN).date()
    yesterday = today-timedelta(days=1)
    days = (today-timedelta(days=2),yesterday,today)
    # Expire stale leases even if no transport is available.
    usable = []
    for day in days:
        try:
            box.maintain(day)
            usable.append(day)
        except Exception:
            box.db.rollback()
            print('BALE: day maintenance unavailable',flush=True)
    # No historical Shadow replay or older day creation.
    for day in usable:
        if day==today or (day==yesterday and box.now()<expected_slots(yesterday)['00:00']+CLOSING_GRACE):
            _reserve_day(box,day)
    transport = _transport(box,usable)
    remaining = MAX_DISPATCH
    for day in usable:
        try:
            remaining -= _drain(box,day,transport,limit=remaining)
        except Exception:
            # An ambiguous claim/send result must stop dispatch for this tick.
            # Durable SENDING is resolved only by lease maintenance, not replay.
            box.db.rollback()
            print('BALE: dispatch outcome unconfirmed',flush=True)
            return
    if yesterday in usable:
        _close_previous(box,yesterday)
        if transport is None:
            transport = _transport(box,(yesterday,))
        _drain(box,yesterday,transport,limit=remaining)


def run_tick():
    if not requested():
        return
    from core.database import SessionLocal
    try:
        with SessionLocal() as db:
            tick(db)
    except Exception:
        print('BALE: notification pass unavailable; durable state retained',flush=True)


def critical(context, assessment, *, checkpoint=False):
    """One alert per operational day and each actual critical cause.

    Early callback runs after crawler rollback; final callback runs after
    canonical close. Only an explicitly enabled critical channel can send.
    """
    if not send_enabled('EXTRACTION_CRITICAL') or not context.valid or context.trigger_type!='SCHEDULED':
        return
    if not isinstance(assessment,dict) or assessment.get('severity')!='CRITICAL':
        return
    from core.database import SessionLocal
    from tasks.cycle_tracking import _validate_run_row
    try:
        slot = aware(context.scheduled_slot).astimezone(TEHRAN)
        causes = set(assessment.get('reason_codes') or []) & {
            'PERSISTENT_LIST_SHAPE_SUSPECTED','HIGH_EXTRACTION_ERRORS_RATE_SUSPECTED',
            'HIGH_PRICE_SOURCE_RATE_SUSPECTED'}
        if not causes:
            return
        from core.crawl_schedule import operational_day
        day = operational_day(slot)
        def authorized(db,d,i,now):
            row = db.execute(select(runs).where(runs.c.run_id==context.run_id,
                runs.c.attempt_id==context.attempt_id).with_for_update()).mappings().one_or_none()
            return bool(row and row['tracking_integrity']=='VALID' and row['trigger_type']=='SCHEDULED'
                and _validate_run_row(db,row)==context.scheduled_slot and row['operational_day']==d
                and ((checkpoint and row['run_status']=='RUNNING' and row['crawl_status']=='RUNNING')
                     or (not checkpoint and row['finished_at'] is not None
                         and row['metrics'].get('health',{}).get('assessment')==assessment))
                and send_enabled('EXTRACTION_CRITICAL'))
        with SessionLocal() as db:
            box = Outbox(db,destination())
            # Stable per-cause identity also avoids duplicate final/early alerts.
            # Suppress the same cause across midnight for six hours.
            for cause in sorted(causes):
                def permit(session,d,i,now):
                    if not authorized(session,d,i,now):
                        return False
                    prior = d-timedelta(days=1)
                    key = f'EXTRACTION_CRITICAL:{prior}:{i}:{box.destination}:1'
                    return session.execute(select(outbox.c.id).where(outbox.c.event_key==key,
                        outbox.c.created_at>=now-timedelta(hours=6))).scalar_one_or_none() is None
                text = critical_text(dict(assessment,reason_codes=[cause]),slot.strftime('%H:%M'))
                box.reserve_critical(day,cause,text,ttl=CRITICAL_TTL,authorized=permit)
            _drain(box,day,_transport(box,(day,)),limit=1,critical_only=True)
    except Exception:
        print('BALE: critical notification unavailable',flush=True)


def record_post_processing(context, stats):
    """Separate optional Run metrics after the ordinary backlog pass."""
    from sqlalchemy import update,func
    from core.database import SessionLocal
    from tasks.cycle_tracking import _bounded,_validate_run_row
    if not context.valid:
        return
    with SessionLocal() as db:
        _bounded(db)
        row = db.execute(select(runs).where(runs.c.run_id==context.run_id,
            runs.c.attempt_id==context.attempt_id).with_for_update()).mappings().one_or_none()
        if (row is None or row['finished_at'] is None or row['tracking_integrity']!='VALID'
                or _validate_run_row(db,row)!=context.scheduled_slot or 'post_processing' in row['metrics']):
            db.rollback()
            return
        # A partial Recovery read failure cannot prove a zero count.
        if stats.get('recovery_status')=='UNAVAILABLE':
            stats = dict(stats,recovery_finalized=None)
        updated = db.execute(update(runs).where(runs.c.run_id==context.run_id,
            runs.c.attempt_id==context.attempt_id).values(metrics=dict(row['metrics'],
                post_processing=stats),updated_at=func.now()))
        if updated.rowcount!=1:
            db.rollback()
            return
        db.commit()


def critical_final(context):
    if not send_enabled('EXTRACTION_CRITICAL') or not context.valid or context.trigger_type!='SCHEDULED':
        return
    from core.database import SessionLocal
    with SessionLocal() as db:
        row = db.execute(select(runs.c.metrics).where(runs.c.run_id==context.run_id,
            runs.c.attempt_id==context.attempt_id,runs.c.finished_at.is_not(None))).scalar_one_or_none()
    if isinstance(row,dict):
        critical(context,row.get('health',{}).get('assessment'))
