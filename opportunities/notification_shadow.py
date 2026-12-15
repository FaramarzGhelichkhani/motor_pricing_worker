"""Shadow-only previews in existing operational evidence; no outbox or HTTP."""
from datetime import datetime, timezone
import os

from sqlalchemy import select, update, func
from core.crawl_schedule import JOB_NAME, operational_day
from .notification_render import ranked_cards, opportunity_parts, TTL, TEHRAN, aware, math_only
from .notification_reports import daily_text, critical_text


def _enabled(name, default='false'):
    return os.getenv(name, default).strip().lower() in ('true','1','yes')


def _shadow():
    return _enabled('OPPORTUNITY_SHADOW_MODE','true') and not _enabled('OPPORTUNITY_SEND_ENABLED')


def _db_stamp(value):
    # SQLite test DB stores UTC without tzinfo; production PostgreSQL is aware.
    if isinstance(value,datetime) and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return aware(value)


def opportunity_preview(row, result, *, now=None):
    if (result.get('status')!='VALID' or row['trigger_type']!='SCHEDULED'
            or result.get('mode')!='SHADOW' or result.get('delivery_authorized') is not False):
        return dict(status='SKIPPED', delivery_authorized=False)
    now = aware(now or datetime.now(timezone.utc))
    cards = ranked_cards(row['metrics']['opportunity'],result)
    selected = [c for c in cards if c.first_seen_at <= now <= c.first_seen_at+TTL][:result['max_per_run']]
    slot = _db_stamp(row['scheduled_slot']).astimezone(TEHRAN).strftime('%H:%M')
    parts = opportunity_parts(selected,row['operational_day'],slot,None,result['model'],
                              prompt_version=result.get('prompt_version'))
    return dict(status='READY', mode='SHADOW', delivery_authorized=False,
                ranked_count=len(cards), selected_count=len(selected),
                expiry_or_limit_excluded=len(cards)-len(selected),
                selected_tokens=[c.token for c in selected], payloads=[p.text for p in parts])


def mixed_opportunity_preview(db, row, opportunity, result, *, now):
    """Simulate shared Outbox selection without creating a sendable event.

    Caller owns the current evaluation transaction and global budget lock.
    Older previews lacking exact token evidence cannot be treated as zero.
    """
    from .notification_outbox import select_opportunities, OutboxUnavailable
    from .notification_reports import slot_rows
    if (not _shadow() or (result.get('status') != 'VALID' and not math_only(result))
            or row['trigger_type'] != 'SCHEDULED'
            or result.get('mode') != 'SHADOW'
            or result.get('delivery_authorized') is not False):
        return dict(status='SKIPPED', delivery_authorized=False)
    rows = read_day_runs(db,row['operational_day'])
    slot_rows(row['operational_day'], rows)
    prior = []
    for r in rows:
        if r['run_id'] == row['run_id']:
            continue
        llm = r['metrics'].get('llm_reranking')
        if llm is None:
            continue
        if not isinstance(llm, dict) or llm.get('mode') != 'SHADOW':
            raise OutboxUnavailable('SHADOW_DAY_LEDGER_UNVERIFIED')
        p = llm.get('notification_preview')
        if p is None:
            continue
        if not isinstance(p,dict) or p.get('delivery_authorized') is not False:
            raise OutboxUnavailable('SHADOW_DAY_LEDGER_UNVERIFIED')
        if p.get('status') != 'READY':
            continue
        tokens, count = p.get('selected_tokens'), p.get('selected_count')
        if (type(count) is not int or count < 0 or count > 15
                or (count and not isinstance(tokens,list))
                or (tokens is not None and (not isinstance(tokens,list) or len(tokens) != count))):
            raise OutboxUnavailable('SHADOW_DAY_LEDGER_UNVERIFIED')
        prior.extend(tokens or [])
    cards = ranked_cards(opportunity,result)
    selected, selection = select_opportunities(cards,prior,len(prior),now,
                              max_per_run=result['max_per_run'],max_per_day=30)
    slot = _db_stamp(row['scheduled_slot']).astimezone(TEHRAN).strftime('%H:%M')
    fallback = math_only(result)
    parts = opportunity_parts(selected,row['operational_day'],slot,None,result['model'],
                              prompt_version=result.get('prompt_version'),math_fallback=fallback)
    return dict(status='READY',mode='SHADOW',delivery_authorized=False,
        ranked_count=0 if fallback else len(cards),math_count=len(cards) if fallback else 0,
        selected_count=len(selected),selected_tokens=[c.token for c in selected],
        simulated_day_used=len(prior)+len(selected),selection=selection,
        expiry_or_limit_excluded=len(cards)-len(selected),payloads=[p.text for p in parts])


def read_day_runs(db, day, *, lock=False):
    from core.operational_models import cycle_runs as runs
    stmt = select(runs).where(runs.c.operational_day==day, runs.c.job_name==JOB_NAME,
        runs.c.trigger_type=='SCHEDULED').order_by(runs.c.scheduled_slot).limit(9)
    rows = [dict(r) for r in db.execute(stmt.with_for_update() if lock else stmt).mappings()]
    if len(rows)>8:
        raise ValueError('DAY_RUN_LIMIT')
    for row in rows:
        row['scheduled_slot'] = _db_stamp(row['scheduled_slot'])
    return rows


def record_closing_preview(context):
    """Terminal natural closing Run only. No extra scheduler/job or closure marker."""
    if not _enabled('DAILY_REPORT_ENABLED') or context.trigger_type!='SCHEDULED':
        return 'DISABLED'
    slot = aware(context.scheduled_slot).astimezone(TEHRAN)
    if slot.strftime('%H:%M')!='00:00':
        return 'NOT_CLOSING_SLOT'
    from core.database import SessionLocal
    from core.operational_models import cycle_runs as runs
    from tasks.cycle_tracking import _bounded
    day = operational_day(slot)
    with SessionLocal() as db:
        _bounded(db)
        rows = read_day_runs(db,day,lock=True)
        row = next((r for r in rows if r['run_id']==context.run_id and r['attempt_id']==context.attempt_id),None)
        if not row or row['run_status'] not in ('SUCCESS','PARTIAL','FAILED') or row['finished_at'] is None:
            return 'NOT_TERMINAL'
        if 'daily_report_preview' in row['metrics']:
            return 'ALREADY_RECORDED'
        payloads = daily_text(day,rows,[],shadow=True)
        preview = dict(status='READY',mode='SHADOW',delivery_authorized=False,payloads=payloads)
        changed = db.execute(update(runs).where(runs.c.run_id==context.run_id,
            runs.c.attempt_id==context.attempt_id, runs.c.run_status==row['run_status']).values(
                metrics=dict(row['metrics'],daily_report_preview=preview),updated_at=func.now()))
        if changed.rowcount!=1:
            db.rollback()
            return 'OWNER_LOST'
        db.commit()
        return 'READY'


def critical_preview_callback(context):
    """Optional pure callback for the existing health monitor checkpoint."""
    if not _shadow() or not _enabled('DIVAR_HEALTH_ALERT_ENABLED') or context.trigger_type!='SCHEDULED':
        return None
    slot = aware(context.scheduled_slot).astimezone(TEHRAN).strftime('%H:%M')
    return lambda assessment: critical_text(assessment,slot)
