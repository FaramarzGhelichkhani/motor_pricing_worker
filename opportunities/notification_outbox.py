"""Phase 7 durable delivery primitives; deliberately not enabled in main.

Only the caller with a separately approved live authorization may invoke
reservation/dispatch. Phase 6 Shadow cannot satisfy that contract. A single
serial dispatcher is required; advisory locks serialize short transactions,
not the external network. No production DDL or automatic replay.
"""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from uuid import uuid4

from sqlalchemy import (Table, Column, MetaData, String, Text, Uuid, Date,
                        DateTime, Integer, JSON, select, insert, update, text)
from sqlalchemy.dialects.postgresql import JSONB
from .notification_render import aware, opportunity_parts, ranked_cards, TTL, TEHRAN, candidate_expiry, math_only
from .notification_reports import daily_text, expected_slots, slot_rows
from .bale import DeliveryResult, MAX_TEXT, text_units

metadata = MetaData(schema='public')
outbox = Table('notification_outbox', metadata,
    Column('id', Uuid, primary_key=True),
    Column('event_key', String, nullable=False, unique=True),
    Column('event_type', String, nullable=False),
    Column('run_id', Uuid),
    Column('operational_day', Date, nullable=False),
    Column('destination_key', String, nullable=False),
    Column('part_number', Integer, nullable=False),
    Column('total_parts', Integer, nullable=False),
    Column('opportunity_count', Integer, nullable=False),
    Column('candidate_tokens', JSON().with_variant(JSONB(), 'postgresql'), nullable=False),
    Column('selection_metadata', JSON().with_variant(JSONB(), 'postgresql'), nullable=False),
    Column('payload', Text), Column('payload_hash', String, nullable=False),
    Column('archived_at', DateTime(timezone=True)),
    Column('delivery_attempt_id', Uuid),
    Column('status', String, nullable=False),
    Column('attempt_count', Integer, nullable=False),
    *(Column(k, DateTime(timezone=True)) for k in ('next_attempt_at', 'lease_until', 'expires_at')),
    Column('provider_message_id', String), Column('last_error_code', String),
    Column('created_at', DateTime(timezone=True), nullable=False),
    Column('sent_at', DateTime(timezone=True)),
    Column('updated_at', DateTime(timezone=True), nullable=False))
DAY_LOCK = 730047
MAX_DAY_EVENTS = 128
MAX_EVENT_PARTS = 30
# One DAY_CLOSED marker plus the maximum number of report parts.
CLOSURE_HEADROOM = 1 + MAX_EVENT_PARTS
ACTIVE = ('PENDING', 'RETRY_WAIT')
TERMINAL_UNSENT = ('FAILED', 'UNKNOWN', 'EXPIRED', 'CANCELLED')
LEASE = timedelta(seconds=90)
MAX_ATTEMPTS = 3


class OutboxUnavailable(RuntimeError):
    pass


class ReservationUnconfirmed(RuntimeError):
    """The reservation commit may have succeeded; no same-tick dispatch."""


def _utc(value):
    # SQLite fixture timestamps lose their timezone; stored values are UTC.
    if isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return aware(value)


def _expired(row, now):
    """Opportunity age exactly 180m is allowed; other event TTLs are unchanged."""
    expiry = row['expires_at']
    if expiry is None:
        return True
    expiry = _utc(expiry)
    return now > expiry if row['event_type'] == 'OPPORTUNITY' else now >= expiry


def _hash(payload):
    return sha256(payload.encode('utf-8')).hexdigest()


def select_opportunities(candidates, previous_tokens, used, now, *, max_per_run=15, max_per_day=30):
    """Shared deterministic cap/dedup/expiry selection for preview and outbox.

    Shadow callers supply simulated prior selections, never actual reservations.
    Live callers supply durable outbox reservations under the day lock.
    """
    now = aware(now)
    tokens = list(previous_tokens)
    if (type(used) is not int or len(tokens) != used or len(set(tokens)) != used
            or not all(isinstance(t, str) and t for t in tokens) or not 0 <= used <= 30
            or type(max_per_run) is not int or not 0 <= max_per_run <= 15
            or type(max_per_day) is not int or not 0 <= max_per_day <= 30
            or len(candidates) > 30 or len({c.token for c in candidates}) != len(candidates)):
        raise OutboxUnavailable('QUOTA_LEDGER_UNVERIFIED')
    seen = set(tokens)
    fresh = [c for c in candidates if c.token not in seen and c.first_seen_at <= now <= candidate_expiry(c)]
    selected = fresh[:min(max_per_run, max(0, max_per_day-used))]
    return selected, dict(ranked=len(candidates), duplicate=sum(c.token in seen for c in candidates),
        expired_or_future=sum(c.token not in seen and not c.first_seen_at <= now <= candidate_expiry(c) for c in candidates),
        run_limit_excluded=max(0,len(fresh)-max_per_run),
        quota_excluded=min(len(fresh),max_per_run)-len(selected))


class Outbox:
    def __init__(self, db, destination, *, clock=None):
        # Destination is the one approved numeric admin group, not a channel
        # username. Live group verification and credential binding remain a
        # separate activation prerequisite.
        if not isinstance(destination, str) or not destination or not destination.removeprefix('-').isascii() or not destination.removeprefix('-').isdigit():
            raise ValueError('DESTINATION_INVALID')
        self.db = db
        self.destination = destination
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    def now(self):
        return aware(self.clock())

    def _begin(self, day):
        if self.db.in_transaction():
            raise OutboxUnavailable('CALLER_TRANSACTION_OPEN')
        dialect = self.db.get_bind().dialect.name
        if dialect == 'postgresql':
            self.db.execute(text("SET LOCAL lock_timeout = '2s'"))
            self.db.execute(text("SET LOCAL statement_timeout = '15s'"))
            self.db.execute(text('SELECT pg_advisory_xact_lock(:namespace,:day)'),
                            {'namespace': DAY_LOCK, 'day': day.toordinal()})
        elif dialect == 'sqlite':
            self.db.execute(text('BEGIN IMMEDIATE'))
        else:
            raise OutboxUnavailable('UNSUPPORTED_DIALECT')

    def _rows(self, day):
        rows = [dict(r) for r in self.db.execute(select(outbox).where(
            outbox.c.operational_day == day).order_by(outbox.c.created_at, outbox.c.part_number, outbox.c.event_key).limit(MAX_DAY_EVENTS+1)).mappings()]
        if len(rows) > MAX_DAY_EVENTS or any(r['destination_key'] != self.destination for r in rows):
            raise OutboxUnavailable('DAY_LEDGER_UNVERIFIED')
        return rows

    def _check_capacity(self, rows, new_parts, *, closing=False):
        # Called under the same day lock and transaction as insertion.
        closed = any(r['event_type'] == 'DAY_CLOSED' for r in rows)
        limit = MAX_DAY_EVENTS if closing or closed else MAX_DAY_EVENTS - CLOSURE_HEADROOM
        if len(rows) + new_parts > limit:
            raise OutboxUnavailable('DAY_LEDGER_CAPACITY')

    def _write(self, row, now, **values):
        changed = self.db.execute(update(outbox).where(
            outbox.c.id == row['id'], outbox.c.status == row['status'],
            outbox.c.delivery_attempt_id == row['delivery_attempt_id']).values(updated_at=now, **values))
        if changed.rowcount != 1:
            raise OutboxUnavailable('DELIVERY_CAS_LOST')
        row.update(values, updated_at=now)

    def _add(self, day, typ, identity, parts, now, *, run_id=None, terminal=False, selection=None):
        if not parts or len(parts) > MAX_EVENT_PARTS:
            raise OutboxUnavailable('PART_LIMIT')
        # All callers hold the day lock. Account for every part before INSERT,
        # including zero-selection markers and any earlier uncommitted inserts.
        self._check_capacity(self._rows(day), len(parts),
                             closing=typ in ('DAY_CLOSED', 'DAILY_REPORT'))
        rows = []
        for i, (tokens, payload, expiry) in enumerate(parts, 1):
            if not isinstance(payload, str) or not 1 <= text_units(payload) <= MAX_TEXT:
                raise OutboxUnavailable('PAYLOAD_INVALID')
            rows.append(dict(id=uuid4(), event_key=f'{typ}:{day}:{identity}:{self.destination}:{i}',
                event_type=typ, run_id=run_id, operational_day=day, destination_key=self.destination,
                part_number=i, total_parts=len(parts), opportunity_count=len(tokens),
                candidate_tokens=list(tokens), selection_metadata=(selection or {}) if i == 1 else {},
                payload=payload, payload_hash=_hash(payload),
                status='CANCELLED' if terminal else 'PENDING', attempt_count=0,
                next_attempt_at=None if terminal else now, expires_at=expiry,
                created_at=now, updated_at=now))
        self.db.execute(insert(outbox), rows)
        return rows

    def reserve(self, day, context, *, verify_live, max_per_run=15, max_per_day=30, mixed=False):
        """One immutable reservation, including all parts, under the day lock.

        verify_live(db, context, day, now) MUST verify live ownership,
        evaluation/release/reference/current raw first-seen evidence under
        locks and return the validated Run mapping; no default authorization.
        Existing Shadow rows are rejected again here independently.
        """
        if not callable(verify_live) or not context.valid:
            raise OutboxUnavailable('LIVE_AUTHORIZATION_REQUIRED')
        if type(max_per_run) is not int or not 0 <= max_per_run <= 15 or type(max_per_day) is not int or not 0 <= max_per_day <= 30:
            raise ValueError('QUOTA_LIMIT_INVALID')
        try:
            self._begin(day)
            now = self.now()
            rows = self._rows(day)
            existing = [r for r in rows if r['event_type'] == 'OPPORTUNITY' and r['run_id'] == context.run_id]
            if existing or any(r['event_type'] == 'DAY_CLOSED' for r in rows):
                self.db.rollback()
                return existing
            run = verify_live(self.db, context, day, now)
            if (run['run_id'] != context.run_id or run['attempt_id'] != context.attempt_id
                    or run['operational_day'] != day or run['trigger_type'] != 'SCHEDULED'
                    or run['tracking_integrity'] != 'VALID'
                    or run['metrics']['processing'].get('recovered') is not False):
                raise OutboxUnavailable('LIVE_RUN_UNVERIFIED')
            llm = run['metrics']['llm_reranking']
            if mixed:
                from .notification_live import sealed_result
                if not sealed_result(run, self.destination):
                    raise OutboxUnavailable('MIXED_LIVE_AUTHORIZATION_REQUIRED')
                opp = run['metrics']['continuation_preparation']
            else:
                opp = run['metrics']['opportunity']
                if (run['run_status'] != 'SUCCESS' or run['evaluation_status'] != 'AUTHORIZED'
                        or opp.get('mode') != 'LIVE' or llm.get('mode') != 'LIVE'
                        or any(v.get('delivery_authorized') is not True or v.get('evaluation_authorized') is not True for v in (opp,llm))
                        or llm.get('continuation_version') is not None):
                    raise OutboxUnavailable('SHADOW_OR_UNAUTHORIZED')
            if type(llm.get('max_per_run')) is not int or not 0 <= llm['max_per_run'] <= 15:
                raise OutboxUnavailable('RANK_LIMIT_INVALID')
            candidates = ranked_cards(opp, llm)
            now = self.now()
            reserved = [r for r in rows if r['event_type'] == 'OPPORTUNITY']
            tokens = [t for r in reserved for t in r['candidate_tokens']]
            used = sum(r['opportunity_count'] for r in reserved)
            selected, selection = select_opportunities(candidates, tokens, used, now,
                max_per_run=min(max_per_run,llm['max_per_run']), max_per_day=max_per_day)
            slot = aware(run['scheduled_slot']).astimezone(TEHRAN).strftime('%H:%M')
            parts = opportunity_parts(selected, day, slot, used+len(selected), llm['model'],
                                      prompt_version=llm.get('prompt_version'), independent=mixed, math_fallback=math_only(llm))
            if mixed:
                selection['independent_parts'] = True
            if parts:
                result = self._add(day, 'OPPORTUNITY', context.run_id,
                    [(p.tokens,p.text,p.expires_at) for p in parts], now, run_id=context.run_id, selection=selection)
            else:
                result = self._add(day,'OPPORTUNITY',context.run_id,
                    [((), 'NO_ELIGIBLE_RESERVATION', now)], now, run_id=context.run_id, terminal=True, selection=selection)
            try:
                self.db.commit()
            except Exception:
                raise ReservationUnconfirmed('BALE_RESERVATION_COMMIT_UNCONFIRMED') from None
            return result
        except Exception:
            try:
                self.db.rollback()
            except Exception:
                raise ReservationUnconfirmed('BALE_RESERVATION_ROLLBACK_UNCONFIRMED') from None
            raise

    def _expire(self, rows, now):
        for r in rows:
            if r['status'] == 'SENDING' and (not r['lease_until'] or _utc(r['lease_until']) <= now):
                self._write(r, now, status='UNKNOWN', last_error_code='LEASE_EXPIRED', lease_until=None)
            elif r['status'] in ACTIVE and _expired(r, now):
                self._write(r, now, status='EXPIRED', last_error_code='TTL_EXPIRED', next_attempt_at=None)

    def maintain(self, day):
        """Resolve expired leases/parts even if no send is currently possible."""
        try:
            # Empty or entirely terminal days need no full payload scan.
            if not self.db.execute(select(outbox.c.id).where(outbox.c.operational_day==day,
                    outbox.c.status.in_((*ACTIVE,'SENDING'))).limit(1)).first():
                self.db.rollback()
                return
            self.db.rollback()
            self._begin(day)
            now = self.now()
            rows = self._rows(day)
            self._expire(rows,now)
            self._ordered_parts(rows,now)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def _ordered_parts(self, rows, now):
        """First unsent part per event; cancel active successors of terminal failure.

        The stable event_key prefix identifies the complete logical event.
        Never mutate a SENT or in-flight part, and never refund quota.
        """
        groups = {}
        for r in rows:
            identity, separator, suffix = r['event_key'].rpartition(':')
            if not separator or suffix != str(r['part_number']):
                raise OutboxUnavailable('DAY_LEDGER_UNVERIFIED')
            groups.setdefault(identity, []).append(r)

        eligible = []
        for parts in groups.values():
            parts.sort(key=lambda r: r['part_number'])
            if ([r['part_number'] for r in parts] != list(range(1, len(parts)+1))
                    or any(r['total_parts'] != len(parts) for r in parts)):
                raise OutboxUnavailable('DAY_LEDGER_UNVERIFIED')
            # New mixed opportunity reservations contain one complete card
            # per part. Preserve order when due, but no dependency on another
            # card's expiry, refusal or unknown result. Reports and legacy
            # multipart reservations keep their original sequencing.
            if (parts[0]['event_type']=='OPPORTUNITY'
                    and parts[0]['selection_metadata'].get('independent_parts') is True
                    and all(p['opportunity_count']==1 for p in parts)):
                eligible.extend(p for p in parts if p['status'] in ACTIVE)
                continue
            predecessors_sent = True
            failed_predecessor = False
            for r in parts:
                status = r['status']
                if status in ACTIVE:
                    if failed_predecessor:
                        self._write(r, now, status='CANCELLED', next_attempt_at=None,
                                    last_error_code='PREVIOUS_PART_UNDELIVERED')
                    elif predecessors_sent:
                        eligible.append(r)
                if status in TERMINAL_UNSENT:
                    failed_predecessor = True
                if status != 'SENT':
                    predecessors_sent = False
        return eligible

    def dispatch_one(self, day, transport, *, enabled, verify_opportunity=None, cancel_unverified=False):
        """Serial caller, explicit gate. One attempt only; no sleep or hidden retry."""
        if not callable(enabled) or not enabled(None) or not callable(transport):
            return None
        try:
            self._begin(day)
            now = self.now()
            rows = self._rows(day)
            self._expire(rows, now)
            closed = any(r['event_type']=='DAY_CLOSED' for r in rows)
            # Do not claim while another attempt is still active.
            ready = [r for r in self._ordered_parts(rows, now)
                     if r['event_type'] != 'DAY_CLOSED' and enabled(r['event_type'])
                     and not (closed and r['event_type']=='OPPORTUNITY')
                     and r['next_attempt_at'] and _utc(r['next_attempt_at']) <= now]
            if any(r['status']=='SENDING' for r in rows) or not ready:
                self.db.commit()
                return None
            priority = {'EXTRACTION_CRITICAL':0,'OPPORTUNITY':1,'DAILY_REPORT':2}
            row = min(ready,key=lambda r:(priority[r['event_type']], _utc(r['created_at']), r['part_number']))
            if not row['payload'] or _hash(row['payload']) != row['payload_hash'] or row['attempt_count'] >= MAX_ATTEMPTS:
                self._write(row, now, status='FAILED', last_error_code='PAYLOAD_OR_ATTEMPTS_INVALID',
                            next_attempt_at=None)
                self._ordered_parts(rows, now)
                self.db.commit()
                return None
            if row['event_type']=='OPPORTUNITY':
                if not callable(verify_opportunity) or not verify_opportunity(self.db, row, now):
                    if cancel_unverified:
                        self._write(row, now, status='CANCELLED', next_attempt_at=None,
                                    last_error_code='AUTHORIZATION_REQUIRED')
                        self._ordered_parts(rows, now)
                        self.db.commit()
                        return 'CANCELLED'
                    self.db.rollback()
                    return 'AUTHORIZATION_REQUIRED'
            now = self.now()
            if _expired(row, now):
                self._write(row, now, status='EXPIRED', last_error_code='TTL_EXPIRED', next_attempt_at=None)
                self._ordered_parts(rows, now)
                self.db.commit()
                return 'EXPIRED'
            attempt = uuid4()
            self._write(row, now, status='SENDING', delivery_attempt_id=attempt,
                        attempt_count=row['attempt_count']+1, lease_until=now+LEASE, next_attempt_at=None)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        # No transaction across HTTP; uncertain result must never be replayed.
        send_enabled = enabled(row['event_type'])
        now = self.now()
        if not send_enabled:
            reply = DeliveryResult('CANCELLED', error_code='DISABLED_BEFORE_NETWORK')
        elif _expired(row, now):
            reply = DeliveryResult('EXPIRED', error_code='TTL_BEFORE_NETWORK')
        elif now >= _utc(row['lease_until']):
            reply = DeliveryResult('UNKNOWN', error_code='LEASE_EXPIRED')
        else:
            try:
                reply = transport(self.destination, row['payload'])
            except Exception:
                reply = DeliveryResult('UNKNOWN', error_code='TRANSPORT_UNKNOWN')
        try:
            self._begin(day)
            current = self.db.execute(select(outbox).where(outbox.c.id==row['id'])).mappings().one()
            if current['status']!='SENDING' or current['delivery_attempt_id']!=attempt:
                self.db.rollback()
                return 'STALE_ATTEMPT'
            now = self.now()
            if not current['lease_until'] or now >= _utc(current['lease_until']):
                self._write(dict(current), now, status='UNKNOWN', lease_until=None,
                            next_attempt_at=None, last_error_code='LEASE_EXPIRED')
                self._ordered_parts(self._rows(day), now)
                self.db.commit()
                return 'UNKNOWN'
            status = reply.status if isinstance(reply,DeliveryResult) else 'UNKNOWN'
            values = dict(status=status, lease_until=None, next_attempt_at=None,
                          last_error_code=reply.error_code if isinstance(reply, DeliveryResult) else 'RESULT_INVALID')
            if status=='SENT' and reply.message_id:
                values.update(provider_message_id=reply.message_id, sent_at=now)
            elif status=='FAILED' and reply.retryable and type(reply.retry_after) is int and 1 <= reply.retry_after <= 300:
                retry = now+timedelta(seconds=max(2**row['attempt_count'],reply.retry_after))
                if row['attempt_count']<MAX_ATTEMPTS and not _expired(row, retry):
                    values.update(status='RETRY_WAIT',next_attempt_at=retry)
            elif status not in ('FAILED','UNKNOWN','EXPIRED','CANCELLED'):
                values.update(status='UNKNOWN',last_error_code='RESULT_INVALID')
            self._write(dict(current),now,**values)
            if values['status'] in TERMINAL_UNSENT:
                self._ordered_parts(self._rows(day), now)
            self.db.commit()
            return values['status']
        except Exception:
            self.db.rollback()
            raise

    def close_day(self, day, *, deadline, report_ttl, report_enabled, read_runs, authorized,
                  late_previous=None):
        """Deadline/TTL explicitly provided; no implicit closure policy."""
        deadline = aware(deadline)
        closing = expected_slots(day)['00:00']
        if deadline < closing or not isinstance(report_ttl,timedelta) or report_ttl<=timedelta(0):
            raise ValueError('CLOSURE_POLICY_INVALID')
        try:
            self._begin(day)
            now = self.now()
            rows = self._rows(day)
            if any(r['event_type']=='DAY_CLOSED' for r in rows):
                self.db.rollback()
                return 'ALREADY_CLOSED'
            if not callable(authorized) or not authorized(self.db,day,now):
                self.db.rollback()
                return 'AUTHORIZATION_REQUIRED'
            runs = [dict(r) for r in read_runs(self.db,day)]
            slots = slot_rows(day,runs)
            last = slots.get('00:00')
            terminal = last and last['run_status'] in ('SUCCESS','PARTIAL','FAILED') and last.get('finished_at')
            if now<closing or (not terminal and now<deadline):
                self.db.rollback()
                return 'WAIT_CLOSING_SLOT'
            if now<deadline and any(r['run_status'] not in ('SUCCESS','PARTIAL','FAILED')
                                    or not r.get('finished_at') for r in slots.values()):
                self.db.rollback()
                return 'WAIT_UNFINISHED_RUNS'
            self._expire(rows,now)
            if now<deadline and any(r['status']=='SENDING' for r in rows):
                self.db.commit()
                return 'WAIT_ACTIVE_ATTEMPT'
            for r in rows:
                if r['event_type']=='OPPORTUNITY':
                    if r['status']=='SENDING':
                        self._write(r,now,status='UNKNOWN',lease_until=None,last_error_code='CLOSURE_AMBIGUOUS')
                    elif r['status'] in ACTIVE:
                        self._write(r,now,status='CANCELLED',next_attempt_at=None,last_error_code='DAY_CLOSED')
            report = (daily_text(day,runs,rows,shadow=False) if late_previous is None else
                      daily_text(day,runs,rows,shadow=False,late_previous=late_previous))
            if not report or len(report) > MAX_EVENT_PARTS:
                raise OutboxUnavailable('PART_LIMIT')
            # Check the combined closure allocation before either INSERT.
            self._check_capacity(rows, 1 + len(report), closing=True)
            # Retain the report snapshot hash even if reporting disabled.
            self._add(day,'DAY_CLOSED','closure',[((),_hash('\n'.join(report)),None)],now,terminal=True)
            self._add(day,'DAILY_REPORT','daily',[((),p,now+report_ttl) for p in report],now,terminal=not report_enabled)
            self.db.commit()
            return 'CLOSED'
        except Exception:
            self.db.rollback()
            raise

    def reserve_critical(self, day, incident_id, payload, *, ttl, authorized):
        """Explicit pilot/Live authorization required; dedup policy supplied by caller."""
        if not callable(authorized) or not isinstance(ttl,timedelta) or ttl<=timedelta(0):
            raise OutboxUnavailable('CRITICAL_POLICY_REQUIRED')
        if not isinstance(incident_id,str) or not incident_id or len(incident_id)>128:
            raise ValueError('INCIDENT_ID_INVALID')
        try:
            self._begin(day)
            now=self.now()
            rows=self._rows(day)
            key=f'EXTRACTION_CRITICAL:{day}:{incident_id}:{self.destination}:1'
            if any(r['event_key']==key for r in rows) or not authorized(self.db,day,incident_id,now):
                self.db.rollback()
                return []
            result=self._add(day,'EXTRACTION_CRITICAL',incident_id,[((),payload,now+ttl)],now)
            self.db.commit()
            return result
        except Exception:
            self.db.rollback()
            raise
