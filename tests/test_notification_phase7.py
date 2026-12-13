"""Phase 7 fixtures: no real HTTP, no external database by default."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import os
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from sqlalchemy import create_engine, select, update, insert
from sqlalchemy.orm import Session

from core.crawl_schedule import SCHEDULE_VERSION, JOB_NAME
from opportunities.bale import BaleClient, DeliveryResult, MAX_TEXT, text_units
from opportunities.notification_render import ranked_cards, opportunity_parts, million
from opportunities.notification_reports import daily_text, expected_slots
from opportunities.notification_outbox import (Outbox, outbox, metadata, OutboxUnavailable, LEASE,
                                               MAX_DAY_EVENTS, MAX_EVENT_PARTS, CLOSURE_HEADROOM)
from opportunities.notification_shadow import opportunity_preview

NOW = datetime(2026,12,13,16,tzinfo=timezone.utc)
DAY = NOW.date()
DEST = '-123456'
YES = lambda *a: True


def fixture(prefix, n=15, *, slot='20:30', shadow=False):
    mode = 'SHADOW' if shadow else 'LIVE'
    authorized = not shadow
    ctx = SimpleNamespace(run_id=uuid4(),attempt_id=uuid4(),valid=True)
    candidates, mapping, evidence, ranks = [], {}, {}, []
    for i in range(n):
        token = f'{prefix}{i:02}'
        cid = f'c{i+1:02}'
        candidates.append(dict(token=token, price=400_000_000, mileage=8000,
            first_seen_at=(NOW-timedelta(minutes=1)).isoformat(),
            key=[7,'Honda','Click 150',False,'DEFAULT',1402,2,3,'مشکی'],
            economics={'gmid':100_000_000,'cell':{'price_low':450_000_000,
                        'price_mid':500_000_000,'price_high':550_000_000}},
            risk_codes=['SEVERE_ENGINE_REPAIR_REVIEW']))
        mapping[cid] = token
        evidence[cid] = dict(district='ستارخان',url=f'https://divar.ir/v/{token}',
            estimated_mape_pct=7.8,reliability_tier='A')
        ranks.append(dict(candidate_id=cid,rank=i+1,score=100-i,risk_level='HIGH',
                          opportunity_reason='اختلاف قیمت مناسب',ranking_reason='مزیت قیمت',warnings=[]))
    stamp = expected_slots(DAY)[slot]
    row = dict(run_id=ctx.run_id,attempt_id=ctx.attempt_id,job_name=JOB_NAME,
        scheduled_slot=stamp,trigger_type='SCHEDULED',schedule_version=SCHEDULE_VERSION,
        operational_day=DAY,tracking_integrity='VALID',run_status='SUCCESS',crawl_status='COMPLETE',
        processing_status='COMPLETE',evaluation_status='AUTHORIZED' if authorized else 'BLOCKED',
        started_at=NOW-timedelta(minutes=2),crawl_finished_at=NOW-timedelta(minutes=1),
        process_finished_at=NOW,finished_at=NOW,
        metrics=dict(inserted_tokens=n,processing=dict(recovered=False),
            opportunity=dict(status='COMPLETE',mode=mode,evaluation_authorized=authorized,
                             delivery_authorized=authorized,shortlist=candidates),
            llm_reranking=dict(status='VALID',mode=mode,evaluation_authorized=authorized,
                delivery_authorized=authorized,max_per_run=15,model='fixture-model',
                candidate_ids=mapping,report_evidence=evidence,decision=dict(ranked_candidates=ranks))))
    return ctx,row


class PureNotificationTests(unittest.TestCase):
    def test_native_cards_all_high_risk_retained_and_split(self):
        _,row=fixture('t',15)
        m=row['metrics']
        cards=ranked_cards(m['opportunity'],m['llm_reranking'])
        parts=opportunity_parts(cards,DAY,'20:30',15,'fixture-model')
        self.assertEqual(len(cards),15)
        self.assertEqual([t for p in parts for t in p.tokens],[c.token for c in cards])
        self.assertTrue(all(text_units(p.text)<=MAX_TEXT for p in parts))
        self.assertIn('لیست فرصت‌های خرید در آگهی‌های دیوار',parts[0].text)
        self.assertIn('[Honda Click 150](https://divar.ir/v/t00)',parts[0].text)
        self.assertIn('اختلاف قیمت: 100 میلیون تومان',parts[0].text)
        self.assertIn('تخفیف کف: 11.1٪',parts[0].text)
        self.assertIn('ریسک: زیاد',parts[0].text)
        self.assertIn('ایراد شدید',parts[0].text)
        self.assertIn('اولین مشاهده محلی (تهران): 2026-12-13 19:29:00',parts[0].text)
        self.assertEqual(million(100_123_456),'100.123456')

    def test_shadow_ttl_inclusive(self):
        _,row=fixture('t',5,shadow=True)
        m=row['metrics']
        ages=(timedelta(minutes=179),timedelta(minutes=180),
              timedelta(minutes=180,seconds=1),timedelta(minutes=181),
              -timedelta(seconds=1))
        for candidate,age in zip(m['opportunity']['shortlist'],ages):
            candidate['first_seen_at']=(NOW-age).isoformat()
        preview=opportunity_preview(row,m['llm_reranking'],now=NOW)
        self.assertEqual(preview['selected_count'],2)
        payload='\n'.join(preview['payloads'])
        self.assertIn('/v/t00)',payload)
        self.assertIn('/v/t01)',payload)
        self.assertNotIn('/v/t02)',payload)
        self.assertNotIn('/v/t03)',payload)
        self.assertNotIn('/v/t04)',payload)

    def test_invalid_link_no_markdown_injection(self):
        _,row=fixture('t',1)
        m=row['metrics']
        m['llm_reranking']['report_evidence']['c01']['url']='https://evil.example/x'
        m['llm_reranking']['decision']['ranked_candidates'][0]['opportunity_reason']='[خطر](https://evil.example)'
        card=ranked_cards(m['opportunity'],m['llm_reranking'])[0].card
        self.assertNotIn('evil.example',card)
        self.assertIn('لینک نامشخص',card)

    def test_empty_day_daily_and_missing_values(self):
        report='\n'.join(daily_text(DAY,[],[],shadow=True))
        self.assertEqual(report.count('MISSED'),4)
        self.assertIn('نامشخص',report)
        self.assertIn('رزروشده: 0/30',report)
        self.assertEqual(expected_slots(DAY)['00:00'].date(),DAY+timedelta(days=1))

    def test_client_no_redirect_and_failure_classification(self):
        for code,body,expected in [
            (200,{'ok':True,'result':{'message_id':8}},'SENT'),
            (200,{'ok':True,'result':{}},'UNKNOWN'),
            (400,{'ok':False,'error_code':400},'FAILED'),
            (429,{'ok':False,'error_code':429,'parameters':{'retry_after':4}},'FAILED'),
            (429,{},'UNKNOWN'),(503,{'ok':False,'error_code':503},'UNKNOWN'),
            (302,{},'UNKNOWN')]:
            post=Mock(return_value=Mock(status_code=code,json=Mock(return_value=body)))
            result=BaleClient('fixture-token',post=post).send_message(DEST,'test')
            self.assertEqual(result.status,expected)
            self.assertEqual(result.retryable,code==429 and bool(body))
            post.assert_called_once()
            self.assertFalse(post.call_args.kwargs['allow_redirects'])
        post=Mock(side_effect=TimeoutError('secret'))
        result=BaleClient('fixture-token',post=post).send_message(DEST,'test')
        self.assertEqual(result.status,'UNKNOWN')
        self.assertNotIn('secret',str(result))
        post.assert_called_once()


class LedgerCases:
    def service(self, db=None):
        return Outbox(db or self.db,DEST,clock=lambda:self.now)

    def rows(self):
        rows=[dict(r) for r in self.db.execute(select(outbox)).mappings()]
        self.db.rollback()
        return rows

    def seed(self,prefix,n=15,slot='20:30',shadow=False):
        ctx,row=fixture(prefix,n,slot=slot,shadow=shadow)
        if self.engine.dialect.name=='postgresql':
            from core.operational_models import cycle_runs
            self.db.execute(insert(cycle_runs).values(**row))
            self.db.commit()
        return ctx,row

    def reserve(self,ctx,row,**kw):
        return self.service().reserve(DAY,ctx,verify_live=lambda *_:row,**kw)

    def dispatch(self,transport):
        return self.service().dispatch_one(DAY,transport,enabled=YES,verify_opportunity=YES)

    def close(self,rows=(),report=True):
        return self.service().close_day(DAY,deadline=expected_slots(DAY)['00:00']+timedelta(hours=2),
            report_ttl=timedelta(hours=12),report_enabled=report,read_runs=lambda *_:rows,authorized=YES)

    def test_shadow_never_reserves(self):
        ctx,row=self.seed('s',shadow=True)
        with self.assertRaises(OutboxUnavailable):
            self.reserve(ctx,row)
        self.assertEqual(self.rows(),[])

    def test_quota_idempotence_no_refund_and_zero_marker(self):
        a,ar=self.seed('a',slot='09:00')
        b,br=self.seed('b',slot='15:00')
        c,cr=self.seed('c',slot='20:30')
        first=self.reserve(a,ar)
        self.assertEqual(sum(r['opportunity_count'] for r in first),15)
        self.assertEqual([r['id'] for r in first],[r['id'] for r in self.reserve(a,ar)])
        self.assertEqual(self.dispatch(lambda *_:DeliveryResult('FAILED',error_code='PROVIDER_400')),'FAILED')
        self.assertEqual(sum(r['opportunity_count'] for r in self.reserve(b,br)),15)
        zero=self.reserve(c,cr)
        self.assertEqual(zero[0]['opportunity_count'],0)
        self.assertEqual(zero[0]['selection_metadata']['quota_excluded'],15)
        self.assertEqual(sum(r['opportunity_count'] for r in self.rows()),30)

    def test_unknown_not_replayed_and_no_transaction_during_network(self):
        ctx,row=self.seed('a',n=1)
        self.reserve(ctx,row)
        def transport(*_):
            self.assertFalse(self.db.in_transaction())
            return DeliveryResult('UNKNOWN',error_code='TRANSPORT_UNKNOWN')
        mock=Mock(side_effect=transport)
        self.assertEqual(self.dispatch(mock),'UNKNOWN')
        self.now+=timedelta(hours=4)
        self.assertIsNone(self.dispatch(mock))
        mock.assert_called_once()
        self.assertEqual(self.rows()[0]['status'],'UNKNOWN')

    def test_expired_sending_lease_unknown(self):
        ctx,row=self.seed('a',n=1)
        self.reserve(ctx,row)
        self.db.execute(update(outbox).values(status='SENDING',delivery_attempt_id=uuid4(),
            lease_until=self.now-timedelta(seconds=1),attempt_count=1))
        self.db.commit()
        mock=Mock()
        self.assertIsNone(self.dispatch(mock))
        mock.assert_not_called()
        self.assertEqual(self.rows()[0]['status'],'UNKNOWN')

    def test_late_reply_after_lease_is_unknown_without_replay(self):
        ctx,row=self.seed('a',n=1)
        self.reserve(ctx,row)
        def late_reply(*_):
            self.now+=LEASE
            return DeliveryResult('SENT',message_id='1')
        transport=Mock(side_effect=late_reply)
        self.assertEqual(self.dispatch(transport),'UNKNOWN')
        saved=self.rows()[0]
        self.assertEqual(saved['status'],'UNKNOWN')
        self.assertEqual(saved['last_error_code'],'LEASE_EXPIRED')
        self.assertIsNone(saved['provider_message_id'])
        self.assertIsNone(self.dispatch(transport))
        transport.assert_called_once()

    def test_retry_expiry_and_success(self):
        ctx,row=self.seed('a',n=1)
        self.reserve(ctx,row)
        mock=Mock(return_value=DeliveryResult('FAILED',retryable=True,retry_after=4,error_code='RATE_LIMIT'))
        self.assertEqual(self.dispatch(mock),'RETRY_WAIT')
        self.assertIsNone(self.dispatch(mock))
        self.now+=timedelta(seconds=5)
        self.assertEqual(self.dispatch(lambda *_:DeliveryResult('SENT',message_id='1')),'SENT')
        self.assertEqual(self.rows()[0]['attempt_count'],2)
        self.assertEqual(self.rows()[0]['opportunity_count'],1)

    def test_expiry_and_future_at_reservation(self):
        ctx,row=self.seed('a',n=3)
        candidates=row['metrics']['opportunity']['shortlist']
        candidates[0]['first_seen_at']=(NOW-timedelta(minutes=181)).isoformat()
        candidates[1]['first_seen_at']=(NOW+timedelta(seconds=1)).isoformat()
        reserved=self.reserve(ctx,row)
        self.assertEqual(reserved[0]['candidate_tokens'],['a02'])
        self.now+=timedelta(hours=3)
        transport=Mock()
        self.assertIsNone(self.dispatch(transport))
        transport.assert_not_called()
        self.assertEqual(self.rows()[0]['status'],'EXPIRED')

    def test_exact_ttl_reservation_and_dispatch(self):
        ctx,row=self.seed('a',n=5)
        ages=(timedelta(minutes=179),timedelta(minutes=180),
              timedelta(minutes=180,seconds=1),timedelta(minutes=181),
              -timedelta(seconds=1))
        for candidate,age in zip(row['metrics']['opportunity']['shortlist'],ages):
            candidate['first_seen_at']=(NOW-age).isoformat()
        reserved=self.reserve(ctx,row)
        self.assertEqual(reserved[0]['candidate_tokens'],['a00','a01'])
        self.assertEqual(reserved[0]['selection_metadata']['expired_or_future'],3)
        transport=Mock(return_value=DeliveryResult('SENT',message_id='1'))
        self.assertEqual(self.dispatch(transport),'SENT')
        transport.assert_called_once()

    def test_oldest_member_expiry_blocks_whole_part(self):
        ctx,row=self.seed('a',n=2)
        row['metrics']['opportunity']['shortlist'][0]['first_seen_at']=(NOW-timedelta(minutes=180)).isoformat()
        reserved=self.reserve(ctx,row)
        self.assertEqual(reserved[0]['candidate_tokens'],['a00','a01'])
        self.now+=timedelta(seconds=1)
        transport=Mock()
        self.assertIsNone(self.dispatch(transport))
        transport.assert_not_called()
        self.assertEqual(self.rows()[0]['status'],'EXPIRED')

    def test_ttl_rechecked_after_claim_before_network(self):
        ctx,row=self.seed('a',n=1)
        row['metrics']['opportunity']['shortlist'][0]['first_seen_at']=(NOW-timedelta(minutes=180)).isoformat()
        self.reserve(ctx,row)
        calls=[]
        def enabled(event):
            if event=='OPPORTUNITY':
                calls.append(event)
                if len(calls)==2:
                    self.now+=timedelta(seconds=1)
            return True
        transport=Mock()
        # The gate can advance time: use a fresh clock after checking it.
        self.assertEqual(self.service().dispatch_one(DAY,transport,enabled=enabled,
                         verify_opportunity=YES),'EXPIRED')
        transport.assert_not_called()

    def test_closure_empty_day_deadline_once_and_disabled_delivery(self):
        self.assertEqual(self.close(),'WAIT_CLOSING_SLOT')
        self.now=expected_slots(DAY)['00:00']+timedelta(hours=3)
        self.assertEqual(self.close(report=False),'CLOSED')
        self.assertEqual(self.close(report=True),'ALREADY_CLOSED')
        rows=self.rows()
        self.assertEqual(sum(r['event_type']=='DAY_CLOSED' for r in rows),1)
        reports=[r for r in rows if r['event_type']=='DAILY_REPORT']
        self.assertTrue(reports and all(r['status']=='CANCELLED' for r in reports))
        self.assertIn('MISSED','\n'.join(r['payload'] for r in reports))
        ctx,row=self.seed('a',n=1)
        self.assertEqual(self.reserve(ctx,row),[])

    def test_terminal_midnight_closure_cancels_pending(self):
        ctx,row=self.seed('a',n=1)
        self.reserve(ctx,row)
        _,midnight=self.seed('z',n=0,slot='00:00')
        self.now=expected_slots(DAY)['00:00']+timedelta(minutes=1)
        self.assertEqual(self.close([row,midnight]),'CLOSED')
        r=next(r for r in self.rows() if r['event_type']=='OPPORTUNITY')
        self.assertIn(r['status'],('EXPIRED','CANCELLED'))
        self.assertEqual(r['opportunity_count'],1)

    def test_closure_waits_for_unfinished_earlier_run_until_deadline(self):
        _,earlier=self.seed('a',n=0,slot='15:00')
        _,midnight=self.seed('z',n=0,slot='00:00')
        earlier.update(run_status='RUNNING',finished_at=None)
        closing=expected_slots(DAY)['00:00']
        self.now=closing+timedelta(minutes=1)
        self.assertEqual(self.close([earlier,midnight]),'WAIT_UNFINISHED_RUNS')
        self.assertEqual(self.rows(),[])
        self.now=closing+timedelta(hours=2)
        self.assertEqual(self.close([earlier,midnight]),'CLOSED')
        report='\n'.join(r['payload'] for r in self.rows() if r['event_type']=='DAILY_REPORT')
        self.assertIn('15:00: UNFINISHED',report)

    def critical(self, identity, db=None):
        return self.service(db).reserve_critical(DAY,identity,'critical '+identity,
            ttl=timedelta(hours=12),authorized=YES)

    def fill_capacity(self, remaining=0):
        for i in range(MAX_DAY_EVENTS-CLOSURE_HEADROOM-remaining):
            self.critical(f'fill:{i}')

    def test_capacity_rejection_dispatch_and_atomic_max_report_closure(self):
        self.fill_capacity()
        admitted=MAX_DAY_EVENTS-CLOSURE_HEADROOM
        self.assertEqual(len(self.rows()),admitted)
        with self.assertRaisesRegex(OutboxUnavailable,'^DAY_LEDGER_CAPACITY
        a,ar=self.seed('a',slot='09:00')
        b,br=self.seed('b',slot='15:00')
        barrier=Barrier(2)
        def reserve(pair):
            ctx,row=pair
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                return self.service(db).reserve(DAY,ctx,verify_live=lambda *_:row,max_per_day=15)
        with ThreadPoolExecutor(max_workers=2) as pool:
            result=list(pool.map(reserve,[(a,ar),(b,br)]))
        self.assertEqual(sum(r['opportunity_count'] for rs in result for r in rs),15)
        self.assertEqual(sum(r['opportunity_count'] for r in self.rows()),15)


class SQLiteLedgerTests(LedgerCases,unittest.TestCase):
    def setUp(self):
        self.now=NOW
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine=create_engine('sqlite:///'+str(Path(directory.name)/'outbox.db'),
            execution_options={'schema_translate_map':{'public':None}})
        self.addCleanup(self.engine.dispose)
        metadata.create_all(self.engine)
        self.db=Session(self.engine)
        self.addCleanup(self.db.close)


@unittest.skipUnless(os.getenv('PHASE1A_POSTGRES_OPT_IN')=='1','PostgreSQL not explicitly requested (--postgres)')
class PostgreSQLLedgerTests(LedgerCases,unittest.TestCase):
    def setUp(self):
        from test_worker_run_tracking import PostgreSQLTrackingTests, _apply_sql
        PostgreSQLTrackingTests.setUp(self)
        self.now=NOW
        sql=(Path(__file__).resolve().parents[1]/'migrations'/'003_notification_outbox.sql').read_text(encoding='utf-8')
        _apply_sql(self.engine,sql.replace('public.',f'"{self.schema}".'))


if __name__=='__main__':
    unittest.main()
):
            self.critical('overflow')
        self.assertEqual(len(self.rows()),admitted)
        # Dedup still works even at capacity.
        self.assertEqual(self.critical('fill:0'),[])
        transport=Mock(return_value=DeliveryResult('SENT',message_id='1'))
        self.assertEqual(self.dispatch(transport),'SENT')
        transport.assert_called_once()
        self.now=expected_slots(DAY)['00:00']+timedelta(hours=2)
        # Exercise the documented maximum allocation, including failure in
        # the final report part. A failed closure must leave no partial writes.
        payloads=[f'report part {i}' for i in range(MAX_EVENT_PARTS)]
        with patch('opportunities.notification_outbox.daily_text',
                   return_value=payloads[:-1]+['']):
            with self.assertRaisesRegex(OutboxUnavailable,'^PAYLOAD_INVALID
        a,ar=self.seed('a',slot='09:00')
        b,br=self.seed('b',slot='15:00')
        barrier=Barrier(2)
        def reserve(pair):
            ctx,row=pair
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                return self.service(db).reserve(DAY,ctx,verify_live=lambda *_:row,max_per_day=15)
        with ThreadPoolExecutor(max_workers=2) as pool:
            result=list(pool.map(reserve,[(a,ar),(b,br)]))
        self.assertEqual(sum(r['opportunity_count'] for rs in result for r in rs),15)
        self.assertEqual(sum(r['opportunity_count'] for r in self.rows()),15)


class SQLiteLedgerTests(LedgerCases,unittest.TestCase):
    def setUp(self):
        self.now=NOW
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine=create_engine('sqlite:///'+str(Path(directory.name)/'outbox.db'),
            execution_options={'schema_translate_map':{'public':None}})
        self.addCleanup(self.engine.dispose)
        metadata.create_all(self.engine)
        self.db=Session(self.engine)
        self.addCleanup(self.db.close)


@unittest.skipUnless(os.getenv('PHASE1A_POSTGRES_OPT_IN')=='1','PostgreSQL not explicitly requested (--postgres)')
class PostgreSQLLedgerTests(LedgerCases,unittest.TestCase):
    def setUp(self):
        from test_worker_run_tracking import PostgreSQLTrackingTests, _apply_sql
        PostgreSQLTrackingTests.setUp(self)
        self.now=NOW
        sql=(Path(__file__).resolve().parents[1]/'migrations'/'003_notification_outbox.sql').read_text(encoding='utf-8')
        _apply_sql(self.engine,sql.replace('public.',f'"{self.schema}".'))


if __name__=='__main__':
    unittest.main()
):
                self.close()
        self.assertEqual(len(self.rows()),admitted)
        self.assertFalse(any(r['event_type']=='DAY_CLOSED' for r in self.rows()))
        with patch('opportunities.notification_outbox.daily_text',return_value=payloads):
            self.assertEqual(self.close(),'CLOSED')
        rows=self.rows()
        self.assertEqual(len(rows),MAX_DAY_EVENTS)
        self.assertEqual(sum(r['event_type']=='DAY_CLOSED' for r in rows),1)
        reports=sorted((r for r in rows if r['event_type']=='DAILY_REPORT'),
                       key=lambda r:r['part_number'])
        self.assertEqual([r['payload'] for r in reports],payloads)
        self.assertEqual([r['part_number'] for r in reports],list(range(1,MAX_EVENT_PARTS+1)))
        self.assertTrue(all(r['total_parts']==MAX_EVENT_PARTS for r in reports))
        self.assertEqual(self.close(),'ALREADY_CLOSED')
        with self.assertRaisesRegex(OutboxUnavailable,'^DAY_LEDGER_CAPACITY
        a,ar=self.seed('a',slot='09:00')
        b,br=self.seed('b',slot='15:00')
        barrier=Barrier(2)
        def reserve(pair):
            ctx,row=pair
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                return self.service(db).reserve(DAY,ctx,verify_live=lambda *_:row,max_per_day=15)
        with ThreadPoolExecutor(max_workers=2) as pool:
            result=list(pool.map(reserve,[(a,ar),(b,br)]))
        self.assertEqual(sum(r['opportunity_count'] for rs in result for r in rs),15)
        self.assertEqual(sum(r['opportunity_count'] for r in self.rows()),15)


class SQLiteLedgerTests(LedgerCases,unittest.TestCase):
    def setUp(self):
        self.now=NOW
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine=create_engine('sqlite:///'+str(Path(directory.name)/'outbox.db'),
            execution_options={'schema_translate_map':{'public':None}})
        self.addCleanup(self.engine.dispose)
        metadata.create_all(self.engine)
        self.db=Session(self.engine)
        self.addCleanup(self.db.close)


@unittest.skipUnless(os.getenv('PHASE1A_POSTGRES_OPT_IN')=='1','PostgreSQL not explicitly requested (--postgres)')
class PostgreSQLLedgerTests(LedgerCases,unittest.TestCase):
    def setUp(self):
        from test_worker_run_tracking import PostgreSQLTrackingTests, _apply_sql
        PostgreSQLTrackingTests.setUp(self)
        self.now=NOW
        sql=(Path(__file__).resolve().parents[1]/'migrations'/'003_notification_outbox.sql').read_text(encoding='utf-8')
        _apply_sql(self.engine,sql.replace('public.',f'"{self.schema}".'))


if __name__=='__main__':
    unittest.main()
):
            self.critical('after-closure-overflow')
        self.assertEqual(len(self.rows()),MAX_DAY_EVENTS)

    def test_multipart_capacity_rejected_as_a_unit(self):
        self.fill_capacity(remaining=1)
        ctx,row=self.seed('a')
        cards=ranked_cards(row['metrics']['opportunity'],row['metrics']['llm_reranking'])
        self.assertGreater(len(opportunity_parts(cards,DAY,'20:30',15,'fixture-model')),1)
        before=len(self.rows())
        with self.assertRaisesRegex(OutboxUnavailable,'^DAY_LEDGER_CAPACITY
        a,ar=self.seed('a',slot='09:00')
        b,br=self.seed('b',slot='15:00')
        barrier=Barrier(2)
        def reserve(pair):
            ctx,row=pair
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                return self.service(db).reserve(DAY,ctx,verify_live=lambda *_:row,max_per_day=15)
        with ThreadPoolExecutor(max_workers=2) as pool:
            result=list(pool.map(reserve,[(a,ar),(b,br)]))
        self.assertEqual(sum(r['opportunity_count'] for rs in result for r in rs),15)
        self.assertEqual(sum(r['opportunity_count'] for r in self.rows()),15)


class SQLiteLedgerTests(LedgerCases,unittest.TestCase):
    def setUp(self):
        self.now=NOW
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine=create_engine('sqlite:///'+str(Path(directory.name)/'outbox.db'),
            execution_options={'schema_translate_map':{'public':None}})
        self.addCleanup(self.engine.dispose)
        metadata.create_all(self.engine)
        self.db=Session(self.engine)
        self.addCleanup(self.db.close)


@unittest.skipUnless(os.getenv('PHASE1A_POSTGRES_OPT_IN')=='1','PostgreSQL not explicitly requested (--postgres)')
class PostgreSQLLedgerTests(LedgerCases,unittest.TestCase):
    def setUp(self):
        from test_worker_run_tracking import PostgreSQLTrackingTests, _apply_sql
        PostgreSQLTrackingTests.setUp(self)
        self.now=NOW
        sql=(Path(__file__).resolve().parents[1]/'migrations'/'003_notification_outbox.sql').read_text(encoding='utf-8')
        _apply_sql(self.engine,sql.replace('public.',f'"{self.schema}".'))


if __name__=='__main__':
    unittest.main()
):
            self.reserve(ctx,row)
        self.assertEqual(len(self.rows()),before)
        self.assertFalse(any(r['event_type']=='OPPORTUNITY' for r in self.rows()))
        self.critical('last')
        self.now=expected_slots(DAY)['00:00']+timedelta(hours=2)
        self.assertEqual(self.close(),'CLOSED')
        self.assertLessEqual(len(self.rows()),MAX_DAY_EVENTS)

    def test_last_capacity_race(self):
        self.fill_capacity(remaining=1)
        barrier=Barrier(2)
        def reserve_last(identity):
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                try:
                    return len(self.critical(identity,db))
                except OutboxUnavailable as exc:
                    return str(exc)
        with ThreadPoolExecutor(max_workers=2) as pool:
            result=list(pool.map(reserve_last,['last:a','last:b']))
        self.assertCountEqual(result,[1,'DAY_LEDGER_CAPACITY'])
        self.assertEqual(len(self.rows()),MAX_DAY_EVENTS-CLOSURE_HEADROOM)

    def opportunity_rows(self):
        return sorted((r for r in self.rows() if r['event_type']=='OPPORTUNITY'),
                      key=lambda r:r['part_number'])

    def test_multipart_retry_wait_order_and_independent_critical(self):
        ctx,row=self.seed('a')
        parts=self.reserve(ctx,row)
        self.assertGreater(len(parts),1)
        transport=Mock(side_effect=[
            DeliveryResult('FAILED',retryable=True,retry_after=4,error_code='RATE_LIMIT'),
            DeliveryResult('SENT',message_id='critical'),
            *[DeliveryResult('SENT',message_id=str(i+1)) for i in range(len(parts))]])
        self.assertEqual(self.dispatch(transport),'RETRY_WAIT')
        self.assertIsNone(self.dispatch(transport))
        transport.assert_called_once()
        self.critical('independent')
        self.assertEqual(self.dispatch(transport),'SENT')
        self.assertIsNone(self.dispatch(transport))
        self.now+=timedelta(seconds=5)
        for _ in parts:
            self.assertEqual(self.dispatch(transport),'SENT')
        self.assertIsNone(self.dispatch(transport))
        self.assertEqual([c.args[1] for c in transport.call_args_list],
                         [parts[0]['payload'],'critical independent']+[p['payload'] for p in parts])
        rows=self.opportunity_rows()
        self.assertTrue(all(r['status']=='SENT' for r in rows))
        self.assertEqual([r['attempt_count'] for r in rows],[2]+[1]*(len(parts)-1))
        self.assertEqual(sum(r['opportunity_count'] for r in rows),15)

    def assert_terminal_multipart(self, result):
        ctx,row=self.seed('a',slot='09:00')
        parts=self.reserve(ctx,row)
        self.assertGreater(len(parts),1)
        transport=Mock(return_value=result)
        self.assertEqual(self.dispatch(transport),result.status)
        rows=self.opportunity_rows()
        self.assertEqual(rows[0]['status'],result.status)
        self.assertTrue(all(r['status']=='CANCELLED' and
            r['last_error_code']=='PREVIOUS_PART_UNDELIVERED' and r['attempt_count']==0
            for r in rows[1:]))
        self.assertIsNone(self.dispatch(transport))
        transport.assert_called_once()
        self.assertEqual(sum(r['opportunity_count'] for r in rows),15)
        b,br=self.seed('b',slot='15:00')
        c,cr=self.seed('c',slot='20:30')
        self.assertEqual(sum(r['opportunity_count'] for r in self.reserve(b,br)),15)
        self.assertEqual(sum(r['opportunity_count'] for r in self.reserve(c,cr)),0)
        self.assertEqual(sum(r['opportunity_count'] for r in self.opportunity_rows()),30)

    def test_multipart_unknown_cancels_successors_without_refund(self):
        self.assert_terminal_multipart(DeliveryResult('UNKNOWN',error_code='TRANSPORT_UNKNOWN'))

    def test_multipart_final_failure_cancels_successors_without_refund(self):
        self.assert_terminal_multipart(DeliveryResult('FAILED',error_code='PROVIDER_400'))

    def test_multipart_expired_predecessor_cancels_active_successors(self):
        ctx,row=self.seed('a')
        parts=self.reserve(ctx,row)
        self.assertGreater(len(parts),1)
        self.db.execute(update(outbox).where(outbox.c.id==parts[0]['id']).values(expires_at=self.now-timedelta(seconds=1)))
        self.db.commit()
        transport=Mock()
        self.assertIsNone(self.dispatch(transport))
        transport.assert_not_called()
        rows=self.opportunity_rows()
        self.assertEqual(rows[0]['status'],'EXPIRED')
        self.assertTrue(all(r['status']=='CANCELLED' and
            r['last_error_code']=='PREVIOUS_PART_UNDELIVERED' for r in rows[1:]))

    def test_multipart_disabled_predecessor_cancels_successors(self):
        ctx,row=self.seed('a')
        parts=self.reserve(ctx,row)
        self.assertGreater(len(parts),1)
        calls=[]
        def enabled(event):
            if event=='OPPORTUNITY':
                calls.append(event)
                return len(calls)==1
            return True
        transport=Mock()
        self.assertEqual(self.service().dispatch_one(DAY,transport,enabled=enabled,
                         verify_opportunity=YES),'CANCELLED')
        transport.assert_not_called()
        rows=self.opportunity_rows()
        self.assertEqual(rows[0]['last_error_code'],'DISABLED_BEFORE_NETWORK')
        self.assertTrue(all(r['status']=='CANCELLED' and
            r['last_error_code']=='PREVIOUS_PART_UNDELIVERED' for r in rows[1:]))

    def test_day_quota_race(self):
        a,ar=self.seed('a',slot='09:00')
        b,br=self.seed('b',slot='15:00')
        barrier=Barrier(2)
        def reserve(pair):
            ctx,row=pair
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                return self.service(db).reserve(DAY,ctx,verify_live=lambda *_:row,max_per_day=15)
        with ThreadPoolExecutor(max_workers=2) as pool:
            result=list(pool.map(reserve,[(a,ar),(b,br)]))
        self.assertEqual(sum(r['opportunity_count'] for rs in result for r in rs),15)
        self.assertEqual(sum(r['opportunity_count'] for r in self.rows()),15)


class SQLiteLedgerTests(LedgerCases,unittest.TestCase):
    def setUp(self):
        self.now=NOW
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine=create_engine('sqlite:///'+str(Path(directory.name)/'outbox.db'),
            execution_options={'schema_translate_map':{'public':None}})
        self.addCleanup(self.engine.dispose)
        metadata.create_all(self.engine)
        self.db=Session(self.engine)
        self.addCleanup(self.db.close)


@unittest.skipUnless(os.getenv('PHASE1A_POSTGRES_OPT_IN')=='1','PostgreSQL not explicitly requested (--postgres)')
class PostgreSQLLedgerTests(LedgerCases,unittest.TestCase):
    def setUp(self):
        from test_worker_run_tracking import PostgreSQLTrackingTests, _apply_sql
        PostgreSQLTrackingTests.setUp(self)
        self.now=NOW
        sql=(Path(__file__).resolve().parents[1]/'migrations'/'003_notification_outbox.sql').read_text(encoding='utf-8')
        _apply_sql(self.engine,sql.replace('public.',f'"{self.schema}".'))


if __name__=='__main__':
    unittest.main()
