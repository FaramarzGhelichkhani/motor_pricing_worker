"""Offline delivery-gate and real SQLite/optional PG Outbox integration."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import os
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import pandas as pd
from sqlalchemy import select, insert, update
from core.operational_models import operational_metadata, cycle_runs as runs
from opportunities import notification_live as live, continuation_cohort as cohort
from opportunities import continuation_ledger as ledger
from opportunities.notification_outbox import Outbox, outbox, OutboxUnavailable, ReservationUnconfirmed
from opportunities.notification_reports import daily_text, _report_metrics, expected_slots
from opportunities.notification_render import TEHRAN
from opportunities.bale import BaleClient, DeliveryResult
from opportunities.continuation_reference import digest
import test_notification_phase7 as phase7
from test_notification_phase7 import fixture, NOW, DAY, DEST

REPORT = dict(BALE_ENABLED='true',BALE_BOT_TOKEN='fixture-token',BALE_CHAT_ID=DEST,
              DAILY_REPORT_ENABLED='true',DAILY_REPORT_SEND_ENABLED='true')
OPP = dict(REPORT,OPPORTUNITY_ENABLED='true',OPPORTUNITY_SHADOW_MODE='false',
           OPPORTUNITY_SEND_ENABLED='true',OPPORTUNITY_LLM_ENABLED='true',
           OPPORTUNITY_LLM_PROVIDER_APPROVED='true')
CRITICAL = dict(BALE_ENABLED='true',BALE_BOT_TOKEN='fixture-token',BALE_CHAT_ID=DEST,
    DIVAR_HEALTH_MONITORING_ENABLED='true',DIVAR_HEALTH_ALERT_ENABLED='true',
    DIVAR_HEALTH_ALERT_SEND_ENABLED='true')


def sealed_fixture():
    context,row = fixture('mixed',n=1,slot='15:00',shadow=True)
    context.trigger_type='SCHEDULED'
    # Tracking stores UTC (SQLite discards the timezone offset).
    row['scheduled_slot']=row['scheduled_slot'].astimezone(timezone.utc)
    context.scheduled_slot=row['scheduled_slot']
    row['run_status']='PARTIAL'
    row['crawl_status']='PARTIAL'
    row['completion_reason']='PAGE_LIMIT'
    row['processing_status']='COMPLETE'
    row['metrics']['processing'].update(crawl_evidence_valid=False,member_count_verified=True,
                                         member_scope_verified=True)
    report = row['metrics'].pop('opportunity')
    report.update(version=cohort.VERSION,observation_cutoff=NOW.isoformat(),
                  origins={'mixed00':str(row['run_id'])})
    row['metrics'][cohort.FIELD]=report
    row['metrics']['continuation_recovery']={'status':'COMPLETE'}
    final = row['metrics']['llm_reranking']
    first = NOW-timedelta(minutes=1)
    expiry = first+timedelta(days=1)
    state = SimpleNamespace(status='DECIDED',evaluation_id=row['run_id'],revision=5,
                          first_seen_at=first,expires_at=expiry)
    final.update(continuation_version=ledger.VERSION,evaluation_id=str(row['run_id']),
        preparation_sha256=digest(report),origins={'mixed00':dict(source_run_id=str(row['run_id']),
        member_revision=3,first_seen_at=first.isoformat(),expires_at=expiry.isoformat())})
    snap = SimpleNamespace(frame=pd.DataFrame([{'token':'mixed00','price':400000000,'mileage':8000.0}]),
        extras={'mixed00':{'url':'https://divar.ir/v/mixed00'}},health={'mixed00':{'outcome':'PROCESSED_OK'}},
        origins={'mixed00':str(row['run_id'])},states={'mixed00':state},stopped={})
    final['delivery_intent']=live.delivery_intent(context)
    live.seal_delivery(final,context,snap)
    return context,row,snap


class LiveGateTests(unittest.TestCase):
    def test_default_and_independent_flags(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(live.requested())
            self.assertFalse(live.send_enabled())
        with patch.dict(os.environ,REPORT,clear=True):
            self.assertTrue(live.send_enabled('DAILY_REPORT'))
            self.assertFalse(live.send_enabled('OPPORTUNITY'))
            self.assertFalse(live.send_enabled('EXTRACTION_CRITICAL'))
        with patch.dict(os.environ,CRITICAL,clear=True):
            self.assertTrue(live.send_enabled('EXTRACTION_CRITICAL'))
            self.assertFalse(live.send_enabled('DAILY_REPORT'))
        with patch.dict(os.environ,OPP,clear=True):
            self.assertTrue(live.send_enabled('OPPORTUNITY'))
            with patch.dict(os.environ,{'OPPORTUNITY_SHADOW_MODE':'true'}):
                self.assertFalse(live.send_enabled('OPPORTUNITY'))
                self.assertTrue(live.send_enabled('DAILY_REPORT'))

    def test_group_only_and_bound_identity(self):
        for kind,ident,expected in [('group',DEST,True),('supergroup',DEST,True),
                                    ('channel',DEST,False),('private',DEST,False),('group','-99',False)]:
            post=Mock(return_value=Mock(status_code=200,json=Mock(return_value=
                {'ok':True,'result':{'type':kind,'id':int(ident)}})))
            self.assertEqual(BaleClient('fixture-token',post=post).verify_group(DEST),expected)
            self.assertTrue(post.call_args.args[0].endswith('/getChat'))
            self.assertFalse(post.call_args.kwargs['allow_redirects'])

    def test_only_new_valid_evaluation_with_intent_can_be_sealed(self):
        with patch.dict(os.environ,OPP,clear=True):
            ctx,row,snapshot = sealed_fixture()
            self.assertTrue(live.sealed_result(row,DEST))
            self.assertFalse(live.sealed_result(row,'-99'))
            proc=row['metrics']['processing']
            proc['member_scope_verified']=False
            self.assertFalse(live.sealed_result(row,DEST))
            proc['member_scope_verified']=True
            proc['recovered']=True
            self.assertFalse(live.sealed_result(row,DEST))
            proc['recovered']=False
            final = row['metrics']['llm_reranking']
            marker = final.pop('delivery_ready')
            self.assertFalse(live.sealed_result(row,DEST))
            final['delivery_intent']=None
            live.seal_delivery(final,ctx,snapshot)
            self.assertNotIn('delivery_ready',final)
            final['delivery_intent']=live.delivery_intent(ctx)
            final['delivery_ready']=marker
            final['decision']['ranked_candidates'][0]['score']=0
            self.assertFalse(live.sealed_result(row,DEST))
            with patch.dict(os.environ,{'OPPORTUNITY_SHADOW_MODE':'true'}):
                self.assertIsNone(live.delivery_intent(ctx))
            ctx.trigger_type='MANUAL'
            self.assertIsNone(live.delivery_intent(ctx))

    def test_fresh_recovered_report_and_actual_post_processing(self):
        with patch.dict(os.environ,OPP,clear=True):
            _,row,_=sealed_fixture()
        report=row['metrics'][cohort.FIELD]
        report['origins']['mixed00']=str(uuid4())
        row['metrics']['post_processing']=dict(recovery_selected=2,recovery_attempted=1,
            recovery_finalized=1,backlog_attempted=4,backlog_finalized=3)
        m=_report_metrics(row)
        self.assertEqual(m['opportunity']['fresh_shortlist'],0)
        self.assertEqual(m['opportunity']['recovered_shortlist'],1)
        self.assertEqual(m['opportunity']['recovered_ranked'],1)
        text='\n'.join(daily_text(DAY,[row],[],shadow=False,late_previous=1))
        self.assertIn('Recovery: انتخاب 2 | تلاش 1 | نهایی با شاهد 1',text)
        self.assertIn('Backlog عمومی بعد از چرخه: تلاش 4 | نهایی 3',text)
        self.assertIn('پس از بستن گزارش تمام شدند: 1',text)


class LiveCases:
    def rows(self):
        rows=list(self.db.execute(select(outbox)).mappings())
        self.db.rollback()
        return rows

    def fake_transport(self, *, group=True):
        client=Mock()
        client.verify_group.return_value=group
        def send(chat,payload):
            self.assertFalse(self.db.in_transaction())
            self.assertEqual(chat,DEST)
            return DeliveryResult('SENT',message_id='123')
        client.send_message.side_effect=send
        self.enterContext(patch.object(live,'BaleClient',return_value=client))
        return client

    def test_report_only_all_missed_closure_idempotence_and_independence(self):
        now=expected_slots(DAY)['00:00']+timedelta(hours=2)
        client=self.fake_transport()
        with patch.dict(os.environ,REPORT,clear=True):
            live.tick(self.db,clock=lambda:now)
            rows=self.rows()
            self.assertEqual(sum(r['event_type']=='DAY_CLOSED' for r in rows),1)
            reports=[r for r in rows if r['event_type']=='DAILY_REPORT']
            self.assertTrue(reports)
            self.assertTrue(all(r['status']=='SENT' for r in reports))
            count=client.send_message.call_count
            self.assertEqual(count,len(reports))
            self.assertIn('MISSED','\n'.join(r['payload'] for r in reports))
            live.tick(self.db,clock=lambda:now+timedelta(minutes=1))
            self.assertEqual(client.send_message.call_count,count)

    def test_disabled_transport_still_closes_and_wrong_group_never_sends(self):
        now=expected_slots(DAY)['00:00']+timedelta(hours=2)
        client=self.fake_transport(group=False)
        with patch.dict(os.environ,dict(REPORT,BALE_ENABLED='false'),clear=True):
            live.tick(self.db,clock=lambda:now)
            client.verify_group.assert_not_called()
        self.assertTrue(any(r['event_type']=='DAILY_REPORT' and r['status']=='PENDING' for r in self.rows()))
        with patch.dict(os.environ,REPORT,clear=True):
            live.tick(self.db,clock=lambda:now)
            client.verify_group.assert_called()
            client.send_message.assert_not_called()
            client.verify_group.return_value=True
            live.tick(self.db,clock=lambda:now)
            self.assertTrue(any(r['event_type']=='DAILY_REPORT' and r['status']=='SENT' for r in self.rows()))

    def test_stale_sending_lease_maintained_even_without_due_payload(self):
        with patch.dict(os.environ,CRITICAL,clear=True):
            box=Outbox(self.db,DEST,clock=lambda:NOW)
            box.reserve_critical(DAY,'fixture','critical',ttl=timedelta(hours=3),authorized=lambda *a:True)
            self.db.execute(update(outbox).values(status='SENDING',attempt_count=1,
                delivery_attempt_id=uuid4(),lease_until=NOW-timedelta(seconds=1),next_attempt_at=None))
            self.db.commit()
            client=self.fake_transport()
            live.tick(self.db,clock=lambda:NOW)
            self.assertEqual(self.rows()[0]['status'],'UNKNOWN')
            client.send_message.assert_not_called()

    def test_mixed_result_reserved_once_and_changed_inputs_cancel_before_network(self):
        with patch.dict(os.environ,OPP,clear=True):
            context,row,snap=sealed_fixture()
            self.db.execute(insert(runs).values(**row))
            self.db.commit()
            box=Outbox(self.db,DEST,clock=lambda:NOW)
            with patch.object(cohort,'load_snapshot',return_value=snap):
                reserved=box.reserve(DAY,context,verify_live=live.verify_run,mixed=True)
                self.assertEqual(sum(r['opportunity_count'] for r in reserved),1)
                self.assertEqual(box.reserve(DAY,context,verify_live=live.verify_run,mixed=True)[0]['id'],reserved[0]['id'])
            snap.frame.loc[0,'price']=410000000
            transport=Mock()
            with patch.object(cohort,'load_snapshot',return_value=snap):
                result=box.dispatch_one(DAY,transport,enabled=live.send_enabled,
                        verify_opportunity=live.verify_part,cancel_unverified=True)
            self.assertEqual(result,'CANCELLED')
            self.assertEqual(self.rows()[0]['opportunity_count'],1)
            transport.assert_not_called()

    def test_math_fallback_uses_same_outbox_without_model_or_score(self):
        with patch.dict(os.environ,dict(OPP,OPPORTUNITY_LLM_ENABLED='false',
                OPPORTUNITY_LLM_PROVIDER_APPROVED='false',DAILY_REPORT_SEND_ENABLED='false'),clear=True):
            context,row,snap=sealed_fixture()
            report=row['metrics'][cohort.FIELD]
            report['shortlist'][0]['economics'].update(strict=False,paths=['RELATIVE'])
            final=row['metrics']['llm_reranking']
            final.pop('delivery_ready')
            final.update(status='FAILED',decision=None,fallback_ids=['c01'],
                         reason='UNAVAILABLE',preparation_sha256=digest(report))
            snap.states['mixed00'].reason='MATH_FALLBACK'
            live.seal_delivery(final,context,snap)
            self.assertTrue(live.sealed_result(row,DEST))
            self.db.execute(insert(runs).values(**row))
            self.db.commit()
            client=self.fake_transport()
            with patch.object(cohort,'load_snapshot',return_value=snap):
                live.tick(self.db,clock=lambda:NOW)
                live.tick(self.db,clock=lambda:NOW+timedelta(minutes=1))
            messages=[r for r in self.rows() if r['event_type']=='OPPORTUNITY']
            self.assertEqual(len(messages),1)
            self.assertEqual(messages[0]['status'],'SENT')
            self.assertIn('علمی و ریاضی',messages[0]['payload'])
            self.assertNotIn('fixture-model',messages[0]['payload'])
            self.assertNotIn('امتیاز نسبی پیگیری',messages[0]['payload'])
            client.send_message.assert_called_once()

    def test_reservation_ack_loss_never_dispatches_in_same_tick(self):
        with patch.dict(os.environ,dict(OPP,DAILY_REPORT_SEND_ENABLED='false'),clear=True):
            context,row,snap=sealed_fixture()
            self.db.execute(insert(runs).values(**row))
            self.db.commit()
            client=self.fake_transport()
            commit=self.db.commit
            def lose_ack():
                commit()
                raise OSError('synthetic lost reservation acknowledgement')
            with patch.object(cohort,'load_snapshot',return_value=snap), patch.object(self.db,'commit',side_effect=lose_ack):
                with self.assertRaises(ReservationUnconfirmed):
                    live.tick(self.db,clock=lambda:NOW)
            client.send_message.assert_not_called()
            self.assertEqual(self.rows()[0]['status'],'PENDING')
            with patch.object(cohort,'load_snapshot',return_value=snap):
                live.tick(self.db,clock=lambda:NOW+timedelta(minutes=1))
            self.assertEqual(client.send_message.call_count,1)

    def test_closure_waits_for_failed_reservation_until_next_tick(self):
        # A terminal midnight run and a previously valid opportunity.
        # The temporary reserve failure must not permanently close the day.
        now=expected_slots(DAY)['00:00']+timedelta(minutes=15)
        with patch.dict(os.environ,OPP,clear=True):
            context,row,snap=sealed_fixture()
            self.db.execute(insert(runs).values(**row))
            _,last=fixture('closing',n=0,slot='00:00',shadow=True)
            last.update(scheduled_slot=last['scheduled_slot'].astimezone(timezone.utc),
                        started_at=now-timedelta(minutes=2),crawl_finished_at=now-timedelta(minutes=1),
                        process_finished_at=now,finished_at=now)
            self.db.execute(insert(runs).values(**last))
            self.db.commit()
            client=self.fake_transport()
            with patch.object(Outbox,'reserve',side_effect=RuntimeError('temporary reservation failure')):
                live.tick(self.db,clock=lambda:now)
            self.assertFalse(any(r['event_type']=='DAY_CLOSED' for r in self.rows()))
            client.send_message.assert_not_called()
            with patch.object(cohort,'load_snapshot',return_value=snap):
                live.tick(self.db,clock=lambda:now+timedelta(minutes=1))
            rows=self.rows()
            self.assertTrue(any(r['event_type']=='OPPORTUNITY' and r['status']=='SENT' for r in rows))
            self.assertTrue(any(r['event_type']=='DAY_CLOSED' for r in rows))
            self.assertTrue(any(r['event_type']=='DAILY_REPORT' and r['status']=='SENT' for r in rows))

    def test_closure_deadline_reports_unreserved_sealed_result(self):
        now=expected_slots(DAY)['00:00']+live.CLOSING_GRACE
        with patch.dict(os.environ,OPP,clear=True):
            _,row,_=sealed_fixture()
            self.db.execute(insert(runs).values(**row))
            self.db.commit()
            self.fake_transport()
            live.tick(self.db,clock=lambda:now)
            rows=self.rows()
            self.assertTrue(any(r['event_type']=='DAY_CLOSED' for r in rows))
            text='\n'.join(r['payload'] for r in rows if r['event_type']=='DAILY_REPORT')
            self.assertIn('نتیجه معتبر ارسال‌پذیر بدون رزرو: 1 نوبت',text)

    def test_independent_expired_card_does_not_cancel_next_card(self):
        with patch.dict(os.environ,OPP,clear=True):
            context,row,_=sealed_fixture()
            self.db.execute(insert(runs).values(**row))
            self.db.commit()
            box=Outbox(self.db,DEST,clock=lambda:NOW)
            box._begin(DAY)
            box._add(DAY,'OPPORTUNITY',context.run_id,[
                (('expired',),'expired card',NOW-timedelta(seconds=1)),
                (('fresh',),'fresh card',NOW+timedelta(minutes=1))],
                NOW,run_id=context.run_id,selection={'independent_parts':True})
            self.db.commit()
            transport=Mock(return_value=DeliveryResult('SENT',message_id='123'))
            self.assertEqual(box.dispatch_one(DAY,transport,enabled=live.send_enabled,
                        verify_opportunity=lambda *a:True,cancel_unverified=True),'SENT')
            self.assertEqual({r['candidate_tokens'][0]:r['status'] for r in self.rows()},
                             {'expired':'EXPIRED','fresh':'SENT'})
            transport.assert_called_once_with(DEST,'fresh card')

    def test_mixed_result_poll_dispatch_without_replay(self):
        with patch.dict(os.environ,dict(OPP,DAILY_REPORT_SEND_ENABLED='false'),clear=True):
            context,row,snap=sealed_fixture()
            self.db.execute(insert(runs).values(**row))
            self.db.commit()
            client=self.fake_transport()
            with patch.object(cohort,'load_snapshot',return_value=snap):
                live.tick(self.db,clock=lambda:NOW)
                live.tick(self.db,clock=lambda:NOW+timedelta(minutes=1))
            messages=[r for r in self.rows() if r['event_type']=='OPPORTUNITY']
            self.assertEqual(len(messages),1)
            self.assertEqual(messages[0]['status'],'SENT')
            self.assertEqual(client.send_message.call_count,1)


class SQLiteLiveTests(LiveCases,unittest.TestCase):
    def setUp(self):
        phase7.SQLiteLedgerTests.setUp(self)
        operational_metadata.create_all(self.engine)


@unittest.skipUnless(os.getenv('PHASE1A_POSTGRES_OPT_IN')=='1','PostgreSQL not explicitly requested (--postgres)')
class PostgreSQLLiveTests(LiveCases,unittest.TestCase):
    def setUp(self):
        phase7.PostgreSQLLedgerTests.setUp(self)
