"""Continuation PG gates: exact 004/005 DDL in disposable schema; no HTTP.

Use python tests/run_phase1a_tests.py --postgres. Concurrency tests exercise the
real ledger transactions with synthetic prepared inputs, not scientific parity.
"""
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4
from pathlib import Path
from types import SimpleNamespace
import importlib

if os.getenv('PHASE1A_ISOLATED_TEST') != '1':
    raise unittest.SkipTest('Use the isolated project runner')

from sqlalchemy import insert, select, update, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session
from core.models import RawListing, ProcessedListing
from core.operational_models import cycle_runs as runs
from opportunities import continuation_ledger as ledger, continuation_recovery as recovery
from opportunities.continuation_members import M, read_state
from opportunities.continuation_state import ContinuationUnavailable as Error
from opportunities import reranker as llm
from tasks.cycle_tracking import RunContext
import test_worker_run_tracking as pg
import test_opportunity_continuation_ledger as base
import test_opportunity_continuation_prepare as prep
from test_llm_reranker import fixture as request_fixture, response

MIGRATIONS = Path(__file__).resolve().parents[1] / 'migrations'


class AtomicRecoveryCases:
    def fixture(self):
        with patch('pipeline.AICritic'):
            processor = importlib.import_module('tasks.process_batch')
        now = datetime.now(timezone.utc).replace(microsecond=0)-timedelta(minutes=1)
        old_time = now-timedelta(hours=3)
        old = self.source(old_time,1,partial=True)
        host = self.source(now,0)
        self.add(old,'old',old_time)
        self.db.execute(insert(RawListing).values(token='old',raw_json='{}',
                                                 is_processed=0,crawled_at=old_time))
        self.db.commit()
        return processor,old,RunContext(host[0],host[1],None,'MANUAL')

    def recover(self,processor,context,mode):
        def fake(db,*,batch_size,metrics,tokens):
            self.assertEqual(tokens,['old'])
            metrics.health_monitor.record_extraction('old',{}, {'publish_date':'1405-06-01'})
            db.execute(insert(ProcessedListing).values(token='old',created_at=datetime.now(timezone.utc),
                         status='PROCESSED_OK',is_valid_ad=1,is_real_price=1))
            db.execute(update(RawListing).where(RawListing.token=='old').values(is_processed=1))
            commit = db.commit
            def fault():
                if mode == 'ack':
                    commit()
                    raise OSError('synthetic lost COMMIT acknowledgement')
                if mode == 'before':
                    # PG: close the actual driver before COMMIT reaches server.
                    if db.get_bind().dialect.name == 'postgresql':
                        db.connection().connection.driver_connection.close()
                    raise OSError('synthetic disconnect before COMMIT')
                commit()
            with patch.object(db,'commit',side_effect=fault):
                processor._commit_terminal(db,'old',metrics)
            if mode == 'crash':
                raise SystemExit('synthetic process exit immediately after terminal commit')
            metrics.note('ai_finalized',('old',))
            return 1
        return recovery.recover_pending(self.db,context,fake,batch_size=1,max_batches=1)

    def verify_atomic(self,old,context,committed):
        # New session after interruption; never use ORM's cached state.
        self.db.rollback()
        with Session(self.engine) as db:
            flag = db.execute(select(RawListing.is_processed).where(RawListing.token=='old')).scalar_one()
            result = db.get(ProcessedListing,'old')
            src = db.execute(select(runs).where(runs.c.run_id==old[0])).mappings().one()
            proof = src['metrics'].get(recovery.EVIDENCE,{}).get('old')
            self.assertEqual(flag,1 if committed else 0)
            self.assertEqual(result is not None,committed)
            self.assertEqual(proof is not None,committed)
            self.assertEqual(src['run_status'],'PARTIAL')
            if committed:
                self.assertTrue(proof['atomic_terminal_commit'])
                self.assertEqual(proof['recovery_run_id'],str(context.run_id))
                member = db.execute(select(M).where(M.c.token=='old')).mappings().one()
                canonical,outcome = recovery.canonical_rows(db,['old'])['old']
                self.assertEqual(outcome,'PROCESSED_OK')
                self.assertIsNotNone(recovery.member_health(db,member,src,canonical,outcome))

    def test_processor_exception_escaping_recovery_stops_pass(self):
        from tasks.cycle_tracking import CompletionUnconfirmed
        from opportunities import continuation_cohort as cohort
        processor,old,context = self.fixture()
        with patch.object(cohort,'prepare') as prepare:
            with self.assertRaisesRegex(CompletionUnconfirmed,'RECOVERY_PROCESSOR_OUTCOME_UNCONFIRMED'):
                cohort.prepare_cycle(self.db,context,
                    lambda *a,**kw: (_ for _ in ()).throw(RuntimeError('synthetic processor failure')),
                    batch_size=1)
        prepare.assert_not_called()
        self.verify_atomic(old,context,False)

    def test_crash_after_terminal_commit_preserves_witness(self):
        processor,old,context = self.fixture()
        with self.assertRaises(SystemExit):
            self.recover(processor,context,'crash')
        self.verify_atomic(old,context,True)

    def test_ack_loss_does_not_mark_raw_failed_or_replay(self):
        processor,old,context = self.fixture()
        with self.assertRaises(processor.RecoveryCommitUnconfirmed):
            self.recover(processor,context,'ack')
        self.verify_atomic(old,context,True)
        with self.assertRaises(Error):
            self.recover(processor,context,'ack')
        self.verify_atomic(old,context,True)

    def test_disconnect_before_commit_rolls_back_both(self):
        processor,old,context = self.fixture()
        with self.assertRaises(processor.RecoveryCommitUnconfirmed):
            self.recover(processor,context,'before')
        self.verify_atomic(old,context,False)

    def test_actual_local_rejection_commit_preserves_witness(self):
        processor,old,context=self.fixture()
        def local(db,**kwargs):
            with patch.object(processor,'extract_raw_cleaned_features',
                    return_value={'title':'invalid','price':1}), patch.object(
                    processor,'validate_pre_conditions',return_value=(False,'INVALID_PRICE_RANGE')), patch.object(
                    processor,'ai_client') as ai:
                count=processor.run_processing_cycle(db,**kwargs)
                ai.analyze_batch.assert_not_called()
                return count
        recovery.recover_pending(self.db,context,local,batch_size=1,max_batches=1)
        with Session(self.engine) as db:
            src=db.execute(select(runs).where(runs.c.run_id==old[0])).mappings().one()
            proof=src['metrics'][recovery.EVIDENCE]['old']
            self.assertTrue(proof['atomic_terminal_commit'])
            self.assertEqual(proof['outcome'],'LOCAL_REJECTED')
            self.assertEqual(db.get(RawListing,'old').is_processed,1)
            self.assertEqual(db.get(ProcessedListing,'old').status,'INVALID_PRICE_RANGE')

    def test_actual_ai_commit_ack_loss_does_not_set_raw_minus_one(self):
        processor,old,context=self.fixture()
        fields=dict(token='old',corrected_brand='Honda',corrected_model='Click 150',
            is_valid_ad=True,confidence_score=.99,is_system_guess_correct=True,is_copy=False,
            seller_type='private',technical_score=4,is_real_price=True)
        for flag in ('clean accessories new_consumables first_owner white_doc full_docs incomplete_docs '
                     'insurance accident engine_issue installment swap urgent service new').split():
            fields['flag_'+flag]=False
        def ai_path(db,**kwargs):
            commit=db.commit
            def ack_lost():
                commit()
                raise OSError('synthetic lost ACK')
            with patch.object(processor,'extract_raw_cleaned_features',return_value=dict(
                    title='Honda',description='',brand_model_raw='Honda',engine_volume=150,mileage=5000,price=180000000)), \
                 patch.object(processor,'validate_pre_conditions',return_value=(True,None)), \
                 patch.object(processor,'engine') as rules, \
                 patch.object(processor,'normalize_ai_output',return_value=('Honda','Click 150')), \
                 patch.object(processor,'get_mileage_bucket',return_value=2), \
                 patch.object(processor,'ai_client') as ai, \
                 patch.object(db,'commit',side_effect=ack_lost):
                rules.rule_engine_guess.return_value=('Honda','Click 150')
                ai.analyze_batch.return_value=SimpleNamespace(results=[SimpleNamespace(**fields)])
                return processor.run_processing_cycle(db,**kwargs)
        with self.assertRaises(processor.RecoveryCommitUnconfirmed):
            recovery.recover_pending(self.db,context,ai_path,batch_size=1,max_batches=1)
        self.verify_atomic(old,context,True)

    def test_witness_write_failure_rolls_back_canonical(self):
        processor,old,context = self.fixture()
        real = recovery.atomic_member_evidence
        def fail_after_write(*args,**kwargs):
            real(*args,**kwargs)
            raise Error('synthetic evidence failure')
        with patch.object(recovery,'atomic_member_evidence',side_effect=fail_after_write):
            with self.assertRaises(processor.RecoveryCommitUnconfirmed):
                self.recover(processor,context,'normal')
        self.verify_atomic(old,context,False)


class SQLiteAtomicRecoveryTests(AtomicRecoveryCases,unittest.TestCase):
    host=base.LedgerTests.host
    source=prep.PreparationTests.source
    add=prep.PreparationTests.add
    def setUp(self):
        base.LedgerTests.setUp(self)
        RawListing.__table__.create(self.engine)
        ProcessedListing.__table__.create(self.engine)


@unittest.skipUnless(pg.PG_OPT_IN,'PostgreSQL not explicitly requested (--postgres)')
class PostgreSQLContinuationTests(AtomicRecoveryCases,unittest.TestCase):
    host=base.LedgerTests.host
    source=prep.PreparationTests.source
    add=prep.PreparationTests.add
    member=base.LedgerTests.member
    state=base.LedgerTests.state
    marker=base.LedgerTests.marker

    def setUp(self):
        pg.PostgreSQLTrackingTests.setUp(self)
        ProcessedListing.__table__.create(self.engine)
        for name in ('004_opportunity_continuation_members.sql','005_continuation_shortlist_state.sql'):
            script=(MIGRATIONS/name).read_text(encoding='utf-8').replace('public.',f'"{self.schema}".')
            pg._apply_sql(self.engine,script)

    def test_actual_migrations_and_constraints(self):
        flags=dict(WORKER_RUN_TRACKING_ENABLED='true',WORKER_PROCESSING_TRACKING_ENABLED='true',
            WORKER_FRESH_FIRST_ENABLED='true',DIVAR_HEALTH_MONITORING_ENABLED='true',
            WORKER_ENRICHMENT_ENABLED='true',OPPORTUNITY_ENABLED='true',
            OPPORTUNITY_SHADOW_MODE='true',OPPORTUNITY_LLM_ENABLED='false',
            OPPORTUNITY_SEND_ENABLED='false')
        with patch.dict(os.environ,flags):
            recovery.preflight(self.db)
        h=self.host()
        self.add(h,'legacy',base.NOW,legacy=True)
        a=self.member(h,'ready',base.ready())
        self.db.execute(update(M).where(M.c.token=='ready').values(opportunity_status='NOT_SHORTLISTED'))
        self.db.commit()
        self.assertEqual(self.state('ready').status,'NOT_SHORTLISTED')
        with self.assertRaises(IntegrityError):
            self.db.execute(update(M).where(M.c.token=='ready').values(opportunity_status='RESERVED'))
        self.db.rollback()
        row=self.db.execute(select(M).where(M.c.token=='legacy')).mappings().one()
        self.assertIsNone(read_state(self.db,row))
        self.db.rollback()
        names=set(self.db.execute(text("SELECT conname FROM pg_constraint WHERE conrelid = "
            "to_regclass(:relation) AND convalidated"),{'relation':self.schema+'.worker_cycle_members'}).scalars())
        self.assertIn('ck_worker_member_opportunity_state_v2',names)
        self.assertNotIn('ck_worker_member_opportunity_state',names)

    def test_two_hosts_one_member_only_one_reserves_and_completes(self):
        config=llm.Config()
        req,mapping=llm.build_request(*request_fixture(1),config)
        token=next(iter(mapping.values()))
        old=self.host(base.NOW-timedelta(hours=3),partial=True)
        a=self.member(old,token,base.ready(base.NOW-timedelta(hours=3),base.NOW))
        hosts=[self.host(),self.host()]
        frozen=base.reference()
        barrier=Barrier(2)
        def reserve(h):
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                try:
                    ledger.begin_write(db)
                    result=ledger.reserve(db,*h,[a],req,mapping,frozen,config,base.NOW,
                                           extra_attempts=ledger.APPROVED_EXTRA_ATTEMPTS)
                    db.commit()
                    return h,result
                except Error:
                    db.rollback()
                    return h,None
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes=list(pool.map(reserve,hosts))
        winners=[(h,m) for h,m in outcomes if m is not None]
        self.assertEqual(len(winners),1)
        h,marker=winners[0]
        self.assertEqual(self.state(token).evaluation_id,h[0])
        for loser,m in outcomes:
            if m is None:
                self.assertIsNone(self.marker(loser))
        barrier=Barrier(2)
        now=base.NOW+timedelta(seconds=10)
        def complete(_):
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                try:
                    ledger.begin_write(db)
                    final=ledger.complete_reply(db,*h,marker,llm.Reply('OK',response(req),100,32000),
                                                 req,frozen,config,now,now,latency_seconds=1)
                    db.commit()
                    return final['status']
                except Error:
                    db.rollback()
                    return 'REFUSED'
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(complete,range(2))),['REFUSED','VALID'])
        self.assertEqual(self.state(token).status,'DECIDED')
        self.assertEqual(self.marker(h)['usage']['output_tokens'],32000)

    def test_two_sources_reservation_disconnect_rolls_back_all(self):
        config=llm.Config()
        req,mapping=llm.build_request(*request_fixture(2),config)
        host=self.host()
        old=self.host(base.NOW-timedelta(hours=3),partial=True)
        tokens=list(mapping.values())
        bindings=[self.member(old,tokens[0],base.ready(base.NOW-timedelta(hours=3),base.NOW)),
                  self.member(host,tokens[1],base.ready())]
        ledger.begin_write(self.db)
        ledger.reserve(self.db,*host,bindings,req,mapping,base.reference(),config,base.NOW,
                       extra_attempts=ledger.APPROVED_EXTRA_ATTEMPTS)
        self.db.connection().connection.driver_connection.close()
        with self.assertRaises(DBAPIError):
            self.db.commit()
        self.db.invalidate()
        self.assertIsNone(self.marker(host))
        for b in bindings:
            self.assertEqual(self.state(b.token),b.state)

    def test_unknown_reservation_ack_across_two_sources_no_new_reservation(self):
        config=llm.Config()
        req,mapping=llm.build_request(*request_fixture(2),config)
        h=self.host()
        old=self.host(base.NOW-timedelta(hours=3),partial=True)
        tokens=list(mapping.values())
        bindings=[self.member(old,tokens[0],base.ready(base.NOW-timedelta(hours=3),base.NOW)),
                  self.member(h,tokens[1],base.ready())]
        ledger.begin_write(self.db)
        marker=ledger.reserve(self.db,*h,bindings,req,mapping,base.reference(),config,base.NOW,
                              extra_attempts=ledger.APPROVED_EXTRA_ATTEMPTS)
        # Server committed, caller loses acknowledgement.
        commit=self.db.commit
        def lost_ack():
            commit()
            raise OSError('synthetic lost ACK')
        with patch.object(self.db,'commit',side_effect=lost_ack):
            with self.assertRaises(OSError):
                self.db.commit()
        self.db.invalidate()
        self.assertEqual(self.marker(h),marker)
        successor=self.host(base.NOW+timedelta(minutes=1))
        ledger.begin_write(self.db)
        with self.assertRaises(Error):
            ledger.reserve(self.db,*successor,bindings,req,mapping,base.reference(base.NOW+timedelta(minutes=1)),
                           config,base.NOW+timedelta(minutes=1))
        self.db.rollback()
        self.assertIsNone(self.marker(successor))
        for b in bindings:
            self.assertEqual(self.state(b.token).status,'RESERVED')


    def test_real_mixed_preparation_and_dispatch_race(self):
        """Actual scientific/price/request functions; only HTTP is simulated."""
        from unittest.mock import Mock
        from datetime import time
        from zoneinfo import ZoneInfo
        import json
        from tasks import processing_tracking as pt, extraction_health as health
        from opportunities import continuation_cohort as cohort, continuation_dispatch as dispatch, market as m, enrichment as en
        import test_incremental_enrichment as sci
        import test_worker_processing_tracking as proc
        from test_opportunity_market import create_market_tables, fixture, seed
        from test_opportunity_detector import KEY
        self.enterContext(patch.dict(os.environ,{
            'WORKER_ENRICHMENT_ENABLED':'true','OPPORTUNITY_ENABLED':'true',
            'OPPORTUNITY_LLM_ENABLED':'true','OPPORTUNITY_LLM_PROVIDER_APPROVED':'true',
            'OPPORTUNITY_SHADOW_MODE':'true','OPPORTUNITY_SEND_ENABLED':'false',
            'OPPORTUNITY_LOCAL_MARKET_ENABLED':'false',
            'OPPORTUNITY_WATCHLIST':'[{"motorcycle_model_id":7,"model_variant":"DEFAULT","cities":["تهران"]}]'}))
        sci.EnrichmentDBCases.setup_pin(self)
        create_market_tables(self.engine)
        # Reuse the repository's genuine tracked crawler/finalization fixtures.
        self.outcome=lambda *a,**kw: proc.ProcessingCases.outcome(self,*a,**kw)
        def natural(token, *, complete=True):
            ctx=proc.ProcessingCases.new_run(self,(token,),complete=complete)
            if not complete:
                row=proc.ProcessingCases.read(self,ctx)[0]
                self.db.execute(update(runs).where(runs.c.run_id==ctx.run_id).values(
                    completion_reason='PAGE_LIMIT',metrics=dict(row['metrics'],
                    detail_transient_unresolved=2,unaccounted_tokens=2)))
                self.db.commit()
            sci.EnrichmentDBCases.populated(self,token,real_brand='Honda',title='هوندا کلیک اصل',price=180000000)
            self.db.execute(update(ProcessedListing).where(ProcessedListing.token==token).values(
                city='تهران',document_status='کامل',flag_swap=0,flag_incomplete_docs=0))
            self.db.commit()
            metrics=pt.ProcessingMetrics()
            metrics.health_monitor=health.HealthMonitor()
            metrics.health_monitor.record_extraction(token,{'missing':[]},{'publish_date':'1405-06-01'})
            proc.ProcessingCases.finish(self,ctx,metrics=metrics)
            return ctx
        old=natural('old-ready')
        host=natural('Fresh-ready',complete=False)
        # Reproduce a DB collation returning a different order than Python,
        # while retaining the real SQL query, values and column dtypes.
        read_frame = en._read_canonical_frame
        def db_order(*args, **kwargs):
            return read_frame(*args, **kwargs).sort_values('token', ascending=False).reset_index(drop=True)
        self.enterContext(patch.object(en, '_read_canonical_frame', side_effect=db_order))
        row=proc.ProcessingCases.read(self,host)[0]
        self.assertEqual(row['run_status'],'PARTIAL')
        self.assertEqual(row['crawl_status'],'PARTIAL')
        self.assertFalse(row['metrics']['processing']['crawl_evidence_valid'])
        self.assertTrue(row['metrics']['processing']['member_scope_verified'])
        history,surface=fixture(KEY,row['operational_day']-timedelta(days=2))
        seed(self.db,history,surface)
        unused=Mock(side_effect=AssertionError('already processed member cannot be reprocessed'))
        old_tokens,_=recovery.recover_pending(self.db,host,unused,batch_size=2,max_batches=1)
        unused.assert_not_called()
        self.assertIn('old-ready',old_tokens)
        barrier=Barrier(2)
        def prepare(_):
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                try:
                    return cohort.prepare(db,host,old_tokens)
                except Error:
                    db.rollback()
                    return None
        with patch.object(m, 'MAX_HISTORY_ROWS', 0), ThreadPoolExecutor(max_workers=2) as pool:
            outcomes=list(pool.map(prepare,range(2)))
        reports=[v for v in outcomes if v is not None]
        self.assertEqual(len(reports),1,outcomes)
        report=reports[0]
        self.assertEqual(report['status'],'COMPLETE',report)
        self.assertEqual(report['science_tokens'], ['Fresh-ready','old-ready'])
        self.assertEqual({c['token'] for c in report['shortlist']},{'old-ready','Fresh-ready'})
        self.assertEqual(report['origins']['old-ready'],str(old.run_id))
        self.assertTrue(report['groups'])
        self.assertTrue(all(v == {'status':'UNAVAILABLE'} for v in report['groups'].values()))
        barrier=Barrier(2)
        calls=[]
        def rank(_):
            with Session(self.engine) as db:
                def transport(request,model,config):
                    self.assertFalse(db.in_transaction())
                    # Read the durable reservation through another connection.
                    with Session(self.engine) as reader:
                        metrics=reader.execute(select(runs.c.metrics).where(runs.c.run_id==host.run_id)).scalar_one()
                        self.assertEqual(metrics['llm_reranking']['status'],'REQUEST_RESERVED')
                    # A published price update during transport must not reject the recommendation.
                    with Session(self.engine) as writer:
                        writer.execute(update(m.S).where(m.S.c.id==surface['id']).values(price_mid=201000000))
                        writer.commit()
                    calls.append(model)
                    return llm.Reply('OK',response(request),100,100)
                barrier.wait(timeout=5)
                return dispatch.run_shadow(db,host,config=llm.Config(),transport=transport)
        with patch.object(cohort,'scientific_inputs',side_effect=AssertionError('science repeated')), \
                patch('opportunities.enrichment._load_reference',side_effect=AssertionError('reference decoded again')), \
                ThreadPoolExecutor(max_workers=2) as pool:
            outcomes=list(pool.map(rank,range(2)))
        self.assertEqual(len(calls),1,outcomes)
        self.assertTrue(any(v['status']=='VALID' for v in outcomes),outcomes)
        self.assertEqual(self.state('old-ready').status,'DECIDED')
        self.assertEqual(self.state('Fresh-ready').status,'DECIDED')
        self.assertEqual(report['shortlist'][0]['economics']['cell']['price_mid'],200000000)
