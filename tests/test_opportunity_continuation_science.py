"""Full-checkout acceptance tests; use the existing isolated runner."""
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from types import SimpleNamespace
from uuid import uuid4
if os.getenv('PHASE1A_ISOLATED_TEST') != '1':
    raise unittest.SkipTest('Use the isolated project runner')
import pandas as pd
from sqlalchemy import insert, select
from core.models import RawListing, ProcessedListing
from core.operational_models import cycle_runs as runs
from opportunities import continuation_cohort as c, continuation_recovery as r, enrichment as en
from opportunities.continuation_members import M
from opportunities.continuation_state import ContinuationUnavailable as Error
from tasks.cycle_tracking import RunContext
import test_incremental_enrichment as scientific
import test_opportunity_continuation_prepare as base


class ScientificMixedTests(unittest.TestCase):
    def test_real_science_union_and_subset_parity(self):
        # One canonical dataframe as in the actual combined SELECT. Keep exact
        # projected dtype/null/order when slicing to source cohorts.
        original = scientific.frame(scientific.ad('a'),scientific.ad('b',real_brand='Kavir',is_copy=1,
            title='کلیک طرح ABS',price=70000000),scientific.ad('c',production_year=None,
            technical_score=None,engine_condition=None),scientific.ad('d',title='هوندا کلیک اصل'))
        ref = scientific.bundle()
        origins = {'a':'old','b':'fresh','c':'old','d':'fresh'}
        snap = c.Snapshot({},origins,original,{}, {},(),{})
        actual, evidence = c.scientific_inputs(snap,ref)
        pd.testing.assert_frame_equal(actual,scientific.canonical_apply(original,ref),check_exact=True)
        for source in ('old','fresh'):
            idx = [i for i,t in enumerate(original['token']) if origins[t]==source]
            subset = original.iloc[idx].reset_index(drop=True)
            expected, separate = en.enrich_listings(subset,ref)
            pd.testing.assert_frame_equal(actual.iloc[idx].reset_index(drop=True),expected,check_exact=True)
            self.assertEqual({t:evidence[t] for t in subset['token']},separate)


class RecoveryDBTests(unittest.TestCase):
    setUp = base.PreparationTests.setUp
    host = base.PreparationTests.host
    source = base.PreparationTests.source
    row = base.PreparationTests.row
    add = base.PreparationTests.add
    state = base.PreparationTests.state

    def test_same_child_recovery_and_durable_health(self):
        RawListing.__table__.create(self.engine)
        ProcessedListing.__table__.create(self.engine)
        now = datetime.now(timezone.utc).replace(microsecond=0)-timedelta(minutes=1)
        old_time = now-timedelta(hours=3)
        old = self.source(old_time,2,partial=True)
        host = self.source(now,0)
        self.add(old,'old-a',old_time)
        self.add(old,'old-b',old_time)
        for token in ('old-a','old-b'):
            self.db.execute(insert(RawListing).values(token=token,raw_json='{}',is_processed=0,crawled_at=old_time))
        self.db.commit()
        context = RunContext(host[0],host[1],None,'MANUAL')
        calls = []
        def processor(db, *, batch_size, metrics, tokens):
            from sqlalchemy import update
            calls.append(tuple(tokens))
            self.assertFalse(db.in_transaction())
            for token in tokens:
                metrics.health_monitor.record_extraction(token,{}, {'publish_date':'1405-06-01'})
                db.execute(insert(ProcessedListing).values(token=token,created_at=datetime.now(timezone.utc),
                    status='PROCESSED_OK',is_valid_ad=1,is_real_price=1))
                db.execute(update(RawListing).where(RawListing.token==token).values(is_processed=1))
                from tasks.process_batch import _commit_terminal
                _commit_terminal(db,token,metrics)
                metrics.note('ai_finalized',(token,))
            return len(tokens)
        original_metrics = self.row(old[0])['metrics']['processing']
        self.db.rollback()
        chosen, attempted = r.recover_pending(self.db,context,processor,batch_size=1,max_batches=1)
        self.assertEqual(chosen,('old-a',))
        self.assertEqual(attempted,{'old-a'})
        self.assertEqual(calls,[('old-a',)])
        source = self.row(old[0])
        self.assertEqual(source['run_status'],'PARTIAL')
        self.assertEqual(source['metrics']['processing'],original_metrics)
        self.assertIn('old-a',source['metrics'][r.EVIDENCE])
        self.assertEqual(self.db.execute(select(M.c.processing_status).where(M.c.token=='old-a')).scalar_one(),'PENDING')
        self.db.rollback()
        with self.assertRaises(Error):
            r.recover_pending(self.db,context,processor,batch_size=1,max_batches=1)
        self.assertEqual(len(calls),1)

    def test_backlog_excludes_open_review_members_only_in_new_mode(self):
        from tasks.processing_selection import pending_tokens
        from opportunities.continuation_state import new_member
        RawListing.__table__.create(self.engine)
        now = datetime.now(timezone.utc)-timedelta(minutes=1)
        host = self.source(now,3)
        self.add(host,'open',now)
        self.add(host,'expired',now-timedelta(days=2))
        self.add(host,'legacy',now,legacy=True)
        for token, seen in [('open',now),('expired',now-timedelta(days=2)),('legacy',now)]:
            self.db.execute(insert(RawListing).values(token=token,raw_json='{}',is_processed=0,crawled_at=seen))
        self.db.commit()
        self.assertEqual(set(pending_tokens(self.db)),{'open','expired','legacy'})
        self.assertEqual(set(pending_tokens(self.db,exclude_open_opportunities=True)),{'expired','legacy'})

    def test_actual_mixed_sql_projection_and_broken_member_isolation(self):
        RawListing.__table__.create(self.engine)
        ProcessedListing.__table__.create(self.engine)
        now = datetime.now(timezone.utc).replace(microsecond=0)
        old_time = now-timedelta(hours=3)
        old = self.source(old_time,2,partial=True,
            evidence_map={'old-good':base.evidence('PROCESSED_OK',old_time)})
        host = self.source(now,1,evidence_map={'fresh':base.evidence('PROCESSED_OK',now)})
        self.add(old,'old-good',old_time-timedelta(minutes=1),outcome='PROCESSED_OK')
        self.add(old,'broken',old_time,outcome='PROCESSED_OK')
        self.add(host,'fresh',now-timedelta(minutes=1),outcome='PROCESSED_OK')
        for token, seen, score in [('old-good',old_time-timedelta(minutes=1),None),
                                   ('fresh',now-timedelta(minutes=1),5)]:
            self.db.execute(insert(RawListing).values(token=token,raw_json='{}',is_processed=1,crawled_at=seen))
            self.db.execute(insert(ProcessedListing).values(token=token,created_at=seen,
                status='PROCESSED_OK',is_valid_ad=1,is_real_price=1,technical_score=score))
        self.db.commit()
        snap = c.load_snapshot(self.db,self.row(host[0]),('old-good','broken'),now)
        self.assertEqual(list(snap.frame['token']),['fresh','old-good'])
        self.assertEqual(snap.stopped,{'broken':'CANONICAL_OUTCOME_UNVERIFIED'})
        self.assertEqual(snap.origins['old-good'],str(old[0]))
        self.assertEqual(list(snap.frame.columns),list(en.canonical_columns(True)))
        self.assertTrue(pd.isna(snap.frame.iloc[1]['technical_score']))
        c.compare_snapshots(snap,c.load_snapshot(self.db,self.row(host[0]),('old-good','broken'),now))
        self.db.rollback()
