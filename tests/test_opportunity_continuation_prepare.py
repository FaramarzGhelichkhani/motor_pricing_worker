"""Bounded recovery and mixed-cohort contracts; disposable SQLite only."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4
import os
import pandas as pd
from sqlalchemy import select, insert, update
from core.operational_models import cycle_runs as runs
from opportunities import continuation_recovery as r, continuation_cohort as c
from opportunities.continuation_members import M, read_state, values
from opportunities.continuation_state import new_member, transition, ContinuationUnavailable as Error
import test_opportunity_continuation_ledger as base

NOW = base.NOW


def health(evidence=None, *, severity='INSUFFICIENT_DATA'):
    return dict(collection_complete=True, cohort_evidence_valid=True,
                assessment={'severity':severity}, member_evidence=evidence or {})


def evidence(outcome, when=NOW, signals=()):
    return dict(outcome=outcome,last_at=when.isoformat(),last_signals=list(signals))


class PreparationTests(TestCase):
    setUp = base.LedgerTests.setUp
    host = base.LedgerTests.host
    state = base.LedgerTests.state

    def source(self, when=NOW, count=0, *, partial=False, evidence_map=None):
        rid, owner = self.host(when,partial=partial)
        metrics = dict(processing=dict(recovered=False,crawl_evidence_valid=True,
            member_count_verified=True,member_count=count), inserted_tokens=count,
            health=health(evidence_map))
        self.db.execute(update(runs).where(runs.c.run_id==rid).values(
            completion_reason='PAGE_LIMIT',metrics=metrics))
        self.db.commit()
        return rid,owner

    def row(self, rid):
        return dict(self.db.execute(select(runs).where(runs.c.run_id==rid)).mappings().one())

    def add(self, origin, token, when, *, outcome='PENDING', state=None, legacy=False):
        state = state or new_member(when,when,ttl_minutes=1440)
        self.db.execute(insert(M).values(run_id=origin[0],token=token,first_seen_at=when,
            processing_status=outcome,**({} if legacy else values(state))))
        self.db.commit()

    def test_partial_source_and_invalid_health_counts(self):
        old = self.source(NOW-timedelta(hours=3),1,partial=True)
        host = self.source()
        row, target = self.row(old[0]),self.row(host[0])
        self.assertTrue(r.source_valid(row,target,1))
        self.assertFalse(r.source_valid(row,target,0))
        self.assertFalse(r.source_valid(dict(row,tracking_integrity='INVALID'),target,1))
        self.assertFalse(r.source_valid(dict(row,trigger_type='SCHEDULED'),target,1))
        row['metrics']['health'] = health(severity='CRITICAL')
        self.assertFalse(r.source_valid(row,target,1))

    def test_selection_fresh_and_bounded_old_no_legacy_final_or_expired(self):
        old_time = NOW-timedelta(hours=3)
        old = self.source(old_time,5,partial=True)
        host = self.source(NOW,1)
        self.add(old,'old-a',old_time)
        self.add(old,'old-b',old_time)
        self.add(old,'legacy',old_time,legacy=True)
        final = transition(new_member(old_time,old_time,ttl_minutes=1440),
                           'PROCESSING_REJECTED',old_time,reason='INVALID_AD')
        self.add(old,'final',old_time,state=final)
        self.add(old,'expired',old_time,state=new_member(old_time,old_time,ttl_minutes=1))
        self.add(host,'fresh',NOW)
        selected = r.selection(self.db,self.row(host[0]),NOW,old_limit=1)
        self.assertEqual([x['token'] for x in selected],['fresh','old-a'])
        self.assertEqual([x['token'] for x in r.selection(self.db,self.row(host[0]),NOW,old_limit=0)],['fresh'])
        self.db.rollback()
        r.expire_open(self.db,NOW)
        self.db.commit()
        self.assertEqual(self.state('expired').status,'EXPIRED')
        self.assertEqual(self.state('final').status,'INELIGIBLE')
        self.assertEqual(self.state('old-b').status,'PENDING')

    def test_first_seen_and_atomic_registration(self):
        host = self.source(NOW,1)
        with patch.dict(os.environ,{'OPPORTUNITY_REVIEW_TTL_MINUTES':'1440'}):
            r.insert_members(self.db,SimpleNamespace(run_id=host[0]),
                             [{'token':'new','crawled_at':NOW}])
        row = self.db.execute(select(M).where(M.c.token=='new')).mappings().one()
        state = read_state(self.db,row)
        self.assertEqual(state.first_seen_at,NOW)
        self.assertEqual(state.expires_at,NOW+timedelta(days=1))
        self.db.rollback()
        self.assertIsNone(self.db.execute(select(M.c.token).where(M.c.token=='new')).scalar_one_or_none())

    def test_recovered_health_requires_durable_proof_not_raw_flag(self):
        old_time = NOW-timedelta(hours=3)
        old = self.source(old_time,1,partial=True)
        self.add(old,'pending',old_time)
        row = self.db.execute(select(M).where(M.c.token=='pending')).mappings().one()
        source = self.row(old[0])
        canonical = {'created_at':NOW}
        self.assertIsNone(r.member_health(self.db,row,source,canonical,'PROCESSED_OK'))
        source['metrics'][r.EVIDENCE] = {'pending':dict(outcome='PROCESSED_OK',
            created_at=NOW.isoformat(),observed_at=NOW.isoformat(),member_evidence=evidence('PROCESSED_OK'),
            recovery_run_id=str(uuid4()),collection_complete=True,severity='NORMAL')}
        self.assertEqual(r.member_health(self.db,row,source,canonical,'PROCESSED_OK'),evidence('PROCESSED_OK'))
        self.assertIsNone(r.member_health(self.db,row,source,{'created_at':NOW+timedelta(seconds=1)},'PROCESSED_OK'))

    def test_snapshot_recheck_rejects_dtype_null_and_origin_change(self):
        frame = pd.DataFrame({'token':['a','b'],'price':pd.Series([1,None],dtype='Int64')})
        snap = c.Snapshot({}, {'a':'source-a','b':'source-b'},frame,{}, {},(),{})
        same = c.Snapshot({},dict(snap.origins),frame.copy(),{}, {},(),{})
        c.compare_snapshots(snap,same)
        same.frame['price'] = same.frame['price'].astype('Float64')
        with self.assertRaises(AssertionError):
            c.compare_snapshots(snap,same)
        same.frame = frame.copy()
        same.origins['a'] = 'another-source'
        with self.assertRaises(Error):
            c.compare_snapshots(snap,same)

    def test_member_decisions_independent_and_reassessment_without_request(self):
        host = self.source(NOW,3)
        for t in ('good','bad','retry'):
            self.add(host,t,NOW)
        now = NOW+timedelta(minutes=1)
        c._advance_member(self.db,str(host[0]),'good',self.state('good'),
                          {'status':'SHORTLISTED'},now,True,'COMPLETE')
        self.db.commit()
        good = self.state('good')
        self.assertEqual((good.stage,good.status),('RANKING','PENDING'))
        c._advance_member(self.db,str(host[0]),'good',good,{'status':'SHORTLISTED'},
                          now+timedelta(minutes=1),True,'COMPLETE')
        self.db.commit()
        c._advance_member(self.db,str(host[0]),'bad',self.state('bad'),
                          {'reason':'MEMBER_HEALTH_UNVERIFIED'},now,False,'COMPLETE')
        self.db.commit()
        c._advance_member(self.db,str(host[0]),'retry',self.state('retry'),
                          {'reason':'MIXED_SCIENCE_OR_REFERENCE_UNAVAILABLE'},now,True,'BLOCKED')
        self.db.commit()
        self.assertEqual(self.state('bad').status,'BLOCKED')
        self.assertEqual(self.state('retry').status,'RETRY_WAIT')
        self.assertEqual(self.state('good').expires_at,NOW+timedelta(days=1))

    def test_preflight_disabled_and_no_extra_batch_budget(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(r.enabled())
            with self.assertRaises(Error):
                r.preflight(self.db)
            self.assertEqual(r.batch_limit(),2)
        for bad in ('-1','1001','no'):
            with patch.dict(os.environ,{'WORKER_RECOVERY_MAX_BATCHES':bad}),self.assertRaises(Error):
                r.batch_limit()

    def test_single_flag_preflight_keeps_existing_prerequisites(self):
        flags = dict(OPPORTUNITY_ENABLED='true', WORKER_RUN_TRACKING_ENABLED='true',
                     WORKER_PROCESSING_TRACKING_ENABLED='true', WORKER_FRESH_FIRST_ENABLED='true',
                     DIVAR_HEALTH_MONITORING_ENABLED='true', WORKER_ENRICHMENT_ENABLED='true')
        with patch.dict(os.environ, flags, clear=True):
            self.assertTrue(r.enabled())
            r.preflight(self.db)
            self.assertFalse(self.db.in_transaction())
            with patch.dict(os.environ, {'WORKER_OPPORTUNITY_PREPARATION_ENABLED':'false'}):
                r.preflight(self.db)
            with patch.dict(os.environ, {'OPPORTUNITY_ENABLED':'false',
                                         'WORKER_OPPORTUNITY_PREPARATION_ENABLED':'true'}):
                self.assertFalse(r.enabled())
                with self.assertRaises(Error):
                    r.preflight(self.db)
            for key in ('WORKER_RUN_TRACKING_ENABLED', 'WORKER_PROCESSING_TRACKING_ENABLED',
                        'WORKER_FRESH_FIRST_ENABLED', 'DIVAR_HEALTH_MONITORING_ENABLED',
                        'WORKER_ENRICHMENT_ENABLED'):
                with self.subTest(key=key), patch.dict(os.environ,{key:'false'}), self.assertRaises(Error):
                    r.preflight(self.db)
            with patch.dict(os.environ, {'OPPORTUNITY_LLM_ENABLED':'true'}), self.assertRaises(Error):
                r.preflight(self.db)
