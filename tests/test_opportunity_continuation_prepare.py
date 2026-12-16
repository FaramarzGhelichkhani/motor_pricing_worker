"""Bounded recovery and mixed-cohort contracts; disposable SQLite only."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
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

    def test_naturally_closed_partial_source_is_usable_but_old_or_invalid_is_not(self):
        old = self.source(NOW-timedelta(hours=3),1,partial=True)
        host = self.source()
        row, target = self.row(old[0]),self.row(host[0])
        row.update(crawl_status='PARTIAL')
        proc = row['metrics']['processing']
        proc.update(crawl_evidence_valid=False,member_scope_verified=True)
        self.assertTrue(r.source_valid(row,target,1))
        self.assertFalse(r.source_valid(row,target,2))
        self.assertFalse(r.source_valid(dict(row,tracking_integrity='INVALID'),target,1))
        self.assertFalse(r.source_valid(dict(row,completion_reason='CRAWL_NOT_COMPLETED'),target,1))
        proc['recovered'] = True
        self.assertFalse(r.source_valid(row,target,1))
        proc['recovered'] = False
        proc.pop('member_scope_verified')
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
        original = self.state('good')
        with patch.object(self.db,'execute',wraps=self.db.execute) as execute:
            c._advance_member(self.db,str(host[0]),'good',original,
                              {'status':'SHORTLISTED'},now,True,'COMPLETE')
            self.assertEqual(execute.call_count,1)
        self.db.commit()
        good = self.state('good')
        self.assertEqual(good.revision,original.revision+3)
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
            with patch.dict(os.environ, {'OPPORTUNITY_LLM_ENABLED':'true'}):
                r.preflight(self.db)  # approval is required only for dispatch

    def test_invalid_provider_config_preserves_math_limit(self):
        from opportunities import reranker as llm
        with patch.dict(os.environ, {'OPPORTUNITY_LLM_MODEL':'invalid',
                                    'OPPORTUNITY_MAX_CANDIDATES':'12'}, clear=True):
            config, valid = c._ranking_config()
            self.assertFalse(valid)
            self.assertEqual(config.max_candidates, 12)
        with patch.dict(os.environ, {'OPPORTUNITY_MAX_CANDIDATES':'invalid'}, clear=True):
            config, valid = c._ranking_config()
            self.assertFalse(valid)
            self.assertEqual(config.max_candidates, 30)
        with patch.dict(os.environ, {'OPPORTUNITY_MAX_PER_RUN':'16'}, clear=True):
            config, valid = c._ranking_config()
            self.assertFalse(valid)
            self.assertEqual(config.max_candidates, 30)
            self.assertEqual(config.max_per_run, 0)
        with patch.dict(os.environ, {'OPPORTUNITY_LLM_MODEL':'invalid','OPPORTUNITY_MAX_PER_RUN':'0'}, clear=True):
            config, valid = c._ranking_config()
            self.assertFalse(valid)
            self.assertEqual(config.max_per_run, 0)
        with patch.dict(os.environ, {'OPPORTUNITY_MAX_CANDIDATES':'9'}, clear=True):
            config, valid = c._ranking_config()
            self.assertTrue(valid)
            self.assertEqual(config, llm.Config(max_candidates=9))

    def test_invalid_provider_keeps_math_preparation_complete(self):
        from opportunities import enrichment as en, runner as op, market as m
        from test_opportunity_detector import KEY, cell
        now = NOW
        host = dict(started_at=now, operational_day=now.date())
        state = new_member(now, now, ttl_minutes=1440)
        snapshot = c.Snapshot({'a':state, 'b':state}, {'a':str(uuid4()), 'b':str(uuid4())},
            pd.DataFrame({'token':['a','b'], 'real_brand':['Honda','Kavir'],
                          'real_model':['Click 150','Click 150']}),
            {'a':{}, 'b':{}}, {'a':{}, 'b':{}}, (), {})
        bundle = dict.fromkeys(c.REF_FIELDS)
        bundle['identity_snapshot'] = pd.DataFrame({
            '__brand_key':['honda','kavir'], '__model_key':['click 150','click 150'],
            'motorcycle_model_id':[7,8]})
        bundle['created_at'] = now.isoformat()
        bundle['file_sha256'] = base.HASH
        candidate = dict(token='a', key=KEY, price=180_000_000, risk_codes=[], input_sha256='a'*64)
        cells = {KEY:[cell(snapshot_date=now.date().isoformat())]}
        watchlist = '[{"real_brand":"Honda","real_model":"Click 150","is_copy":0}]'
        watch_hash = c.digest([dict(real_brand='Honda', real_model='Click 150',
                                    is_copy=0, motorcycle_model_id=7)])
        with patch.dict(os.environ, {'OPPORTUNITY_LLM_MODEL':'invalid',
                                     'OPPORTUNITY_WATCHLIST':watchlist}, clear=True), \
                patch.object(en, '_load_reference', return_value=(bundle,'fixture')), \
                patch.object(c, 'scientific_inputs', return_value=(snapshot.frame.iloc[:1],{'a':{}})) as science, \
                patch.object(op, '_verified_candidates', return_value=([candidate],{},watch_hash)) as detector, \
                patch.object(c, 'reference_metadata', return_value={}), \
                patch.object(m, 'read_prices', return_value=cells) as prices, \
                patch.object(m, 'read_shortlist_groups', return_value={}):
            report = c.compute(self.db, host, snapshot, now)
        self.assertEqual(report['status'], 'COMPLETE', report)
        self.assertEqual(report['ranking_configuration_status'], 'UNAVAILABLE')
        self.assertEqual(report['scientific_input_count'], 1)
        self.assertEqual(report['science_tokens'], ['a','b'])
        self.assertEqual(report['members']['b'], {'reason':'WATCHLIST_NO_MATCH'})
        self.assertEqual(list(science.call_args.args[0].frame['token']), ['a'])
        self.assertEqual(list(detector.call_args.args[0]['token']), ['a'])
        self.assertEqual([x['token'] for x in report['shortlist']], ['a'])
        self.assertFalse(report['evaluation_authorized'])
        self.assertFalse(report['delivery_authorized'])
        prices.assert_called_once_with(self.db, [KEY])

    def test_ordinary_recovery_query_failure_rolls_back_and_allows_backlog(self):
        from tasks.cycle_tracking import RunContext
        host = self.source(datetime.now(timezone.utc)-timedelta(minutes=1))
        context = RunContext(host[0],host[1],None,'MANUAL')
        before = self.row(host[0])['metrics']
        self.db.rollback()
        # Error after selection/expiry work has entered its write transaction.
        def failed_selection(db, row, now, **kwargs):
            db.execute(update(runs).where(runs.c.run_id==host[0]).values(metrics={'synthetic':True}))
            raise RuntimeError('synthetic secret must not appear')
        processor = Mock()
        stats = {}
        with patch.object(r,'selection',side_effect=failed_selection), \
                patch.object(c,'prepare',return_value={'status':'COMPLETE'}) as prepare, \
                patch('tasks.extraction_health.log_summary') as log:
            report, excluded = c.prepare_cycle(self.db,context,processor,batch_size=1,stats=stats)
        log.assert_called_once()
        message = log.call_args.args[0]
        self.assertIn('stage=RECOVERY error_type=RuntimeError reason=READ_ERROR',message)
        self.assertIn(':failed_selection',message)
        self.assertNotIn('synthetic secret',message)
        self.assertEqual(report,dict(status='COMPLETE'))
        self.assertEqual(excluded,set())
        self.assertFalse(self.db.in_transaction())
        processor.assert_not_called()
        prepare.assert_called_once_with(self.db,context,())
        stored = self.row(host[0])['metrics']
        marker = stored.pop(r.RECOVERY_FIELD)
        self.assertEqual(stored,before)
        self.assertEqual(marker['old_tokens'],[])
        self.assertEqual(marker['recovery_status'],'UNAVAILABLE')
        self.assertEqual(stats['recovery_status'],'UNAVAILABLE')

    def test_ordinary_failure_after_confirmed_recovery_marker_keeps_old_excluded(self):
        from tasks.cycle_tracking import RunContext
        now = datetime.now(timezone.utc)
        old = self.source(now-timedelta(hours=3),1,partial=True)
        self.add(old,'old-pending',now-timedelta(hours=3))
        host = self.source(now-timedelta(minutes=1))
        context = RunContext(host[0],host[1],None,'MANUAL')
        processor = Mock()
        with patch.object(r,'source_rows',side_effect=RuntimeError('synthetic read failure')), \
                patch.object(c,'prepare',return_value={'status':'COMPLETE'}) as prepare:
            report, excluded = c.prepare_cycle(self.db,context,processor,batch_size=1)
        self.assertEqual(report['status'],'COMPLETE')
        self.assertEqual(excluded,{'old-pending'})
        processor.assert_not_called()
        prepare.assert_called_once_with(self.db,context,())
        marker = self.row(host[0])['metrics'][r.RECOVERY_FIELD]
        self.assertEqual(marker['old_tokens'],[])
        self.assertEqual(marker['abandoned_old_count'],1)
        self.db.rollback()
        with patch.object(r,'recover_pending',side_effect=RuntimeError('synthetic read failure')), \
                patch.object(c,'prepare') as again, self.assertRaises(r.UnsafePass):
            c.prepare_cycle(self.db,context,processor,batch_size=1)
        again.assert_not_called()

    def test_preparation_failure_preserves_recovery_scope_and_durable_marker(self):
        from tasks.cycle_tracking import RunContext
        now = datetime.now(timezone.utc)
        old = self.source(now-timedelta(hours=3),1,partial=True)
        host = self.source(now-timedelta(minutes=1))
        # Already processed member: selection must still be excluded from backlog.
        self.add(old,'old-ready',now-timedelta(hours=3),outcome='PROCESSED_OK')
        context = RunContext(host[0],host[1],None,'MANUAL')
        processor = Mock()
        with patch.object(c,'prepare',side_effect=Error('MIXED_CANONICAL_COHORT_INVALID')), \
                patch('tasks.extraction_health.log_summary') as log:
            report, excluded = c.prepare_cycle(self.db,context,processor,batch_size=1)
        log.assert_called_once()
        self.assertIn('stage=PREPARATION error_type=ContinuationUnavailable reason=MIXED_CANONICAL_COHORT_INVALID',
                      log.call_args.args[0])
        self.assertEqual(report['status'],'BLOCKED')
        self.assertEqual(excluded,{'old-ready'})
        self.assertFalse(self.db.in_transaction())
        processor.assert_not_called()
        metrics = self.row(host[0])['metrics']
        self.assertEqual(metrics[r.RECOVERY_FIELD]['status'],'STARTED')
        self.assertNotIn(c.FIELD,metrics)
        self.db.rollback()
        with self.assertRaises(r.UnsafePass):
            c.prepare_cycle(self.db,context,processor,batch_size=1)
        processor.assert_not_called()

    def test_unknown_recovery_start_commit_stops_pass(self):
        from tasks.cycle_tracking import RunContext, CompletionUnconfirmed
        host = self.source(datetime.now(timezone.utc)-timedelta(minutes=1))
        context = RunContext(host[0],host[1],None,'MANUAL')
        commit = self.db.commit
        def lose_ack():
            commit()
            raise OSError('synthetic lost acknowledgement')
        processor = Mock()
        with patch.object(self.db,'commit',side_effect=lose_ack), patch.object(c,'prepare') as prepare:
            with self.assertRaisesRegex(CompletionUnconfirmed,'RECOVERY_START_COMMIT_UNCONFIRMED'):
                c.prepare_cycle(self.db,context,processor,batch_size=1)
        self.assertEqual(self.row(host[0])['metrics'][r.RECOVERY_FIELD]['status'],'STARTED')
        processor.assert_not_called()
        prepare.assert_not_called()

    def test_unknown_preparation_commit_and_lost_owner_never_allow_backlog(self):
        from tasks.cycle_tracking import RunContext, CompletionUnconfirmed, OwnershipLost
        context = RunContext(uuid4(),uuid4(),None,'MANUAL')
        processor = Mock()
        with patch.object(r,'recover_pending',return_value=((),set())):
            for exc in (CompletionUnconfirmed('PREPARATION_COMMIT_UNCONFIRMED'),
                        OwnershipLost('BACKLOG_OWNER_LOST'),r.UnsafePass('RECOVERY_ATOMIC_PROOF_MISSING')):
                with self.subTest(exc=type(exc)), patch.object(c,'prepare',side_effect=exc), self.assertRaises(type(exc)):
                    c.prepare_cycle(self.db,context,processor,batch_size=1)
        # Even ordinary failure cannot continue if the original owner is no longer verified.
        with patch.object(r,'recover_pending',side_effect=RuntimeError('synthetic read error')):
            with self.assertRaises(OwnershipLost):
                c.prepare_cycle(self.db,context,processor,batch_size=1)
        processor.assert_not_called()

    def test_failed_rollback_never_allows_backlog(self):
        from tasks.cycle_tracking import RunContext, TrackingAbort
        context = RunContext(uuid4(),uuid4(),None,'MANUAL')
        with patch.object(r,'recover_pending',side_effect=RuntimeError('synthetic query error')), \
                patch.object(self.db,'rollback',side_effect=OSError('synthetic rollback error')), \
                patch.object(self.db,'invalidate') as invalidate:
            with self.assertRaisesRegex(TrackingAbort,'CONTINUATION_ROLLBACK_UNCONFIRMED'):
                c.prepare_cycle(self.db,context,Mock(),batch_size=1)
        invalidate.assert_called_once()

    def test_real_preparation_commit_ack_loss_stops_without_replay(self):
        from tasks.cycle_tracking import RunContext, CompletionUnconfirmed
        host = self.source(datetime.now(timezone.utc)-timedelta(minutes=1))
        context = RunContext(host[0],host[1],None,'MANUAL')
        empty = c.Snapshot({}, {}, pd.DataFrame({'token':pd.Series([],dtype='object')}),
                           {}, {}, (), {})
        commit = self.db.commit
        commits = []
        def lose_second_ack():
            commit()
            commits.append(True)
            if len(commits)==2:
                raise OSError('synthetic preparation commit ACK loss')
        processor = Mock()
        with patch.object(c,'load_snapshot',return_value=empty), \
                patch.object(c,'compute',side_effect=lambda *a:c._base_report(empty)), \
                patch.object(self.db,'commit',side_effect=lose_second_ack):
            with self.assertRaisesRegex(CompletionUnconfirmed,'PREPARATION_COMMIT_UNCONFIRMED'):
                c.prepare_cycle(self.db,context,processor,batch_size=1)
        self.assertEqual(len(commits),2)
        metrics = self.row(host[0])['metrics']
        self.assertEqual(metrics[r.RECOVERY_FIELD]['status'],'COMPLETE')
        self.assertEqual(metrics[c.FIELD]['status'],'COMPLETE')
        self.db.rollback()
        with self.assertRaises(r.UnsafePass):
            c.prepare_cycle(self.db,context,processor,batch_size=1)
        processor.assert_not_called()

    def test_invalid_terminal_host_does_not_authorize_generic_backlog(self):
        from tasks.cycle_tracking import RunContext
        host = self.source(datetime.now(timezone.utc)-timedelta(minutes=1))
        context = RunContext(host[0],host[1],None,'MANUAL')
        self.db.execute(update(runs).where(runs.c.run_id==host[0]).values(tracking_integrity='INVALID',
            run_status='PARTIAL'))
        self.db.commit()
        with patch.object(r,'recover_pending',side_effect=RuntimeError('synthetic read failure')):
            with self.assertRaises(r.UnsafePass):
                c.prepare_cycle(self.db,context,Mock(),batch_size=1)
        self.assertFalse(self.db.in_transaction())
