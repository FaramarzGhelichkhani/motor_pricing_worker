"""Full-checkout acceptance tests; use the existing isolated runner."""
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch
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
    def test_prefilter_matches_names_only_and_skips_empty_watchlist(self):
        ref = scientific.bundle()
        original = scientific.frame(
            scientific.ad('a', is_copy=1, production_year=1401),
            scientific.ad('b', real_brand='Kavir', is_copy=1),
            scientific.ad('c', real_brand='Missing'),
            scientific.ad('d', real_brand=None))
        scoped, _ = c._watchlist_frame(original, ref,
            '[{"real_brand":"HONDA","real_model":"Click  150","is_copy":0,"year_min":1402,"model_variant":"ABS"}]')
        pd.testing.assert_frame_equal(scoped, original.iloc[:1].reset_index(drop=True))
        with self.assertLogs('opportunities.detector', level='WARNING'):
            scoped, _ = c._watchlist_frame(original, ref,
                '[{"real_brand":"Missing","real_model":"Click 150"},{"motorcycle_model_id":8}]')
        pd.testing.assert_frame_equal(scoped, original.iloc[1:2].reset_index(drop=True))
        now = datetime.now(timezone.utc)
        from opportunities.continuation_state import new_member
        ref.update(created_at=now.isoformat(), file_sha256='a'*64)
        tokens = list(original['token'])
        snapshot = c.Snapshot({t:new_member(now, now, ttl_minutes=1440) for t in tokens},
                              {t:'source' for t in tokens}, original,
                              {t:{} for t in tokens}, {t:{} for t in tokens}, (), {})
        with patch.dict(os.environ, {'OPPORTUNITY_WATCHLIST':'[]'}, clear=True), \
                patch.object(en, '_load_reference', return_value=(ref,'fixture')), \
                patch.object(c, 'scientific_inputs') as science:
            report = c.compute(Mock(), dict(started_at=now), snapshot, now)
        science.assert_not_called()
        self.assertEqual(report['status'], 'COMPLETE')
        self.assertEqual(report['scientific_input_count'], 0)
        self.assertEqual(report['members'], {t:{'reason':'WATCHLIST_NO_MATCH'} for t in tokens})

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

    def _single_flag_cycle(self, enabled, *, recovery_failure=False, detail_failure=False, preflight_failure=False):
        # Real tracked insert, canonical finalization and backlog selection.
        # Only HTTP, AI processing and the optional preparation/dispatch are fake.
        from core.models import CrawlerState
        from tasks import cycle_tracking as tracking
        from opportunities import continuation_dispatch as dispatch, runner as legacy
        from test_divar_extractor_regression import fixture
        import main
        RawListing.__table__.create(self.engine)
        ProcessedListing.__table__.create(self.engine)
        CrawlerState.__table__.create(self.engine)
        old_time = datetime.now(timezone.utc)-timedelta(hours=3)
        old = self.source(old_time,1,partial=True)
        self.add(old,'old-open',old_time)
        self.db.execute(insert(RawListing).values(token='old-open',raw_json='{}',
                                                 is_processed=0,crawled_at=old_time))
        if recovery_failure:
            # A normal backlog row has no opportunity membership.
            self.db.execute(insert(RawListing).values(token='generic-backlog',raw_json='{}',
                is_processed=0,crawled_at=old_time-timedelta(hours=1)))
        self.db.commit()
        flags = dict(OPPORTUNITY_ENABLED='true' if enabled else 'false',
                     WORKER_OPPORTUNITY_PREPARATION_ENABLED='false' if enabled else 'true',
                     WORKER_RUN_TRACKING_ENABLED='true', WORKER_PROCESSING_TRACKING_ENABLED='true',
                     WORKER_FRESH_FIRST_ENABLED='true', DIVAR_HEALTH_MONITORING_ENABLED='true',
                     WORKER_ENRICHMENT_ENABLED='true', OPPORTUNITY_LLM_ENABLED='true',
                     OPPORTUNITY_LLM_PROVIDER_APPROVED='true', OPPORTUNITY_SHADOW_MODE='true',
                     OPPORTUNITY_SEND_ENABLED='false',
                     WORKER_CRAWL_EIGHT_SLOTS_ENABLED='false', WORKER_CURRENT_MAX_BATCHES='1',
                     WORKER_BACKLOG_MAX_BATCHES='1', DAILY_REPORT_ENABLED='false')
        http = Mock()
        http.post.return_value.json.return_value = {
            'list_widgets':[{'widget_type':'POST_ROW','data':{'token':'fresh'}}],
            'pagination':{'data':{'page':2}}}
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = fixture()
        if detail_failure:
            http.post.return_value.json.return_value['list_widgets'].append(
                {'widget_type':'POST_ROW','data':{'token':'unresolved'}})
            http.get.side_effect = [http.get.return_value, Mock(status_code=429)]
        prepare_options = ({'wraps':c.prepare_cycle} if recovery_failure else
                           {'return_value':({'status':'COMPLETE'},set())})
        select_options = ({'side_effect':RuntimeError('synthetic recovery query failure')} if recovery_failure else
                          {'wraps':r.selection})
        preflight_options = ({'side_effect':RuntimeError('synthetic optional schema failure')} if preflight_failure
                             else {'wraps':r.preflight})
        with patch.dict(os.environ, flags):
            ctx = tracking.create_run(self.db)
            with patch('core.config.TARGET_PAGE',1), patch('core.database.get_db',return_value=iter([self.db])), \
                    patch('pipeline._00_crawler.get_crawler_session',return_value=http), patch('main.time.sleep'), \
                    patch('tasks.process_batch.run_processing_cycle',return_value=0) as processor, \
                    patch.object(r,'preflight',**preflight_options) as preflight, \
                    patch.object(r,'selection',**select_options), \
                    patch.object(c,'prepare_cycle',**prepare_options) as prepare, \
                    patch.object(c,'prepare',return_value={'status':'COMPLETE'}) as fresh_prepare, \
                    patch.object(dispatch,'run_configured_shadow',return_value={'status':'VALID'}) as rank, \
                    patch.object(legacy,'run_shadow_opportunity') as old_path:
                main.job_crawl_and_process((ctx.run_id,ctx.attempt_id))
            self.assertEqual(preflight.call_count,int(enabled))
            active = enabled and not preflight_failure
            self.assertEqual(prepare.call_count,int(active))
            self.assertEqual(rank.call_count,int(active))
            self.assertEqual(fresh_prepare.call_count,int(enabled and recovery_failure))
            if recovery_failure:
                self.assertEqual(fresh_prepare.call_args.args[2],())
            old_path.assert_not_called()
            expected_batches = ([('fresh',),('generic-backlog',)] if recovery_failure else
                                [('fresh',)] if enabled else [('fresh',),('old-open',)])
            self.assertEqual([tuple(call.kwargs['tokens']) for call in processor.call_args_list],expected_batches)
            self.assertEqual((http.post.call_count,http.get.call_count),(1,2 if detail_failure else 1))
            row=self.row(ctx.run_id)
            self.assertEqual(row['run_status'],'PARTIAL')
            if detail_failure:
                self.assertEqual(row['crawl_status'],'PARTIAL')
                self.assertFalse(row['metrics']['processing']['crawl_evidence_valid'])
                self.assertTrue(row['metrics']['processing']['member_scope_verified'])
                self.assertEqual(row['metrics']['detail_transient_unresolved'],1)
                self.assertEqual(row['metrics']['inserted_tokens'],1)
            member = self.db.execute(select(M).where(M.c.token=='fresh')).mappings().one()
            self.assertEqual(member['opportunity_stage'],'PROCESSING' if active else None)
            self.assertEqual(member['opportunity_status'],'PENDING' if active else None)
            self.db.rollback()

    def test_recovery_query_failure_does_not_stop_generic_backlog(self):
        self._single_flag_cycle(True,recovery_failure=True)

    def test_optional_preflight_failure_does_not_stop_crawl_or_fresh_processing(self):
        self._single_flag_cycle(True,preflight_failure=True)

    def test_detail_429_does_not_skip_opportunity_preparation_or_ranking(self):
        self._single_flag_cycle(True,detail_failure=True)

    def test_master_enabled_uses_continuation_and_protects_open_members(self):
        self._single_flag_cycle(True)

    def test_master_disabled_keeps_generic_backlog_and_ignores_removed_flag(self):
        self._single_flag_cycle(False)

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
