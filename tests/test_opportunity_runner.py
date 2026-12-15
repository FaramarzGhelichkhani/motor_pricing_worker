"""Synthetic end-to-end Phase 5, using the guarded Phase 1B/4 DB fixtures."""
from datetime import datetime, timedelta, timezone, time
import json
import os
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

if os.getenv('PHASE1A_ISOLATED_TEST') != '1':
    raise unittest.SkipTest('Use python tests/run_phase1a_tests.py')

from sqlalchemy import select, update, event, text
from sqlalchemy.orm import Session
from core.models import RawListing, ProcessedListing
from core.operational_models import cycle_runs as runs, cycle_members as members
from tasks import processing_tracking as pt, extraction_health as health
from opportunities import enrichment as en, runner as run, market as m, detector as d
import test_incremental_enrichment as phase4
import test_worker_processing_tracking as base
import test_worker_run_tracking as db_cases
from test_opportunity_detector import KEY
from test_opportunity_market import create_market_tables, fixture, seed


class OpportunityCases:
    def new_run(self, *args, **kwargs):
        # Direct legacy unit-test fixture only: create a plain tracked cohort
        # without requiring continuation migrations. The Scheduler never uses it.
        with patch.dict(os.environ, {'OPPORTUNITY_ENABLED': 'false'}):
            return base.ProcessingCases.new_run(self, *args, **kwargs)

    outcome = base.ProcessingCases.outcome
    read = base.ProcessingCases.read
    finish = base.ProcessingCases.finish
    setup_pin = phase4.EnrichmentDBCases.setup_pin
    populated = phase4.EnrichmentDBCases.populated

    def prepare(self, tokens=('member',)):
        self.setup_pin()
        self.enterContext(patch.dict(os.environ, {'OPPORTUNITY_ENABLED': 'true', 'OPPORTUNITY_SHADOW_MODE': 'true',
            'OPPORTUNITY_SEND_ENABLED': 'false', 'OPPORTUNITY_LOCAL_MARKET_ENABLED': 'false',
            'OPPORTUNITY_WATCHLIST': '[{"motorcycle_model_id":7,"model_variant":"DEFAULT","cities":["تهران"]}]'}))
        ctx = self.new_run(tokens)
        metrics = pt.ProcessingMetrics()
        metrics.health_monitor = health.HealthMonitor()
        for token in tokens:
            self.populated(token, real_brand='Honda', title='هوندا کلیک اصل', price=180_000_000)
            self.db.execute(update(ProcessedListing).where(ProcessedListing.token == token).values(
                city='تهران', document_status='کامل', flag_swap=0, flag_incomplete_docs=0))
            metrics.health_monitor.record_extraction(token, {'missing': []}, {'publish_date': '1405-06-01'})
        self.db.commit()
        self.finish(ctx, metrics=metrics)
        report = en.run_shadow_enrichment(self.db, ctx)
        self.assertEqual(report['status'], 'COMPLETE')
        for token in tokens:
            self.assertEqual(report['members'][token]['labels']['model_variant'], 'DEFAULT')
        row, _ = self.read(ctx)
        # Older published surfaces are valid; no release ENV is needed.
        history, surface = fixture(KEY, row['operational_day']-timedelta(days=2))
        seed(self.db, history, surface)
        return ctx

    def test_exact_shadow_shortlist_and_only_operational_write(self):
        ctx = self.prepare(('one', 'two'))
        before = self.db.execute(select(ProcessedListing.__table__).order_by(ProcessedListing.token)).all()
        self.db.rollback()
        trace = []
        def capture(conn, cursor, statement, params, context, executemany):
            trace.append(statement)
        event.listen(self.engine, 'before_cursor_execute', capture)
        try:
            result = run.run_shadow_opportunity(self.db, ctx)
        finally:
            event.remove(self.engine, 'before_cursor_execute', capture)
        self.assertEqual(result['status'], 'COMPLETE', result)
        self.assertEqual([c['token'] for c in result['shortlist']], ['one', 'two'])
        self.assertEqual(result['shortlist'][0]['economics']['gmid'], 20_000_000)
        self.assertEqual(result['shortlist'][0]['key'], list(KEY))
        self.assertEqual(result['counts']['BASE'], 2)
        self.assertFalse(result['evaluation_authorized'])
        self.assertFalse(result['delivery_authorized'])
        self.assertFalse(result['fallback_authorized'])
        self.assertEqual(result['release']['mode'], 'WORKER_PUBLISHED_SURFACE')
        self.assertEqual(len(result['groups']), 1)
        row, _ = self.read(ctx)
        self.assertEqual(row['metrics']['opportunity'], result)
        self.assertEqual(row['evaluation_status'], 'BLOCKED')
        writes = [stmt for stmt in trace if stmt.lstrip().upper().startswith(('INSERT ', 'UPDATE ', 'DELETE '))]
        self.assertEqual(len(writes), 1)
        self.assertIn('worker_cycle_runs', writes[0])
        self.assertEqual(before, self.db.execute(select(ProcessedListing.__table__).order_by(ProcessedListing.token)).all())
        self.db.rollback()
        self.assertEqual(run.run_shadow_opportunity(self.db, ctx)['status'], 'BLOCKED')
        self.assertEqual(self.read(ctx)[0]['metrics']['opportunity'], result)

    def test_history_failure_does_not_block_opportunity(self):
        ctx = self.prepare()
        with patch.object(m, 'MAX_HISTORY_ROWS', 0):
            result = run.run_shadow_opportunity(self.db, ctx)
        self.assertEqual(result['status'], 'COMPLETE', result)
        self.assertEqual(len(result['shortlist']), 1)
        self.assertEqual(result['groups'][result['shortlist'][0]['group_id']], {'status': 'UNAVAILABLE'})
        self.assertEqual(self.read(ctx)[0]['run_status'], 'SUCCESS')

    def test_changed_input_after_enrichment_is_not_scored(self):
        ctx = self.prepare()
        self.db.execute(update(ProcessedListing).where(ProcessedListing.token == 'member').values(price=170_000_000))
        self.db.commit()
        with patch.object(m, 'read_prices') as prices:
            result = run.run_shadow_opportunity(self.db, ctx)
        prices.assert_not_called()
        self.assertEqual(result['reason_codes'], ['ENRICHMENT_INPUT_CHANGED'])
        self.assertEqual(result['shortlist'], [])
        self.assertEqual(self.read(ctx)[0]['run_status'], 'SUCCESS')

    def test_changed_canonical_after_price_snapshot_is_blocked(self):
        ctx = self.prepare()
        original = run._evaluate
        def mutate(db, row, snapshot):
            result = original(db, row, snapshot)
            self.assertEqual(result['status'], 'COMPLETE')
            with Session(self.engine) as writer:
                writer.execute(update(ProcessedListing).where(ProcessedListing.token == 'member').values(city='کرج'))
                writer.commit()
            return result
        with patch.object(run, '_evaluate', side_effect=mutate):
            result = run.run_shadow_opportunity(self.db, ctx)
        self.assertEqual(result['reason_codes'], ['CANONICAL_COHORT_CHANGED'])
        self.assertEqual(result['shortlist'], [])
        self.assertEqual(self.read(ctx)[0]['metrics']['opportunity'], result)

    def test_empty_watchlist_without_price_query_and_disabled_flag(self):
        ctx = self.prepare()
        with patch.dict(os.environ, {'OPPORTUNITY_ENABLED': 'false'}), patch.object(self.db, 'execute') as sql:
            self.assertEqual(run.run_shadow_opportunity(self.db, ctx)['reason_codes'], ['OPPORTUNITY_DISABLED'])
            sql.assert_not_called()
        with patch.dict(os.environ, {'OPPORTUNITY_SEND_ENABLED': 'true'}), patch.object(self.db, 'execute') as sql:
            self.assertEqual(run.run_shadow_opportunity(self.db, ctx)['reason_codes'], ['SHADOW_CONFIGURATION_REQUIRED'])
            sql.assert_not_called()
        with patch.dict(os.environ, {'OPPORTUNITY_WATCHLIST': '[]'}), patch.object(m, 'read_prices') as prices:
            result = run.run_shadow_opportunity(self.db, ctx)
        prices.assert_not_called()
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(result['shortlist'], [])
        self.assertIsNone(result['release'])

    def test_critical_health_stops_before_market(self):
        ctx = self.prepare()
        row, _ = self.read(ctx)
        bad = dict(row['metrics']['health'], assessment={'severity': 'CRITICAL'})
        self.db.execute(update(runs).where(runs.c.run_id == ctx.run_id).values(metrics=dict(row['metrics'], health=bad)))
        self.db.commit()
        with patch.object(m, 'read_prices') as prices:
            result = run.run_shadow_opportunity(self.db, ctx)
        prices.assert_not_called()
        self.assertEqual(result['reason_codes'], ['EXTRACTION_HEALTH_UNVERIFIED'])

    def test_local_market_legacy_cutoff_and_dedup(self):
        ctx = self.prepare(('one', 'two'))
        row, _ = self.read(ctx)
        cutoff = run._stamp(row['started_at'])
        for i in range(12):
            stamp = cutoff-timedelta(days=1, seconds=i)
            token = f'old-{i}'
            self.db.add(RawListing(token=token, raw_json='{}', is_processed=1, crawled_at=stamp))
            self.db.add(ProcessedListing(token=token, created_at=stamp, real_brand='Honda', real_model='Click 150',
                city='تهران', is_copy=0, model_variant='DEFAULT', production_year=1402, mileage_bucket=2,
                condition_tier=1, price=190_000_000+i*1_000_000, status='PROCESSED_OK', is_valid_ad=1, is_real_price=1,
                flag_installment=0, flag_engine_issue=0, flag_accident=0, flag_incomplete_docs=0, flag_swap=0))
        self.db.commit()
        with patch.dict(os.environ, {'OPPORTUNITY_LOCAL_MARKET_ENABLED': 'true'}):
            result = run.run_shadow_opportunity(self.db, ctx)
        self.assertEqual(result['status'], 'COMPLETE', result)
        local = result['shortlist'][0]['local_market']
        self.assertEqual(local['sample_size_after_filters'], 12)
        self.assertEqual(local['availability_unknown_n'], 12)
        self.assertEqual(local['sample_window_days'], 7)
        self.assertEqual(local['status'], 'INSUFFICIENT_DATA')
        self.assertEqual(local['observational_assessment'], 'WEAK_CONFIRMATION')
        self.assertFalse(local['strict_confirmation_authorized'])
        self.assertEqual(len(result['local_samples']), 1)
        self.assertEqual(len(result['local_samples'][local['sample_id']]), 12)

    def test_local_expansion_known_availability_and_cutoff(self):
        earlier = self.new_run(('known',))
        self.populated('known', real_brand='Honda', title='هوندا کلیک اصل')
        self.finish(earlier)
        stamp = datetime.now(timezone.utc)-timedelta(days=10)
        self.db.execute(update(RawListing).where(RawListing.token == 'known').values(crawled_at=stamp))
        self.db.execute(update(ProcessedListing).where(ProcessedListing.token == 'known').values(
            created_at=stamp, city='تهران', model_variant='DEFAULT', condition_tier=1,
            flag_swap=0, flag_incomplete_docs=0, document_status='کامل', price=190_000_000))
        self.db.execute(update(members).where(members.c.run_id == earlier.run_id).values(first_seen_at=stamp))
        self.db.execute(update(runs).where(runs.c.run_id == earlier.run_id).values(
            started_at=stamp, crawl_finished_at=stamp, process_finished_at=stamp+timedelta(seconds=1),
            finished_at=stamp+timedelta(seconds=1), operational_day=stamp.astimezone(ZoneInfo('Asia/Tehran')).date()))
        self.db.commit()
        ctx = self.prepare()
        cutoff = run._stamp(self.read(ctx)[0]['started_at'])
        for i in range(12):
            observed = cutoff-timedelta(days=1 if i < 3 else 15, seconds=i)
            if i == 11:
                observed = cutoff  # exact cutoff is excluded
            token = f'old-{i}'
            self.db.add(RawListing(token=token, raw_json='{}', is_processed=1, crawled_at=observed))
            self.db.add(ProcessedListing(token=token, created_at=observed, real_brand='Honda', real_model='Click 150',
                city='تهران', is_copy=0, model_variant='ABS' if i == 10 else 'DEFAULT', production_year=1402,
                mileage_bucket=2, condition_tier=1, price=190_000_000+i*1_000_000, status='PROCESSED_OK',
                is_valid_ad=1, is_real_price=1, flag_installment=0, flag_engine_issue=0, flag_accident=0,
                flag_incomplete_docs=0, flag_swap=0))
        self.db.commit()
        with patch.dict(os.environ, {'OPPORTUNITY_LOCAL_MARKET_ENABLED': 'true'}), patch.object(
                m, '_local_rows', wraps=m._local_rows) as queries:
            result = run.run_shadow_opportunity(self.db, ctx)
        self.assertEqual(result['status'], 'COMPLETE', result)
        self.assertEqual(queries.call_count, 2)
        local = result['shortlist'][0]['local_market']
        self.assertEqual(local['sample_window_days'], 30)
        self.assertEqual(local['sample_size_after_filters'], 11)
        self.assertEqual(local['availability_known_n'], 1)
        self.assertEqual(local['availability_unknown_n'], 10)
        self.assertFalse(local['strict_confirmation_authorized'])

    def test_commit_ack_unknown_never_replayed(self):
        ctx = self.prepare()
        original = self.db.commit
        def lose_ack():
            original()
            raise OSError('synthetic ACK loss')
        with patch.object(self.db, 'commit', side_effect=lose_ack):
            result = run.run_shadow_opportunity(self.db, ctx)
        self.assertEqual(result['status'], 'BLOCKED')
        prior = self.read(ctx)[0]['metrics']['opportunity']
        self.assertEqual(prior['status'], 'COMPLETE')
        self.assertEqual(run.run_shadow_opportunity(self.db, ctx)['status'], 'BLOCKED')
        self.assertEqual(self.read(ctx)[0]['metrics']['opportunity'], prior)


class SQLiteOpportunityTests(OpportunityCases, unittest.TestCase):
    def setUp(self):
        base.SQLiteProcessingTests.setUp(self)
        create_market_tables(self.engine)


@unittest.skipUnless(db_cases.PG_OPT_IN, 'PostgreSQL not explicitly requested (--postgres)')
class PostgreSQLOpportunityTests(OpportunityCases, unittest.TestCase):
    def setUp(self):
        base.PostgreSQLProcessingTests.setUp(self)
        create_market_tables(self.engine)

    def test_read_snapshot_is_consistent_and_next_read_accepts_update(self):
        self.prepare()
        m.begin_read(self.db)
        self.assertEqual(self.db.execute(text('SHOW transaction_isolation')).scalar_one(), 'repeatable read')
        self.assertEqual(self.db.execute(text('SHOW transaction_read_only')).scalar_one(), 'on')
        self.db.execute(select(m.H.c.id)).all()  # establish snapshot
        with Session(self.engine) as writer:
            writer.execute(update(m.S).where(m.S.c.id == 2).values(price_mid=201_000_000))
            writer.commit()
        cells = m.read_prices(self.db, [KEY])
        self.assertEqual(cells[KEY][0]['price_mid'], 200_000_000)
        self.db.rollback()
        m.begin_read(self.db)
        cells = m.read_prices(self.db, [KEY])
        self.assertEqual(cells[KEY][0]['price_mid'], 201_000_000)
        self.db.rollback()

    def test_real_local_statement_timeout_isolated_from_price(self):
        ctx = self.prepare()
        def timeout(db, *args):
            db.execute(text("SET LOCAL statement_timeout = '50ms'"))
            db.execute(text('SELECT pg_sleep(0.2)'))
        with patch.dict(os.environ, {'OPPORTUNITY_LOCAL_MARKET_ENABLED': 'true'}), patch.object(m, '_local_rows', side_effect=timeout):
            result = run.run_shadow_opportunity(self.db, ctx)
        self.assertEqual(result['status'], 'COMPLETE', result)
        self.assertEqual(result['shortlist'][0]['local_market']['status'], 'UNAVAILABLE')
        self.assertEqual(self.read(ctx)[0]['run_status'], 'SUCCESS')
