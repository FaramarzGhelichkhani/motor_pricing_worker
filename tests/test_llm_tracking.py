"""Guarded Phase 6 quota, market and durable attempts; fake transport only."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
import unittest
from unittest.mock import patch, Mock
from uuid import uuid4

if os.getenv('PHASE1A_ISOLATED_TEST') != '1':
    raise unittest.SkipTest('Use python tests/run_phase1a_tests.py')

from sqlalchemy import select, update, insert, event, text
from sqlalchemy.orm import Session
from core.operational_models import cycle_runs as runs
from core.models import ProcessedListing, RawListing
from opportunities import llm_tracking as tr, reranker as llm, runner as op, market as m
import test_opportunity_runner as phase5
import test_worker_processing_tracking as base
import test_worker_run_tracking as db_cases
from test_opportunity_market import create_market_tables
from test_llm_reranker import CONFIG, response


class LLMTrackingCases:
    new_run = phase5.OpportunityCases.new_run
    outcome = phase5.OpportunityCases.outcome
    read = phase5.OpportunityCases.read
    finish = phase5.OpportunityCases.finish
    setup_pin = phase5.OpportunityCases.setup_pin
    populated = phase5.OpportunityCases.populated

    def prepare(self, tokens=('member',)):
        ctx = phase5.OpportunityCases.prepare(self, tokens)
        self.enterContext(patch.dict(os.environ, {'OPPORTUNITY_LLM_ENABLED': 'true', 'OPPORTUNITY_MATH_FALLBACK_ENABLED': 'false'}))
        report = op.run_shadow_opportunity(self.db, ctx)
        self.assertEqual(report['status'], 'COMPLETE', report)
        self.assertEqual(len(report['shortlist']), len(tokens))
        return ctx

    def invoke(self, ctx, adapter, config=CONFIG):
        return tr.run_shadow_reranking(self.db, ctx, config=config, transport=adapter)

    def ledger(self, ctx, value):
        row, _ = self.read(ctx)
        data = dict(row)
        data.update(run_id=uuid4(), attempt_id=uuid4(), trigger_type='MANUAL', scheduled_slot=None, metrics={tr.FIELD: value})
        self.db.execute(insert(runs), data)
        self.db.commit()

    def test_valid_decision_reservation_before_transport_no_transaction_no_replay(self):
        ctx = self.prepare(('one', 'two'))
        writes = []
        def trace(conn, cursor, statement, params, context, executemany):
            if statement.lstrip().upper().startswith(('INSERT ', 'UPDATE ', 'DELETE ')):
                writes.append(statement)
        def adapter(req, model, cfg):
            self.assertFalse(self.db.in_transaction())
            row, _ = self.read(ctx)
            marker = row['metrics'][tr.FIELD]
            self.assertEqual(marker['status'], 'REQUEST_RESERVED')
            self.assertEqual(marker['usage_status'], 'UNKNOWN')
            self.assertEqual(marker['attempts'][0]['status'], 'RESERVED')
            self.assertEqual(model, llm.PRIMARY)
            self.assertEqual(len(req['candidates']), 2)
            self.assertIn('title', req['candidates'][0])
            return llm.Reply('OK', response(req), 100, 50)
        provider = Mock(side_effect=adapter)
        event.listen(self.engine, 'before_cursor_execute', trace)
        try:
            result = self.invoke(ctx, provider)
        finally:
            event.remove(self.engine, 'before_cursor_execute', trace)
        self.assertEqual(result['status'], 'VALID', result)
        self.assertEqual(set(result['candidate_ids'].values()), {'one', 'two'})
        self.assertEqual(result['usage_status'], 'KNOWN')
        self.assertEqual(result['experiments']['full_rerank'], ['c01', 'c02'])
        self.assertFalse(result['evaluation_authorized'])
        self.assertFalse(result['delivery_authorized'])
        self.assertFalse(result['fallback_authorized'])
        self.assertEqual(len(writes), 2)
        self.assertTrue(all('worker_cycle_runs' in sql for sql in writes))
        self.assertEqual(self.invoke(ctx, provider), result)
        provider.assert_called_once()
        self.assertEqual(self.read(ctx)[0]['metrics'][tr.FIELD], result)

    def test_full_rank_and_mutating_adapter_cannot_inject_id(self):
        ctx = self.prepare()
        def adapter(req, model, cfg):
            body = response(req)
            req['candidates'].clear()
            return llm.Reply('OK', body)
        result = self.invoke(ctx, adapter)
        self.assertEqual(result['status'], 'VALID', result)
        self.assertEqual(len(result['decision']['ranked_candidates']), 1)
        self.assertEqual(result['fallback_ids'], [])
        self.assertEqual(result['usage_status'], 'UNKNOWN')

    def test_disabled_missing_provider_zero_limit(self):
        ctx = self.prepare()
        provider = Mock()
        with patch.dict(os.environ, {'OPPORTUNITY_LLM_ENABLED': 'false'}), patch.object(self.db, 'execute') as sql:
            self.assertEqual(self.invoke(ctx, provider)['reason'], 'LLM_DISABLED')
            sql.assert_not_called()
        self.assertEqual(tr.run_shadow_reranking(self.db, ctx)['reason'], 'PROVIDER_NOT_APPROVED')
        with patch.dict(os.environ, {'OPPORTUNITY_MATH_FALLBACK_ENABLED': 'true'}):
            self.assertEqual(self.invoke(ctx, provider)['reason'], 'SHADOW_CONFIGURATION_REQUIRED')
        result = self.invoke(ctx, provider, replace(CONFIG, max_per_run=0))
        self.assertEqual(result['status'], 'SKIPPED_LIMIT', result)
        self.assertEqual(result['attempts'], [])
        provider.assert_not_called()

    def test_empty_shortlist_no_request(self):
        ctx = phase5.OpportunityCases.prepare(self)
        self.enterContext(patch.dict(os.environ, {'OPPORTUNITY_LLM_ENABLED': 'true', 'OPPORTUNITY_WATCHLIST': '[]'}))
        self.assertEqual(op.run_shadow_opportunity(self.db, ctx)['shortlist'], [])
        provider = Mock()
        result = self.invoke(ctx, provider)
        self.assertEqual(result['status'], 'SKIPPED_EMPTY', result)
        self.assertEqual(result['attempts'], [])
        provider.assert_not_called()

    def test_unknown_reservation_counts_and_direct_reserve(self):
        ctx = self.prepare()
        self.ledger(ctx, dict(version=llm.VERSION, status='REQUEST_RESERVED', attempts=[
            tr._reservation(llm.PRIMARY, datetime.now(timezone.utc), 100)]))
        provider = Mock(side_effect=lambda req, model, cfg: llm.Reply('OK', response(req)))
        result = self.invoke(ctx, provider, replace(CONFIG, rpd=1))
        self.assertEqual(result['status'], 'VALID', result)
        self.assertEqual(provider.call_args.args[1], llm.RESERVE)
        self.assertEqual(len(result['attempts']), 1)

    def test_both_model_quotas_exhausted(self):
        ctx = self.prepare()
        now = datetime.now(timezone.utc)
        self.ledger(ctx, dict(version=llm.VERSION, status='REQUEST_RESERVED', attempts=[
            dict(tr._reservation(llm.PRIMARY, now, 100), status='REQUEST_DAILY_QUOTA', finished_at=now.isoformat()),
            tr._reservation(llm.RESERVE, now, 100)]))
        provider = Mock()
        self.assertEqual(self.invoke(ctx, provider, replace(CONFIG, rpd=1))['reason'], 'MODEL_QUOTA_EXHAUSTED')
        provider.assert_not_called()

    def test_corrupt_ledger_fail_closed(self):
        ctx = self.prepare()
        self.ledger(ctx, None)
        provider = Mock()
        self.assertEqual(self.invoke(ctx, provider)['reason'], 'QUOTA_LEDGER_UNVERIFIED')
        provider.assert_not_called()

    def test_definite_request_quota_failover_and_one_market_read(self):
        ctx = self.prepare(('one', 'two'))
        requests = []
        def adapter(req, model, cfg):
            self.assertFalse(self.db.in_transaction())
            marker = self.read(ctx)[0]['metrics'][tr.FIELD]
            requests.append(req)
            if model == llm.PRIMARY:
                self.assertEqual(len(marker['attempts']), 1)
                return llm.Reply('REQUEST_DAILY_QUOTA')
            self.assertEqual(model, llm.RESERVE)
            self.assertEqual(marker['attempts'][0]['status'], 'REQUEST_DAILY_QUOTA')
            self.assertEqual(marker['attempts'][1]['status'], 'RESERVED')
            return llm.Reply('OK', response(req))
        provider = Mock(side_effect=adapter)
        with patch.object(m, 'read_comparable_market', wraps=m.read_comparable_market) as market:
            result = self.invoke(ctx, provider)
        market.assert_called_once()
        self.assertEqual(result['status'], 'VALID', result)
        self.assertEqual(result['model'], llm.RESERVE)
        self.assertEqual(requests[0], requests[1])
        self.assertEqual([a['status'] for a in result['attempts']], ['REQUEST_DAILY_QUOTA', 'OK'])
        self.assertEqual(self.invoke(ctx, provider), result)
        self.assertEqual(provider.call_count, 2)

    def test_three_access_failures_then_one_reserve(self):
        ctx = self.prepare()
        seen = []
        def adapter(req, model, cfg):
            self.assertFalse(self.db.in_transaction())
            marker = self.read(ctx)[0]['metrics'][tr.FIELD]
            self.assertEqual(len(marker['attempts']), len(seen)+1)
            self.assertEqual(marker['attempts'][-1]['status'], 'RESERVED')
            seen.append((model, req))
            if model == llm.PRIMARY:
                return llm.Reply(('HIGH_DEMAND','FORBIDDEN','CONNECTION_ERROR')[len(seen)-1])
            return llm.Reply('OK', response(req))
        provider = Mock(side_effect=adapter)
        with patch.object(tr.time, 'sleep'), patch.object(m,'read_comparable_market', wraps=m.read_comparable_market) as market:
            result = self.invoke(ctx, provider)
        market.assert_called_once()
        self.assertEqual(result['status'], 'VALID', result)
        self.assertEqual([model for model, _ in seen], [llm.PRIMARY]*3+[llm.RESERVE])
        self.assertTrue(all(req == seen[0][1] for _, req in seen))
        self.assertEqual([a['status'] for a in result['attempts']], ['HIGH_DEMAND','FORBIDDEN','CONNECTION_ERROR','OK'])
        self.assertEqual(self.invoke(ctx, provider), result)
        self.assertEqual(provider.call_count,4)
        self.assertFalse(result['delivery_authorized'])
        self.assertEqual(tr._quota(self.db, replace(CONFIG,rpd=3), datetime.now(timezone.utc),100)[llm.PRIMARY], 'RPD')
        self.db.rollback()

    def test_generic_rate_limit_has_bounded_attempts(self):
        ctx = self.prepare()
        provider = Mock(return_value=llm.Reply('RATE_LIMIT'))
        with patch.object(tr.time, 'sleep'):
            result = self.invoke(ctx, provider)
        self.assertEqual(result['status'], 'FAILED', result)
        self.assertEqual(result['reason'], 'RATE_LIMIT')
        self.assertEqual([call.args[1] for call in provider.call_args_list], [llm.PRIMARY]*3+[llm.RESERVE]*2)
        self.assertIsNone(result['decision'])

    def test_reserve_retry_succeeds_and_all_five_attempts_count(self):
        ctx = self.prepare()
        seen = []
        def adapter(req, model, cfg):
            self.assertFalse(self.db.in_transaction())
            marker = self.read(ctx)[0]['metrics'][tr.FIELD]
            self.assertEqual(len(marker['attempts']), len(seen)+1)
            self.assertEqual(marker['attempts'][-1]['status'], 'RESERVED')
            self.assertIsNone(marker['output_token_limit'])
            self.assertEqual(cfg.timeout_seconds, 150)
            seen.append((model, req))
            return llm.Reply('OK', response(req), 100, 32000) if len(seen) == 5 else llm.Reply('UNAVAILABLE')
        provider = Mock(side_effect=adapter)
        with patch.object(tr.time, 'sleep') as sleeper:
            result = self.invoke(ctx, provider)
        self.assertEqual(result['status'], 'VALID', result)
        self.assertEqual([model for model, _ in seen], [llm.PRIMARY]*3+[llm.RESERVE]*2)
        self.assertTrue(all(req == seen[0][1] for _, req in seen))
        self.assertEqual([call.args[0] for call in sleeper.call_args_list], [2,4,2])
        self.assertEqual(result['usage']['output_tokens'], 32000)
        self.assertEqual(result['prompt_version'], 'fa-opportunity-ranking-v5.1')
        self.assertEqual(self.invoke(ctx, provider), result)
        self.assertEqual(provider.call_count, 5)
        quota = tr._quota(self.db, replace(CONFIG, rpd=2), datetime.now(timezone.utc), 100)
        self.assertEqual(quota, {llm.PRIMARY:'RPD', llm.RESERVE:'RPD'})
        self.db.rollback()

    def test_direct_reserve_daily_quota_never_retried(self):
        ctx = self.prepare()
        self.ledger(ctx, dict(version=llm.VERSION, status='REQUEST_RESERVED', attempts=[
            tr._reservation(llm.PRIMARY, datetime.now(timezone.utc), 100)]))
        provider = Mock(return_value=llm.Reply('REQUEST_DAILY_QUOTA'))
        result = self.invoke(ctx, provider, replace(CONFIG, rpd=1))
        self.assertEqual(result['reason'], 'REQUEST_DAILY_QUOTA')
        self.assertEqual([a['model'] for a in result['attempts']], [llm.RESERVE])
        provider.assert_called_once()

    def test_reserve_local_daily_limit_prevents_retry(self):
        ctx = self.prepare()
        provider = Mock(side_effect=[llm.Reply('REQUEST_DAILY_QUOTA'), llm.Reply('UNAVAILABLE')])
        with patch.object(tr.time, 'sleep'):
            result = self.invoke(ctx, provider, replace(CONFIG, rpd=1))
        self.assertEqual(result['status'], 'FAILED', result)
        self.assertEqual(result['access_retry_stopped_reason'], 'RETRY_BUDGET_RPD')
        self.assertEqual(provider.call_count, 2)

    def test_success_on_second_primary_no_reserve(self):
        ctx = self.prepare()
        seen = []
        def adapter(req, model, cfg):
            seen.append(model)
            return llm.Reply('UNAVAILABLE') if len(seen) == 1 else llm.Reply('OK', response(req))
        provider = Mock(side_effect=adapter)
        with patch.object(tr.time, 'sleep'):
            result = self.invoke(ctx, provider)
        self.assertEqual(result['status'], 'VALID', result)
        self.assertEqual(seen, [llm.PRIMARY]*2)

    def test_local_daily_limit_during_retry_selects_reserve(self):
        ctx = self.prepare()
        def adapter(req, model, cfg):
            return llm.Reply('UNAVAILABLE') if model == llm.PRIMARY else llm.Reply('OK', response(req))
        provider = Mock(side_effect=adapter)
        with patch.object(tr.time, 'sleep'):
            result = self.invoke(ctx, provider, replace(CONFIG, rpd=1))
        self.assertEqual(result['status'], 'VALID', result)
        self.assertEqual([call.args[1] for call in provider.call_args_list], [llm.PRIMARY,llm.RESERVE])

    def test_minute_budget_not_bypassed_before_three_attempts(self):
        ctx = self.prepare()
        provider = Mock(return_value=llm.Reply('REQUEST_MINUTE_QUOTA'))
        with patch.object(tr.time, 'sleep'):
            result = self.invoke(ctx, provider)
        self.assertEqual(result['status'], 'FAILED', result)
        self.assertEqual(result['access_retry_stopped_reason'], 'RETRY_BUDGET_RPM')
        provider.assert_called_once()

    def test_invalid_model_output_is_not_access_failure(self):
        ctx = self.prepare()
        provider = Mock(return_value=llm.Reply('TRUNCATED'))
        result = self.invoke(ctx, provider)
        self.assertEqual(result['reason'], 'TRUNCATED')
        provider.assert_called_once()

    def test_reserve_ack_loss_no_second_dispatch(self):
        ctx = self.prepare()
        original = self.db.commit
        n = 0
        def commit():
            nonlocal n
            n += 1
            original()
            if n == 2:
                raise OSError('synthetic second reservation ACK loss')
        provider = Mock(return_value=llm.Reply('REQUEST_DAILY_QUOTA'))
        with patch.object(self.db, 'commit', side_effect=commit):
            self.assertEqual(self.invoke(ctx, provider)['status'], 'BLOCKED')
        provider.assert_called_once()
        stored = self.read(ctx)[0]['metrics'][tr.FIELD]
        self.assertEqual(stored['status'], 'REQUEST_RESERVED')
        self.assertEqual(len(stored['attempts']), 2)
        self.assertEqual(self.invoke(ctx, provider)['reason'], 'REQUEST_OUTCOME_UNKNOWN')
        provider.assert_called_once()

    def test_pacific_day_boundary(self):
        ctx = self.prepare()
        stamp = datetime(2026, 12, 13, 7, 59, tzinfo=timezone.utc)
        row, _ = self.read(ctx)
        data = dict(row)
        data.update(run_id=uuid4(), attempt_id=uuid4(), trigger_type='MANUAL', scheduled_slot=None,
                    started_at=stamp, finished_at=stamp, crawl_finished_at=stamp, process_finished_at=stamp,
                    metrics={tr.FIELD:dict(version=llm.VERSION, status='REQUEST_RESERVED',
                                           attempts=[tr._reservation(llm.PRIMARY, stamp, 100)])})
        self.db.execute(insert(runs), data)
        self.db.commit()
        self.assertEqual(tr._quota(self.db, replace(CONFIG, rpd=1), stamp+timedelta(seconds=30), 100)[llm.PRIMARY], 'RPD')
        self.assertIsNone(tr._quota(self.db, replace(CONFIG, rpd=1), stamp+timedelta(minutes=2), 100)[llm.PRIMARY])
        self.db.rollback()

    def test_market_exact_and_same_year_one_select(self):
        ctx = self.prepare()
        cutoff = op._stamp(self.read(ctx)[0]['started_at'])
        for i, (days, year, bucket, condition, price, valid, installment) in enumerate((
                (1, 1402, 2, 1, 190000000, 1, 0), (2, 1402, 2, 1, 210000000, 1, 0),
                (3, 1402, 3, 1, 250000000, 1, 0), (1, 1401, 2, 1, 999000000, 1, 0),
                (31, 1402, 2, 1, 999000000, 1, 0), (1, 1402, 2, 1, 999000000, 0, 0),
                (1, 1402, 2, 1, 999000000, 1, 1), (-1, 1402, 2, 1, 999000000, 1, 0),
                (1, 1402, None, None, 220000000, 1, 0),
                (2, 1402, 2, None, 240000000, 1, 0),
                (3, 1402, None, 1, 230000000, 1, 0),
                (1, 1402, 9, 1, 260000000, 1, 0),
                (1, 1402, 2, 4, 270000000, 1, 0))):
            token, stamp = 'old-'+str(i), cutoff-timedelta(days=days)
            self.db.add(RawListing(token=token, raw_json='{}', is_processed=1, crawled_at=stamp))
            self.db.add(ProcessedListing(token=token, created_at=stamp, real_brand='Honda',
                real_model='Click 150', city='تهران', is_copy=0, model_variant='DEFAULT', production_year=year,
                mileage_bucket=bucket, condition_tier=condition, price=price, status='PROCESSED_OK',
                is_valid_ad=valid, is_real_price=1, flag_installment=installment))
        self.db.commit()
        shortlist = self.read(ctx)[0]['metrics']['opportunity']['shortlist']
        statements = []
        def trace(conn, cursor, statement, params, context, executemany):
            if statement.lstrip().upper().startswith('SELECT'):
                statements.append(statement)
        m.begin_read(self.db)
        event.listen(self.engine, 'before_cursor_execute', trace)
        try:
            stats = m.read_comparable_market(self.db, shortlist, ctx.run_id, cutoff)['member']
        finally:
            event.remove(self.engine, 'before_cursor_execute', trace)
            self.db.rollback()
        self.assertEqual(len(statements), 1)
        self.assertEqual(stats, dict(same_year_samples_30d=8, same_year_median_toman=235000000,
                                     exact_samples_30d=2, exact_median_toman=200000000))
        m.begin_read(self.db)
        try:
            with patch.object(m, 'MAX_LOCAL_ROWS', 1):
                unknown = m.read_comparable_market(self.db, shortlist, ctx.run_id, cutoff)['member']
            self.assertTrue(all(v is None for v in unknown.values()))
        finally:
            self.db.rollback()

    def test_same_year_null_labels_still_observed_exact_zero(self):
        ctx = self.prepare()
        cutoff = op._stamp(self.read(ctx)[0]['started_at'])
        stamp = cutoff-timedelta(days=1)
        self.db.add(RawListing(token='old-null-labels', raw_json='{}', is_processed=1, crawled_at=stamp))
        self.db.add(ProcessedListing(token='old-null-labels', created_at=stamp, real_brand='Honda',
            real_model='Click 150', city='تهران', is_copy=0, model_variant='DEFAULT', production_year=1402,
            mileage_bucket=None, condition_tier=None, price=220000000, status='PROCESSED_OK',
            is_valid_ad=1, is_real_price=1, flag_installment=0))
        self.db.commit()
        shortlist = self.read(ctx)[0]['metrics']['opportunity']['shortlist']
        m.begin_read(self.db)
        try:
            stats = m.read_comparable_market(self.db, shortlist, ctx.run_id, cutoff)['member']
        finally:
            self.db.rollback()
        self.assertEqual(stats, dict(same_year_samples_30d=1, same_year_median_toman=220000000,
                                     exact_samples_30d=0, exact_median_toman=None))

    def test_reservation_ack_loss_never_dispatches_even_if_committed(self):
        ctx = self.prepare()
        original = self.db.commit
        def ack_lost():
            original()
            raise OSError('synthetic ACK loss')
        provider = Mock()
        with patch.object(self.db, 'commit', side_effect=ack_lost):
            self.assertEqual(self.invoke(ctx, provider)['status'], 'BLOCKED')
        self.assertEqual(self.read(ctx)[0]['metrics'][tr.FIELD]['status'], 'REQUEST_RESERVED')
        self.assertEqual(self.invoke(ctx, provider)['reason'], 'REQUEST_OUTCOME_UNKNOWN')
        provider.assert_not_called()

    def test_process_interruption_after_provider_call_does_not_retry(self):
        ctx = self.prepare()
        provider = Mock(side_effect=SystemExit(79))
        with self.assertRaises(SystemExit):
            self.invoke(ctx, provider)
        marker = self.read(ctx)[0]['metrics'][tr.FIELD]
        self.assertEqual(marker['usage_status'], 'UNKNOWN')
        self.assertEqual(self.invoke(ctx, provider)['reason'], 'REQUEST_OUTCOME_UNKNOWN')
        provider.assert_called_once()

    def test_timeout_is_charged_and_bounded(self):
        ctx = self.prepare()
        provider = Mock(side_effect=TimeoutError('private exception'))
        with patch.object(tr.time, 'sleep'):
            result = self.invoke(ctx, provider)
        self.assertEqual(result['status'], 'FAILED', result)
        self.assertEqual(result['reason'], 'TIMEOUT')
        self.assertEqual(result['attempts'][0]['status'], 'TIMEOUT')
        self.assertEqual(result['usage_status'], 'UNKNOWN')
        self.assertNotIn('private exception', json.dumps(result))
        self.assertEqual(result['fallback_ids'], [])
        self.assertEqual(self.invoke(ctx, provider), result)
        self.assertEqual(provider.call_count, 5)

    def test_canonical_changed_before_request(self):
        ctx = self.prepare()
        self.db.execute(update(ProcessedListing).where(ProcessedListing.token == 'member').values(price=160000000))
        self.db.commit()
        provider = Mock()
        self.assertEqual(self.invoke(ctx, provider)['status'], 'BLOCKED')
        provider.assert_not_called()

    def test_price_changed_during_transport_valid_response_accepted(self):
        ctx = self.prepare()
        def adapter(req, model, cfg):
            with Session(self.engine) as writer:
                writer.execute(update(m.S).where(m.S.c.id == 2).values(price_mid=201000000))
                writer.commit()
            return llm.Reply('OK', response(req), 100, 50)
        result = self.invoke(ctx, adapter)
        self.assertEqual(result['status'], 'VALID', result)
        self.assertIsNotNone(result['decision'])
        self.assertEqual(result['usage_status'], 'KNOWN')
        row = self.read(ctx)[0]
        self.assertEqual(row['run_status'], 'SUCCESS')
        self.assertEqual(row['metrics']['opportunity']['shortlist'][0]['economics']['cell']['price_mid'], 200_000_000)

    def test_final_ack_loss_keeps_decision_and_never_resends(self):
        ctx = self.prepare()
        original = self.db.commit
        n = 0
        def commit():
            nonlocal n
            n += 1
            original()
            if n == 2:
                raise OSError('synthetic response ACK loss')
        provider = Mock(side_effect=lambda req, model, cfg: llm.Reply('OK', response(req)))
        with patch.object(self.db, 'commit', side_effect=commit):
            self.assertEqual(self.invoke(ctx, provider)['status'], 'BLOCKED')
        self.assertEqual(self.read(ctx)[0]['metrics'][tr.FIELD]['status'], 'VALID')
        self.assertEqual(self.invoke(ctx, provider)['status'], 'VALID')
        provider.assert_called_once()


class SQLiteLLMTests(LLMTrackingCases, unittest.TestCase):
    def setUp(self):
        base.SQLiteProcessingTests.setUp(self)
        create_market_tables(self.engine)


@unittest.skipUnless(db_cases.PG_OPT_IN, 'PostgreSQL not explicitly requested (--postgres)')
class PostgreSQLLLMTests(LLMTrackingCases, unittest.TestCase):
    def setUp(self):
        base.PostgreSQLProcessingTests.setUp(self)
        create_market_tables(self.engine)

    def test_postgres_day_advisory_lock_serializes_other_reservations(self):
        from sqlalchemy.exc import DBAPIError
        ctx = self.prepare()
        tr._begin_write(self.db)
        try:
            with Session(self.engine) as writer:
                writer.execute(text("SET LOCAL lock_timeout = '100ms'"))
                with self.assertRaises(DBAPIError) as error:
                    writer.execute(text('SELECT pg_advisory_xact_lock(:namespace, 0)'),
                                   {'namespace': tr.BUDGET_LOCK})
                self.assertEqual(error.exception.orig.pgcode, '55P03')
                writer.rollback()
        finally:
            self.db.rollback()
        with Session(self.engine) as writer:
            tr._begin_write(writer)
            writer.rollback()
