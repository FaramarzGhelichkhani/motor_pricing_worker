"""Guarded Phase 6 durable budget and one-attempt tests; fake transport only."""
from dataclasses import replace
from datetime import timedelta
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
from core.models import ProcessedListing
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
        def adapter(req, cfg):
            self.assertFalse(self.db.in_transaction())
            row, _ = self.read(ctx)
            marker = row['metrics'][tr.FIELD]
            self.assertEqual(marker['status'], 'REQUEST_RESERVED')
            self.assertEqual(marker['usage_status'], 'UNKNOWN')
            self.assertEqual(marker['reserved_microusd'], 100)
            self.assertEqual(len(req['candidates']), 2)
            self.assertNotIn('title', json.dumps(req))
            return llm.Reply('OK', response(req), 100, 50, 20)
        provider = Mock(side_effect=adapter)
        event.listen(self.engine, 'before_cursor_execute', trace)
        try:
            result = self.invoke(ctx, provider)
        finally:
            event.remove(self.engine, 'before_cursor_execute', trace)
        self.assertEqual(result['status'], 'VALID', result)
        self.assertEqual(result['candidate_ids'], {'c01': 'one', 'c02': 'two'})
        self.assertEqual(result['usage_status'], 'KNOWN')
        self.assertEqual(result['experiments']['full_rerank'], ['c01'])
        self.assertFalse(result['evaluation_authorized'])
        self.assertFalse(result['delivery_authorized'])
        self.assertFalse(result['fallback_authorized'])
        self.assertEqual(len(writes), 2)
        self.assertTrue(all('worker_cycle_runs' in sql for sql in writes))
        self.assertEqual(self.invoke(ctx, provider), result)
        provider.assert_called_once()
        self.assertEqual(self.read(ctx)[0]['metrics'][tr.FIELD], result)

    def test_zero_valid_not_fallback_and_mutating_adapter_cannot_inject_id(self):
        ctx = self.prepare()
        def adapter(req, cfg):
            body = response(req, 0)
            req['candidates'].clear()
            return llm.Reply('OK', body)
        result = self.invoke(ctx, adapter)
        self.assertEqual(result['status'], 'VALID', result)
        self.assertEqual(result['decision']['selected'], [])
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
        result = self.invoke(ctx, provider, replace(CONFIG, max_selected=0))
        self.assertEqual(result['status'], 'SKIPPED_LIMIT', result)
        self.assertEqual(result['reserved_microusd'], 0)
        provider.assert_not_called()

    def test_empty_shortlist_no_request(self):
        ctx = phase5.OpportunityCases.prepare(self)
        self.enterContext(patch.dict(os.environ, {'OPPORTUNITY_LLM_ENABLED': 'true', 'OPPORTUNITY_WATCHLIST': '[]'}))
        self.assertEqual(op.run_shadow_opportunity(self.db, ctx)['shortlist'], [])
        provider = Mock()
        result = self.invoke(ctx, provider)
        self.assertEqual(result['status'], 'SKIPPED_EMPTY', result)
        self.assertEqual(result['reserved_microusd'], 0)
        provider.assert_not_called()

    def test_unknown_reservation_counts_in_daily_budget(self):
        ctx = self.prepare()
        self.ledger(ctx, dict(version=llm.VERSION, status='REQUEST_RESERVED', reserved_microusd=150,
                              daily_budget_microusd=200, budget_overrun=False))
        provider = Mock()
        self.assertEqual(self.invoke(ctx, provider)['reason'], 'DAILY_SHADOW_BUDGET_EXHAUSTED')
        provider.assert_not_called()
        self.assertNotIn(tr.FIELD, self.read(ctx)[0]['metrics'])

    def test_corrupt_or_overrun_ledger_fail_closed(self):
        ctx = self.prepare()
        self.ledger(ctx, None)
        provider = Mock()
        self.assertEqual(self.invoke(ctx, provider)['reason'], 'BUDGET_LEDGER_UNVERIFIED')
        provider.assert_not_called()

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

    def test_timeout_is_charged_and_no_fallback(self):
        ctx = self.prepare()
        provider = Mock(side_effect=TimeoutError('private exception'))
        result = self.invoke(ctx, provider)
        self.assertEqual(result['status'], 'FAILED', result)
        self.assertEqual(result['reason'], 'TIMEOUT')
        self.assertEqual(result['reserved_microusd'], CONFIG.reservation_microusd)
        self.assertEqual(result['usage_status'], 'UNKNOWN')
        self.assertNotIn('private exception', json.dumps(result))
        self.assertEqual(result['fallback_ids'], [])
        self.assertEqual(self.invoke(ctx, provider), result)
        provider.assert_called_once()

    def test_canonical_changed_before_request(self):
        ctx = self.prepare()
        self.db.execute(update(ProcessedListing).where(ProcessedListing.token == 'member').values(price=160000000))
        self.db.commit()
        provider = Mock()
        self.assertEqual(self.invoke(ctx, provider)['status'], 'BLOCKED')
        provider.assert_not_called()

    def test_release_changed_during_transport_valid_response_discarded(self):
        ctx = self.prepare()
        def adapter(req, cfg):
            with Session(self.engine) as writer:
                writer.execute(update(m.S).where(m.S.c.id == 2).values(price_mid=201000000))
                writer.commit()
            return llm.Reply('OK', response(req), 100, 50, 10)
        result = self.invoke(ctx, adapter)
        self.assertEqual(result['status'], 'FAILED', result)
        self.assertEqual(result['reason'], 'INPUT_CHANGED_AFTER_REQUEST')
        self.assertIsNone(result['decision'])
        self.assertEqual(result['usage_status'], 'KNOWN')
        self.assertEqual(self.read(ctx)[0]['run_status'], 'SUCCESS')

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
        provider = Mock(side_effect=lambda req, cfg: llm.Reply('OK', response(req)))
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
        day = self.read(ctx)[0]['operational_day']
        tr._begin_write(self.db, day)
        try:
            with Session(self.engine) as writer:
                writer.execute(text("SET LOCAL lock_timeout = '100ms'"))
                with self.assertRaises(DBAPIError) as error:
                    writer.execute(text('SELECT pg_advisory_xact_lock(:namespace, :day)'),
                                   {'namespace': tr.BUDGET_LOCK, 'day': day.toordinal()})
                self.assertEqual(error.exception.orig.pgcode, '55P03')
                writer.rollback()
        finally:
            self.db.rollback()
        with Session(self.engine) as writer:
            tr._begin_write(writer, day)
            writer.rollback()
