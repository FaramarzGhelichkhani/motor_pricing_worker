"""Phase 3: exercise actual orchestration with synthetic SQL and scientific spies.

The guarded runner also checks actual frozen scientific apply/fit parity below.
"""
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

if os.getenv('PHASE1A_ISOLATED_TEST') != '1':
    raise unittest.SkipTest('Use python tests/run_phase1a_tests.py')

import numpy as np
import pandas as pd
from sqlalchemy import Integer
from tasks import reference_cache as rc
from tasks import update_processed_listings as task
from test_reference_cache import fixture, SHA, KEY, directory_sync_fixture


def inputs():
    identity = pd.DataFrame({'motorcycle_model_id': [7, 8, 7], 'real_brand': [' Honda ', 'Kavir', 'HONDA'],
                             'real_model': ['Click 150'] * 3, 'is_original': [True, False, True],
                             'parent_id': [1, 1, 1]})
    target = pd.DataFrame({'token': ['first', 'second', 'unknown'], 'real_brand': ['HONDA', 'Kavir', 'Missing'],
                           'real_model': ['Click 150'] * 3, 'is_copy': [0, 1, 0],
                           'production_year': [1402, 1403, 1404], 'flag_new': [0, 0, 1],
                           'publish_date': ['1405-06-01'] * 3, 'created_at': ['2026-09-01'] * 3,
                           'price': [200000000, 70000000, 80000000], 'mileage_bucket': [1, 2, 0],
                           'title': ['Click ABS', 'Click', 'Click'], 'description': [''] * 3})
    history = target.drop(columns=['token']).copy()
    return target, identity, history


class CaptureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.enterContext(directory_sync_fixture())
        self.receipt = None

    def run_update(self, enabled, *, dry=False, fail_batch=False, fail_verify=False, fail_export=False, empty=False):
        target, identity, history = inputs()
        _, copy_ref, registry = fixture()
        db = Mock()
        db.bind = object()
        django = Mock()
        django.bind = object()
        db.execute.return_value.rowcount = 1
        if fail_batch:
            db.commit.side_effect = [None, RuntimeError('synthetic batch failure')]
        queries, events, writes = [], [], []
        db.commit.side_effect = db.commit.side_effect if fail_batch else lambda: events.append('commit')
        db.execute.side_effect = lambda stmt, params: (writes.append((str(stmt), dict(params))),
                                                       db.execute.return_value)[1]
        def read_sql(stmt, bind, **kw):
            sql = str(stmt)
            queries.append((sql, 'django' if bind is django.bind else 'worker', kw))
            if 'FROM motor_motormodel' in sql:
                return identity.copy()
            if 'COUNT(*) AS total' in sql:
                events.append('verify')
                if fail_verify:
                    raise RuntimeError('synthetic verification failure')
                return pd.DataFrame({'total': [len(target)]})
            if 'lookback_days' in sql:
                return history.copy()
            return target.iloc[:0].copy() if empty else target.copy()
        def corrected(frame, *, price_reference):
            self.assertIs(price_reference, copy_ref)
            self.assertEqual(frame['is_original'].iloc[:2].tolist(), [True, False])
            self.assertTrue(pd.isna(frame['is_original'].iloc[2]))
            return frame.assign(copy_label_decision_reason='fixture', copy_price_evidence_status='fixture')
        def variant(frame, *, return_registry=False):
            out = frame.assign(model_variant=['ABS', 'DEFAULT', 'DEFAULT'])
            return (out, registry) if return_registry else out
        columns = [{'name': name, 'type': Integer()} for name in ('brand_model_raw', 'created_at',
                                                                    'publish_date', 'is_copy')]
        original_publish = rc.publish_bundle
        def publish(directory, bundle, *, receipt_key):
            events.append('publish')
            if fail_export:
                raise OSError('synthetic export failure')
            result = original_publish(directory, bundle, receipt_key=receipt_key)
            self.receipt = result[0]
            return result
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {'WORKER_REFERENCE_EXPORT_ENABLED': str(enabled).lower(),
                'WORKER_REFERENCE_CACHE_DIR': str(self.directory), 'WORKER_REFERENCE_SOURCE_COMMIT': SHA,
                'WORKER_REFERENCE_RECEIPT_KEY': KEY.hex()}))
            worker = stack.enter_context(patch.object(task, 'SessionLocal', return_value=db))
            site = stack.enter_context(patch.object(task, 'DjangoSession', return_value=django))
            stack.enter_context(patch.object(task, 'inspect', return_value=Mock(get_columns=Mock(return_value=columns))))
            stack.enter_context(patch.object(task.pd, 'read_sql', side_effect=read_sql))
            fit = stack.enter_context(patch.object(task, 'fit_price_reference', return_value=copy_ref))
            stack.enter_context(patch.object(task, '_correct_is_copy_labels', side_effect=corrected))
            registry_fit = stack.enter_context(patch.object(task, '_add_model_variant', side_effect=variant))
            stack.enter_context(patch.object(task, '_build_condition_features', side_effect=lambda df: df.assign(condition_tier=[1, 2, 1])))
            sleep = stack.enter_context(patch.object(task.time, 'sleep'))
            stack.enter_context(patch.object(task, 'BATCH_SIZE', 2))
            stack.enter_context(patch.object(task, 'DRY_RUN', dry))
            stack.enter_context(patch.object(rc, 'publish_bundle', side_effect=publish))
            if fail_batch or fail_verify:
                with self.assertRaises(RuntimeError):
                    task.update_main()
            else:
                task.update_main()
            worker.assert_called_once_with()
            db.close.assert_called_once()
            self.assertEqual(site.call_count, 0 if empty else 1)
            self.assertEqual(fit.call_count, 0 if empty else 1)
            self.assertEqual(registry_fit.call_count, 0 if empty else 1)
            if not empty:
                self.assertEqual(registry_fit.call_args.kwargs, {'return_registry': True} if enabled else {})
            if not (dry or fail_batch or fail_verify or empty):
                self.assertEqual(sleep.call_count, 2)
            self.assertEqual(sum(q[1] == 'django' for q in queries), 0 if empty else 1)
        return queries, writes, events

    def test_on_off_exact_query_and_update_parity(self):
        off = self.run_update(False)
        self.assertEqual(list(self.directory.iterdir()), [])
        on = self.run_update(True)
        self.assertEqual(off[:2], on[:2])
        self.assertEqual(off[2], ['commit', 'commit', 'verify'])
        self.assertEqual(on[2], ['commit', 'commit', 'verify', 'publish'])
        file, = self.directory.glob('*.json')
        data = rc.load_bundle(self.directory, self.receipt, receipt_key=KEY, expected_source_commit=SHA, expected_year=1405,
                              min_cutoff=datetime.now(timezone.utc) - timedelta(minutes=5), max_age=timedelta(hours=1))
        self.assertEqual(data['identity_snapshot']['motorcycle_model_id'].tolist(), [7, 8])
        self.assertEqual(data['identity_snapshot']['is_original'].tolist(), [True, False])
        self.assertEqual(data['manifest']['fit_input_counts']['target_rows'], 3)
        self.assertEqual(data['manifest']['fit_input_counts']['history_rows'], 3)
        self.assertEqual(data['manifest']['fit_input_counts']['variant_fit_rows'], 3)
        self.assertEqual(data['manifest']['fit_input_counts']['canonical_updated_rows'], 2)

    def test_dry_run_and_empty_target_never_publish(self):
        self.run_update(True, dry=True)
        self.run_update(True, empty=True)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_failed_batch_and_verification_never_publish(self):
        self.run_update(True, fail_batch=True)
        self.run_update(True, fail_verify=True)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_export_failure_after_commits_does_not_change_canonical(self):
        off = self.run_update(False)
        failed = self.run_update(True, fail_export=True)
        self.assertEqual(off[:2], failed[:2])
        self.assertEqual(failed[2], ['commit', 'commit', 'verify', 'publish'])
        self.assertEqual(list(self.directory.iterdir()), [])


class ScientificRoundtripTests(unittest.TestCase):
    def test_actual_fit_and_apply_roundtrip(self):
        from ml_engine.copy_label_cleaning import fit_price_reference, predict_price_evidence
        from ml_engine.variant_labeling_v2 import _add_model_variant
        # 200 synthetic historical rows, two clear price bands across two years.
        rows = []
        for year in (1401, 1402):
            for i in range(100):
                low = i < 50
                rows.append(dict(real_brand=('SyntheticLocalA' if i % 2 else 'SyntheticLocalB') if low else 'Honda',
                                 real_model='Click 150', production_year=year,
                                 price=(60000000 if low else 180000000) + (i % 5) * 100000,
                                 publish_date='1405-06-01', is_real_price=1, source='ads'))
        history = pd.DataFrame(rows)
        reference = fit_price_reference(history)
        self.assertTrue(reference['families'])
        target = history.copy().assign(motorcycle_model_id=7, is_copy=0, age=2, mileage_bucket=1,
                                       title='single cylinder ABS', description='')
        original = _add_model_variant(target)
        labeled, registry = _add_model_variant(target, return_registry=True)
        pd.testing.assert_frame_equal(original, labeled)
        identity, _, _ = fixture()
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as directory, directory_sync_fixture():
            bundle = rc.make_bundle(identity, reference, registry, source_commit=SHA, cutoff=now,
                                    year=1405, manifest={'status': 'CANONICAL_UPDATE_VERIFIED'})
            receipt, _ = rc.publish_bundle(directory, bundle, receipt_key=KEY)
            loaded = rc.load_bundle(directory, receipt, receipt_key=KEY, expected_source_commit=SHA, expected_year=1405,
                                    min_cutoff=now, max_age=timedelta(hours=1))
            pd.testing.assert_frame_equal(predict_price_evidence(target, reference),
                                          predict_price_evidence(target, loaded['copy_price_reference']))
            pd.testing.assert_frame_equal(original, _add_model_variant(target, registry=loaded['variant_registry']))
