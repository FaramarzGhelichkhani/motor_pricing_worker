"""Phase 4 scientific parity and durable shadow evidence, synthetic fixtures only."""
from dataclasses import replace
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

if os.getenv('PHASE1A_ISOLATED_TEST') != '1':
    raise unittest.SkipTest('Use python tests/run_phase1a_tests.py')

import pandas as pd
from sqlalchemy import event, select, update, text, insert
from sqlalchemy.exc import DBAPIError
from sqlalchemy.sql.dml import Update
from sqlalchemy.orm import Session
from core.models import RawListing, ProcessedListing
from core.operational_models import cycle_runs as runs, cycle_members as members
from opportunities import enrichment as en
from tasks import reference_cache as rc
from tasks import update_processed_listings as um
from tasks import processing_tracking as pt
from ml_engine import copy_label_cleaning as copy, variant_labeling_v2 as variant, condition_dropin as condition
import test_worker_processing_tracking as base
import test_worker_run_tracking as db_cases
from test_reference_cache import KEY, SHA, directory_sync_fixture


def bundle():
    month = 1405*12 + 6
    band = dict(low=math.log(70_000_000), high=math.log(200_000_000), sd_low=.1, sd_high=.1,
                n=200, method='fixture')
    reference = dict(schema='copy_price_reference_v10', config=copy.PriceClusterConfig().__dict__,
        families={'click 150': dict(train_min_month=month, train_max_month=month, ref_month=month,
                  monthly_slope=0., year_bands={'1402': band})})
    identity = pd.DataFrame({'__brand_key': pd.Series(['honda', 'kavir', 'benelli'], dtype='string'),
        '__model_key': pd.Series(['click 150', 'click 150', 'bn 250'], dtype='string'),
        'motorcycle_model_id': pd.Series([7, 8, 9], dtype='Int64'),
        'is_original': pd.Series([True, False, True], dtype='boolean')})
    return dict(identity_snapshot=identity, copy_price_reference=reference,
                variant_registry={'version': 'variant_v2', 'enabled': {'id:7|copy:0': ['ABS', 'TCS'],
                                                                      'id:8|copy:1': ['ABS']}},
                effective_jalali_year=1405)


def ad(token='good', **kw):
    row = dict(token=token, title='هوندا کلیک اصل ABS TCS', description='', real_brand=' Honda ',
        real_model='Click 150', is_copy=0, brand_model_raw='Honda Click',
        created_at=datetime(2026, 9, 1, tzinfo=timezone.utc), publish_date='1405-06-01',
        label_weight=1., flag_installment=0, production_year=1402, mileage=5000, mileage_bucket=2,
        price=200_000_000, engine_condition='سالم و پلمپ', body_condition='کاملا سالم',
        technical_score=5, flag_accident=0, flag_engine_issue=0, flag_new=0, is_real_price=1)
    row.update(kw)
    return row


def frame(*rows):
    return pd.DataFrame(list(rows), columns=list(en.canonical_columns(True)))


def canonical_apply(data, ref):
    # Independent reference path: exactly the existing Update Main preparation.
    raw_identity = ref['identity_snapshot'].rename(columns={'__brand_key': 'real_brand', '__model_key': 'real_model'})
    raw_identity = raw_identity.assign(parent_id=1)
    with patch.object(um.pd, 'read_sql', return_value=raw_identity):
        df = um._attach_django_model_identity(data, object_with_bind())
    df = um._set_publish_date(df)
    df['production_year'] = pd.to_numeric(df['production_year'], errors='coerce')
    df['age'] = (um.CURRENT_JALALI_YEAR - df['production_year']).clip(lower=0)
    df['production_age'] = df['age']
    df['is_brand_new'] = pd.to_numeric(df['flag_new'], errors='coerce').fillna(0).astype(bool)
    df['is_copy'] = pd.to_numeric(df['is_copy'], errors='coerce').fillna(0).astype(int)
    df = copy._correct_is_copy_labels(df, price_reference=ref['copy_price_reference'])
    df = variant._add_model_variant(df, registry=ref['variant_registry'])
    return condition._build_condition_features(df)


class object_with_bind:
    bind = object()


class ScientificEnrichmentTests(unittest.TestCase):
    def test_exact_canonical_input_and_frozen_apply_parity(self):
        ref = bundle()
        original = frame(ad(), ad('copy', real_brand='Kavir', is_copy=1, title='کلیک طرح ABS',
                                   brand_model_raw='Click 150', price=70_000_000),
                         ad('unknown', real_brand='Missing', engine_condition=None, body_condition=None,
                            technical_score=None, production_year=None))
        before = original.copy(deep=True)
        frozen_before = rc._hash(rc._encode((ref['copy_price_reference'], ref['variant_registry'])))
        expected = canonical_apply(original, ref)
        with patch.object(copy, 'fit_price_reference', side_effect=AssertionError('forbidden fit')), patch.object(
                variant, '_fit_variant_registry', side_effect=AssertionError('forbidden fit')):
            actual, evidence = en.enrich_listings(original, ref)
        pd.testing.assert_frame_equal(actual, expected)
        pd.testing.assert_frame_equal(original, before)
        self.assertEqual(rc._hash(rc._encode((ref['copy_price_reference'], ref['variant_registry']))), frozen_before)
        self.assertEqual(list(evidence), ['good', 'copy', 'unknown'])
        self.assertIn('IDENTITY_UNMATCHED', evidence['unknown']['reason_codes'])
        self.assertEqual(evidence['good']['labels']['is_original'], True)
        self.assertEqual(evidence['copy']['labels']['is_original'], False)
        self.assertEqual(evidence['good']['labels']['model_variant'], 'ABS+TCS')

    def test_full_orm_columns_do_not_change_scientific_input(self):
        original = frame(ad('unknown', title='هوندا کلیک اصل ABS', engine_condition=None,
                            body_condition=None, technical_score=None))
        extra = original.assign(flag_clean=1, model_variant='BAD', condition_tier=1,
                                source='factory', engine_condition_raw='نیاز به تعمیر', age=999)
        ref = bundle()
        pd.testing.assert_frame_equal(en.canonical_input(extra), original)
        restricted, evidence = en.enrich_listings(extra, ref)
        expected = canonical_apply(original, ref)
        pd.testing.assert_frame_equal(restricted, expected)
        self.assertTrue(pd.isna(restricted.loc[0, 'condition_tier']))
        self.assertIn('CONDITION_UNVERIFIED', evidence['unknown']['reason_codes'])
        # Negative control: passing a full ORM-style frame can manufacture Tier 1.
        full = expected.drop(columns=['condition_tier']).assign(flag_clean=1)
        self.assertEqual(condition._build_condition_features(full).loc[0, 'condition_tier'], 1)

    def test_full_cohort_single_and_subset_parity(self):
        data = frame(ad(), ad('bn', title='بنلی BN 250 اصل تک سیلندر', real_brand='Benelli', real_model='BN 250'),
                     ad('missing-year', production_year=None), ad('default', title='هوندا کلیک اصل'))
        ref = bundle()
        full, _ = en.enrich_listings(data, ref)
        # Keep identical frozen references and projected dtypes; no subset fitting.
        for positions in ([0], [1], [2], [3], [0, 2], [1, 3]):
            subset, _ = en.enrich_listings(data.iloc[positions], ref)
            pd.testing.assert_frame_equal(subset, full.iloc[positions].reset_index(drop=True))

    def test_risk_reasons_not_scientific_relabeling(self):
        data = frame(ad('price-only', title='کلیک ABS'), ad('default', title='هوندا کلیک اصل'),
            ad('conflict', title='هوندا کلیک اصل طرح ABS'),
            ad('bad-km', mileage=-1, mileage_bucket=1), ad('wrong-bucket', mileage=5000, mileage_bucket=1),
            ad('zero-new', mileage=0, mileage_bucket=0, flag_new=1),
            ad('missing-km', mileage=None, mileage_bucket=99),
            ad('condition-conflict', body_condition='تصادفی'),
            ad('bn', title='بنلی BN 250 اصل تک سیلندر', real_brand='Benelli', real_model='BN 250'),
            ad('variant-conflict', title='بنلی BN 250 اصل تک سیلندر دو سیلندر', real_brand='Benelli', real_model='BN 250'))
        _, e = en.enrich_listings(data, bundle())
        expected = {'conflict': 'COPY_REVIEW_REQUIRED', 'bad-km': 'MILEAGE_BUCKET_UNVERIFIED',
            'wrong-bucket': 'MILEAGE_BUCKET_UNVERIFIED', 'missing-km': 'MILEAGE_BUCKET_UNVERIFIED',
            'condition-conflict': 'CONDITION_CONFLICT', 'variant-conflict': 'VARIANT_CONFLICT'}
        for token, reason in expected.items():
            self.assertIn(reason, e[token]['reason_codes'])
        self.assertNotIn('COPY_INDEPENDENT_EVIDENCE_UNVERIFIED', e['price-only']['reason_codes'])
        self.assertEqual(e['default']['labels']['model_variant'], 'DEFAULT')
        self.assertNotIn('VARIANT_UNVERIFIED', e['default']['reason_codes'])
        self.assertNotIn('MILEAGE_BUCKET_UNVERIFIED', e['zero-new']['reason_codes'])
        self.assertEqual(e['bn']['diagnostics']['copy_price_evidence_status'], 'missing_family_reference')
        self.assertNotIn('COPY_INDEPENDENT_EVIDENCE_UNVERIFIED', e['bn']['reason_codes'])
        self.assertEqual(e['bn']['labels']['model_variant'], 'SINGLE_CYLINDER')

    def test_native_diagnostics_not_new_scientific_vetoes(self):
        # Native V2 DEFAULT/confidence=0 and V10 price-only evidence are not
        # blanket reasons to exclude a scientifically valid label.
        original = ad()
        labels = dict(motorcycle_model_id=7, is_original=True, is_copy=0,
            copy_label_review_flag=0, copy_label_db_mismatch=1,
            copy_label_evidence_text=None, copy_label_evidence_price=0,
            model_variant='DEFAULT', variant_confidence=0, variant_conflict=0,
            variant_cylinder_evidence='none', condition_tier=1,
            condition_conflict=0, condition_unknown=0, condition_confidence=0)
        self.assertEqual(en._risk(original, labels, '1405-06-01', 1405), [])
        for field, value, reason in (
                ('copy_label_review_flag', 1, 'COPY_REVIEW_REQUIRED'),
                ('variant_conflict', 1, 'VARIANT_CONFLICT'),
                ('model_variant', None, 'VARIANT_UNVERIFIED'),
                ('condition_conflict', 1, 'CONDITION_CONFLICT'),
                ('condition_unknown', 1, 'CONDITION_UNVERIFIED'),
                ('condition_tier', None, 'CONDITION_UNVERIFIED'),
                ('motorcycle_model_id', None, 'IDENTITY_UNMATCHED')):
            with self.subTest(field=field):
                self.assertIn(reason, en._risk(original, dict(labels, **{field: value}), '1405-06-01', 1405))

    def test_all_forbidden_scientific_and_django_entrypoints(self):
        from ml_engine import _01_data_prep as prep
        forbidden = ((copy, 'fit_price_reference'), (variant, '_fit_variant_registry'),
                     (um, 'fit_price_reference'), (um, '_get_price_reference'),
                     (um, 'DjangoSession'), (prep, 'fit_price_reference'),
                     (prep, '_add_mileage_features'), (prep.DataPreprocessor, 'clean_and_prepare'))
        with ExitStack() as stack:
            spies = [stack.enter_context(patch.object(module, name, side_effect=AssertionError(name)))
                     for module, name in forbidden]
            labeled, evidence = en.enrich_listings(frame(ad(), ad('default', title='هوندا کلیک اصل')), bundle())
            self.assertEqual(len(labeled), 2)
            self.assertEqual(set(evidence), {'good', 'default'})
            for spy in spies:
                spy.assert_not_called()

    def test_missing_optional_date_and_duplicate_or_ambiguous_identity(self):
        data = frame(ad(created_at='1405-06-01')).drop(columns='publish_date')
        result, evidence = en.enrich_listings(data, bundle())
        self.assertEqual(result.loc[0, 'publish_date'], '1405-06-01')
        self.assertIn('PUBLICATION_DATE_UNVERIFIED', evidence['good']['reason_codes'])
        with self.assertRaises(en.EnrichmentUnavailable):
            en.canonical_input(frame(ad(), ad()))
        ref = bundle()
        ref['identity_snapshot'] = pd.concat([ref['identity_snapshot'], ref['identity_snapshot']])
        with self.assertRaises(rc.ReferenceUnavailable):
            en.enrich_listings(frame(ad()), ref)

    def test_empty_and_reference_mismatch(self):
        labeled, evidence = en.enrich_listings(frame(), bundle())
        self.assertTrue(labeled.empty)
        self.assertEqual(evidence, {})
        ref = dict(bundle(), effective_jalali_year=1406)
        with self.assertRaises(en.EnrichmentUnavailable):
            en.enrich_listings(frame(ad()), ref)
        with self.assertRaises(en.EnrichmentUnavailable):
            en.enrich_listings(frame(ad()), dict(bundle(), variant_registry=None))


class EnrichmentDBCases:
    new_run = base.ProcessingCases.new_run
    outcome = base.ProcessingCases.outcome
    read = base.ProcessingCases.read
    finish = base.ProcessingCases.finish

    def setup_pin(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(directory_sync_fixture())
        now = datetime.now(timezone.utc) - timedelta(minutes=5)
        data = bundle()
        packed = rc.make_bundle(data['identity_snapshot'], data['copy_price_reference'], data['variant_registry'],
            source_commit=SHA, cutoff=now, created_at=now, year=1405, manifest={'status': 'CANONICAL_UPDATE_VERIFIED'})
        receipt, _ = rc.publish_bundle(temp.name, packed, receipt_key=KEY)
        self.enterContext(patch.dict(os.environ, {'WORKER_ENRICHMENT_ENABLED': 'true',
            'WORKER_ENRICHMENT_RECEIPT': json.dumps(receipt), 'WORKER_ENRICHMENT_MAX_AGE_MINUTES': '60',
            'WORKER_ENRICHMENT_MIN_CUTOFF': now.isoformat(), 'WORKER_ENRICHMENT_SOURCE_COMMIT': SHA,
            'WORKER_REFERENCE_CACHE_DIR': temp.name, 'WORKER_REFERENCE_RECEIPT_KEY': KEY.hex()}))
        return receipt

    def populated(self, token, **kw):
        self.outcome(token)
        values = {k: v for k, v in ad(token, **kw).items() if k not in ('token', 'label_weight', 'created_at')}
        self.db.execute(update(ProcessedListing).where(ProcessedListing.token == token).values(**values))
        self.db.commit()

    def test_only_run_members_and_operational_write(self):
        receipt = self.setup_pin()
        ctx = self.new_run(('member', 'other', 'invalid', 'unpriced'))
        self.populated('member')
        self.populated('other', title='هوندا کلیک اصل', price=200_000_000)
        self.outcome('invalid', 'INVALID_AD', 0)
        self.populated('unpriced', is_real_price=0)
        self.finish(ctx)
        self.db.add(ProcessedListing(token='backlog', status='PROCESSED_OK', is_valid_ad=1, is_real_price=1))
        self.db.commit()
        before = self.db.execute(select(ProcessedListing.__table__).order_by(ProcessedListing.token)).all()
        self.db.rollback()
        statements = []
        def capture(conn, cursor, statement, params, context, executemany):
            statements.append(statement)
        event.listen(self.engine, 'before_cursor_execute', capture)
        try:
            with patch.object(um, 'DjangoSession', side_effect=AssertionError('forbidden Django access')) as site:
                report = en.run_shadow_enrichment(self.db, ctx)
                site.assert_not_called()
        finally:
            event.remove(self.engine, 'before_cursor_execute', capture)
        row, outcomes = self.read(ctx)
        self.assertEqual(report['status'], 'COMPLETE')
        self.assertEqual(report['scientific_input_count'], 2)
        self.assertEqual(report['input_contract']['columns'], list(en.canonical_columns(True)))
        self.assertNotIn('flag_clean', report['input_contract']['dtypes'])
        self.assertEqual(set(report['members']), {'member', 'other', 'invalid', 'unpriced'})
        self.assertEqual(report['members']['invalid']['status'], 'SKIPPED')
        self.assertEqual(report['members']['unpriced']['status'], 'SKIPPED')
        self.assertEqual(report['reference']['reference_version'], receipt['version'])
        self.assertEqual(report['reference']['publication_id'], receipt['publication_id'])
        self.assertIn(report['canonical_recheck_policy'], ('ROW_SHARE_LOCKS', 'SQLITE_IMMEDIATE'))
        self.assertGreaterEqual(report['canonical_recheck_seconds'], 0)
        self.assertTrue(report['canonical_revalidated_at'])
        self.assertEqual(row['metrics']['enrichment'], report)
        self.assertEqual(row['evaluation_status'], 'BLOCKED')
        self.assertFalse(report['evaluation_authorized'])
        self.assertFalse(report['delivery_authorized'])
        self.assertEqual(before, self.db.execute(select(ProcessedListing.__table__).order_by(ProcessedListing.token)).all())
        self.db.rollback()
        writes = [s for s in statements if s.lstrip().upper().startswith(('INSERT ', 'UPDATE ', 'DELETE '))]
        self.assertEqual(len(writes), 1)
        self.assertIn('worker_cycle_runs', writes[0])
        self.assertEqual(en.run_shadow_enrichment(self.db, ctx)['status'], 'BLOCKED')
        self.assertEqual(self.read(ctx)[0]['metrics']['enrichment'], report)

    def test_reference_missing_stale_and_wrong_receipt_are_isolated(self):
        self.setup_pin()
        for i, change in enumerate(({'WORKER_ENRICHMENT_RECEIPT': '{}'},
                {'WORKER_ENRICHMENT_MAX_AGE_MINUTES': '1'}, {'WORKER_ENRICHMENT_SOURCE_COMMIT': 'b'*40})):
            ctx = self.new_run((f'member-{i}',))
            self.populated(f'member-{i}')
            self.finish(ctx)
            with patch.dict(os.environ, change), patch.object(en, 'apply_frozen') as apply:
                report = en.run_shadow_enrichment(self.db, ctx)
            apply.assert_not_called()
            self.assertEqual(report['status'], 'BLOCKED')
            self.assertEqual(self.read(ctx)[0]['run_status'], 'SUCCESS')
            self.assertIsNone(report['reference'])

    def test_partial_stale_attempt_recovery_and_count_mismatch(self):
        self.setup_pin()
        ctx = self.new_run(('pending',))
        self.finish(ctx, 'NO_PROGRESS')
        self.assertEqual(en.run_shadow_enrichment(self.db, ctx)['status'], 'BLOCKED')
        self.assertNotIn('enrichment', self.read(ctx)[0]['metrics'])
        ctx = self.new_run(('member',))
        self.populated('member')
        self.finish(ctx)
        self.assertEqual(en.run_shadow_enrichment(self.db, replace(ctx, attempt_id=uuid4()))['status'], 'BLOCKED')
        self.assertNotIn('enrichment', self.read(ctx)[0]['metrics'])
        self.db.execute(update(members).where(members.c.run_id == ctx.run_id).values(processing_status='PENDING'))
        self.db.commit()
        self.assertEqual(en.run_shadow_enrichment(self.db, ctx)['status'], 'BLOCKED')
        self.assertEqual(self.read(ctx)[0]['run_status'], 'SUCCESS')
        recovery = self.new_run(('recovered',))
        self.populated('recovered')
        pt.recover_stopped_run(self.db, recovery.run_id, recovery.attempt_id, stopped_owner_confirmed=True)
        row, _ = self.read(recovery)
        new = replace(recovery, attempt_id=row['attempt_id'])
        self.assertEqual(en.run_shadow_enrichment(self.db, new)['status'], 'BLOCKED')
        self.assertNotIn('enrichment', self.read(recovery)[0]['metrics'])

    def test_optional_compute_failure_does_not_change_success(self):
        self.setup_pin()
        ctx = self.new_run(('member',))
        self.populated('member')
        self.finish(ctx)
        def fail(db, row):
            db.execute(text('SELECT * FROM phase4_missing_fixture_relation'))
        with patch.object(en, '_load_cohort', side_effect=fail):
            report = en.run_shadow_enrichment(self.db, ctx)
        row, _ = self.read(ctx)
        self.assertEqual(row['run_status'], 'SUCCESS')
        self.assertEqual(report['status'], 'BLOCKED')
        self.assertEqual(row['metrics']['enrichment'], report)
        self.assertNotIn('phase4_missing_fixture_relation', json.dumps(report))

    def test_final_recheck_rejects_changed_projected_frame_and_provenance(self):
        self.setup_pin()
        original_load = en._load_cohort
        for i, changed in enumerate(('price', 'provenance', 'skipped')):
            token = f'member-{i}'
            ctx = self.new_run((token,))
            self.populated(token)
            self.finish(ctx)
            def load(db, row, *, lock=False):
                data, skipped, provenance = original_load(db, row, lock=lock)
                if lock:
                    if changed == 'price':
                        data = data.assign(price=data.price + 1)
                    elif changed == 'provenance':
                        provenance = ()
                    else:
                        skipped = {token: {'status': 'SKIPPED'}}
                return data, skipped, provenance
            with patch.object(en, '_load_cohort', side_effect=load):
                report = en.run_shadow_enrichment(self.db, ctx)
            row, _ = self.read(ctx)
            self.assertEqual(row['run_status'], 'SUCCESS')
            self.assertEqual(report['reason_codes'], ['CANONICAL_COHORT_CHANGED'])
            self.assertIsNone(report['members'])
            self.assertEqual(row['metrics']['enrichment'], report)

    def test_oversized_cohort_is_not_sampled(self):
        self.setup_pin()
        ctx = self.new_run(('first', 'second'))
        for token in ('first', 'second'):
            self.populated(token)
        self.finish(ctx)
        with patch.object(en, 'MAX_MEMBERS', 1), patch.object(en, 'enrich_listings') as apply:
            report = en.run_shadow_enrichment(self.db, ctx)
        apply.assert_not_called()
        self.assertEqual(report['status'], 'BLOCKED')
        self.assertIsNone(report['members'])
        self.assertEqual(self.read(ctx)[0]['run_status'], 'SUCCESS')

    def test_actual_size_ceiling_with_oversized_membership(self):
        self.setup_pin()
        ctx = self.new_run(())
        self.finish(ctx)
        row, _ = self.read(ctx)
        count = en.MAX_MEMBERS + 1
        # Real membership rows, not a mock count. Canonical rows are
        # deliberately absent: the size gate must stop before any apply.
        stamp = row['started_at']
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        for start in range(0, count, 500):
            self.db.execute(insert(members), [dict(run_id=ctx.run_id, token=f'large-{j}',
                first_seen_at=stamp, processing_status='PROCESSED_OK')
                for j in range(start, min(start + 500, count))])
        self.db.execute(update(runs).where(runs.c.run_id == ctx.run_id).values(
            metrics=dict(row['metrics'], inserted_tokens=count)))
        self.db.commit()
        # Even a corrupted expected count cannot hide the oversized membership.
        with self.assertRaises(en.EnrichmentUnavailable):
            en._load_cohort(self.db, dict(row, metrics=dict(row['metrics'], inserted_tokens=0)))
        self.db.rollback()
        with patch.object(en, 'enrich_listings') as apply:
            report = en.run_shadow_enrichment(self.db, ctx)
        apply.assert_not_called()
        self.assertEqual(report['status'], 'BLOCKED')
        self.assertIsNone(report['members'])
        self.assertEqual(self.read(ctx)[0]['metrics']['enrichment'], report)

    def test_commit_ambiguity_is_not_replayed(self):
        self.setup_pin()
        ctx = self.new_run(('member',))
        self.populated('member')
        self.finish(ctx)
        commit = self.db.commit
        def ack_lost():
            commit()
            raise OSError('synthetic ACK loss')
        with patch.object(self.db, 'commit', side_effect=ack_lost):
            report = en.run_shadow_enrichment(self.db, ctx)
        self.assertEqual(report['reason_codes'], ['ENRICHMENT_COMMIT_UNCONFIRMED'])
        row, _ = self.read(ctx)
        self.assertEqual(row['metrics']['enrichment']['status'], 'COMPLETE')
        self.assertEqual(en.run_shadow_enrichment(self.db, ctx)['status'], 'BLOCKED')
        self.assertEqual(self.read(ctx)[0]['metrics']['enrichment'], row['metrics']['enrichment'])


class SQLiteEnrichmentTests(EnrichmentDBCases, unittest.TestCase):
    def setUp(self):
        base.SQLiteProcessingTests.setUp(self)


@unittest.skipUnless(db_cases.PG_OPT_IN, 'PostgreSQL not explicitly requested (--postgres)')
class PostgreSQLEnrichmentTests(EnrichmentDBCases, unittest.TestCase):
    def setUp(self):
        base.PostgreSQLProcessingTests.setUp(self)

    def test_postgres_concurrent_canonical_changes_before_recheck(self):
        self.setup_pin()
        original_apply = en.enrich_listings
        for i, kind in enumerate(('status', 'price')):
            token = f'changed-{i}'
            ctx = self.new_run((token,))
            self.populated(token)
            self.finish(ctx)
            def mutate(frame, bundle):
                value = original_apply(frame, bundle)
                with Session(self.engine) as writer:
                    writer.execute(text("SET LOCAL lock_timeout = '1s'"))
                    if kind == 'status':
                        writer.execute(update(RawListing).where(RawListing.token == token).values(is_processed=0))
                        writer.execute(update(ProcessedListing).where(ProcessedListing.token == token).values(
                            status='INVALID_AD', is_valid_ad=0))
                    else:
                        writer.execute(update(ProcessedListing).where(ProcessedListing.token == token).values(price=201_000_000))
                    writer.commit()
                return value
            with patch.object(en, 'enrich_listings', side_effect=mutate):
                report = en.run_shadow_enrichment(self.db, ctx)
            row, _ = self.read(ctx)
            self.assertEqual(row['run_status'], 'SUCCESS')
            self.assertEqual(report['reason_codes'], ['CANONICAL_COHORT_CHANGED'])
            self.assertIsNone(report['members'])
            self.assertEqual(row['metrics']['enrichment'], report)

    def test_postgres_row_locks_survive_savepoint_release_until_commit(self):
        self.setup_pin()
        ctx = self.new_run(('member',))
        self.populated('member')
        self.finish(ctx)
        execute = self.db.execute
        checked = []
        def intercept(stmt, *args, **kwargs):
            if isinstance(stmt, Update) and stmt.table.name == runs.name:
                # This is the outer evidence UPDATE, after RELEASE SAVEPOINT.
                for change in (update(RawListing).where(RawListing.token == 'member').values(is_processed=0),
                        update(ProcessedListing).where(ProcessedListing.token == 'member').values(price=201_000_000),
                        update(members).where(members.c.run_id == ctx.run_id).values(processing_status='PENDING')):
                    with Session(self.engine) as writer:
                        writer.execute(text("SET LOCAL lock_timeout = '100ms'"))
                        with self.assertRaises(DBAPIError) as error:
                            writer.execute(change)
                        self.assertEqual(error.exception.orig.pgcode, '55P03')
                        writer.rollback()
                        checked.append(True)
            return execute(stmt, *args, **kwargs)
        with patch.object(self.db, 'execute', side_effect=intercept):
            report = en.run_shadow_enrichment(self.db, ctx)
        self.assertEqual(checked, [True, True, True])
        self.assertEqual(report['status'], 'COMPLETE')
        self.assertEqual(report['canonical_recheck_policy'], 'ROW_SHARE_LOCKS')
        with Session(self.engine) as writer:
            writer.execute(update(ProcessedListing).where(ProcessedListing.token == 'member').values(price=201_000_000))
            writer.commit()
        # Report is historical; a future consumer must revalidate after commit.
        self.assertEqual(self.read(ctx)[0]['metrics']['enrichment'], report)

    def test_postgres_real_update_main_projection_with_optional_columns(self):
        ctx = self.new_run(('first', 'second'))
        self.populated('first')
        self.populated('second', mileage=None, technical_score=None, publish_date=None)
        self.finish(ctx)
        row, _ = self.read(ctx)
        class StopAfterTargetQuery(Exception):
            pass
        def actual_target():
            original_read = pd.read_sql
            seen = []
            def capture(sql, bind, *args, **kwargs):
                seen.append(original_read(sql, bind, *args, **kwargs))
                raise StopAfterTargetQuery()
            with patch.object(um, 'SessionLocal', return_value=Session(self.engine)), patch.object(
                    um, 'open_capture', return_value=None), patch.object(um.pd, 'read_sql', side_effect=capture), patch.object(
                    um, 'DjangoSession', side_effect=AssertionError('unexpected Django access')):
                with self.assertRaises(StopAfterTargetQuery):
                    um.update_main()
            self.assertEqual(len(seen), 1)
            return seen[0].sort_values('token').reset_index(drop=True)
        for ddl in (None, 'ALTER TABLE processed_listings ADD COLUMN IF NOT EXISTS label_weight DOUBLE PRECISION',
                    'ALTER TABLE processed_listings DROP COLUMN publish_date, DROP COLUMN flag_installment'):
            if ddl:
                self.db.execute(text(ddl))
                if 'ADD COLUMN' in ddl:
                    self.db.execute(text("UPDATE processed_listings SET label_weight = 1.5 WHERE token = 'first'"))
                self.db.commit()
            expected = actual_target()
            projected, skipped, _ = en._load_cohort(self.db, row)
            self.assertEqual(skipped, {})
            pd.testing.assert_frame_equal(projected, expected, check_exact=True)
            self.db.rollback()
