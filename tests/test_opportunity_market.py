"""Synthetic market schema and read-only bounded query tests."""
from datetime import date, datetime, timedelta, timezone
import json
import tempfile
import unittest
from unittest.mock import patch
from sqlalchemy import Column, Table, MetaData, create_engine, insert, update, event
from sqlalchemy.orm import Session
from sqlalchemy.dialects import postgresql
from opportunities import detector as d, market as m
from test_opportunity_detector import KEY

DAY = date(2026, 12, 13)
NOW = datetime(2026, 12, 13, 9, tzinfo=timezone.utc)


def create_market_tables(engine):
    metadata = MetaData()
    for source in (m.H, m.S):
        Table(source.name, metadata, *(Column(c.name, c.type, primary_key=c.name == 'id') for c in source.c))
    metadata.create_all(engine)


def fixture(key=KEY, day=DAY, published=NOW-timedelta(hours=2), expires=NOW+timedelta(hours=1)):
    group = dict(zip(d.GROUP, key[:len(d.GROUP)]))
    history = dict(group, id=1, sample_count=100, total_surface_cells=1, publishable_cells=1,
                   algorithm='fixture-v1', identity_key='fixture', is_reliable=True, date=day,
                   market_payload={'statistics': {'tested_samples': 0, 'total_samples': 100, 'price_p50': 200_000_000}, 'tier_counts': {'A': 1}},
                   mape=0., coverage_percent=0., price_low=190_000_000, price_mid=200_000_000, price_high=210_000_000)
    surface = dict(zip(d.KEY, key), id=2, snapshot_id=1, reliability_tier='A', publish_state='APPROVED',
                   is_reliable=True, is_factory=False, estimated_mape_pct=None,
                   estimated_interval_coverage_pct=None, isotonic_change_pct=None,
                   price_low=190_000_000, price_mid=200_000_000, price_high=210_000_000)
    # Synthetic expected inventory is constructed independently of the SQL read.
    cell = dict(m.json_row(surface), snapshot_date=day.isoformat(), snapshot_algorithm=history['algorithm'])
    pin = dict(release_id='fixture-release', audit_run_id='audit-1', writer_run_id='writer-2', audit_sha256='a'*64,
               audit_status='published', quality_approved=True, publication_attempted=True, publication_success=True,
               date=day.isoformat(), algorithm='fixture-v1', price_unit='TOMAN', published_at=published.isoformat(),
               expires_at=expires.isoformat(), key_fingerprints={m.key_id(key): m.fingerprint([cell], [m.json_row(history)])})
    return history, surface, pin


def seed(db, history, surface):
    db.execute(insert(m.H), history)
    db.execute(insert(m.S), surface)
    db.commit()


class MarketTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.engine = create_engine('sqlite:///'+temp.name+'/market.sqlite')
        self.addCleanup(self.engine.dispose)
        create_market_tables(self.engine)
        self.db = Session(self.engine)
        self.addCleanup(self.db.close)
        self.history, self.surface, self.pin = fixture()
        seed(self.db, self.history, self.surface)

    def test_manual_pin_validation_and_units(self):
        self.assertEqual(m.parse_release_pin(json.dumps(self.pin), DAY, NOW, NOW), self.pin)
        for change in ({'price_unit': 'IRR'}, {'publication_success': False}, {'quality_approved': 1},
                       {'audit_status': 'publication_pending'}, {'expires_at': NOW.isoformat()},
                       {'published_at': (NOW+timedelta(seconds=1)).isoformat()}, {'date': '2026-12-12'}):
            with self.subTest(change=change), self.assertRaises(d.OpportunityUnavailable):
                m.parse_release_pin(json.dumps(dict(self.pin, **change)), DAY, NOW, NOW)
        self.assertEqual(d.price_decision(180_000_000, [self.surface])[0]['gmid'], 20_000_000)

    def test_exact_cells_context_and_bounded_sql(self):
        trace = []
        event.listen(self.engine, 'before_cursor_execute', lambda conn, cursor, stmt, *a: trace.append(stmt))
        m.begin_read(self.db)
        cells, histories, pinned = m.read_prices(self.db, [KEY, KEY], self.pin)
        self.db.rollback()
        self.assertEqual(pinned, {KEY})
        self.assertEqual(cells[KEY][0]['price_mid'], 200_000_000)
        context = m.group_context(histories[KEY[:len(d.GROUP)]], DAY.isoformat())
        self.assertIsNone(context['mape'])
        self.assertEqual(context['tested_samples'], 0)
        self.assertEqual(sum(stmt.lstrip().upper().startswith('SELECT') for stmt in trace), 3)
        self.assertFalse(any(stmt.lstrip().upper().startswith(('INSERT', 'UPDATE', 'DELETE')) for stmt in trace))
        wrong = KEY[:5]+(1403,)+KEY[6:]
        with self.assertRaisesRegex(d.OpportunityUnavailable, 'SCOPE_EMPTY'):
            m.read_prices(self.db, [wrong], self.pin)

    def test_same_day_changed_prices_are_not_a_release_match(self):
        self.db.execute(update(m.S).where(m.S.c.id == 2).values(price_mid=201_000_000))
        self.db.commit()
        with self.assertRaisesRegex(d.OpportunityUnavailable, 'FINGERPRINT_MISMATCH'):
            m.read_prices(self.db, [KEY], self.pin)
        self.db.rollback()
        self.db.execute(update(m.S).where(m.S.c.id == 2).values(price_mid=200_000_000))
        self.db.execute(insert(m.H), dict(self.history, id=3, date=DAY+timedelta(days=1)))
        self.db.commit()
        with self.assertRaisesRegex(d.OpportunityUnavailable, 'GLOBAL_RELEASE_DATE_MISMATCH'):
            m.read_prices(self.db, [KEY], self.pin)

    def test_duplicates_absent_and_row_cap(self):
        duplicate = dict(self.surface, id=3, is_reliable=False)
        self.db.execute(insert(m.S), duplicate)
        self.db.commit()
        def observed(s):
            return dict(m.json_row(s), snapshot_date=DAY.isoformat(), snapshot_algorithm='fixture-v1')
        pin = dict(self.pin, key_fingerprints={m.key_id(KEY): m.fingerprint([observed(self.surface), observed(duplicate)], [m.json_row(self.history)])})
        rows, _, _ = m.read_prices(self.db, [KEY], pin)
        self.assertEqual(d.price_decision(180_000_000, rows[KEY])[1], 'AMBIGUOUS_SURFACE')
        with patch.object(m, 'MAX_PRICE_ROWS', 1), self.assertRaisesRegex(d.OpportunityUnavailable, 'ROW_BUDGET'):
            m.read_prices(self.db, [KEY], pin)
        self.db.rollback()
        wrong = KEY[:5]+(1403,)+KEY[6:]
        pin = dict(self.pin, key_fingerprints={m.key_id(wrong): m.fingerprint([], [m.json_row(self.history)])})
        cells, _, _ = m.read_prices(self.db, [wrong], pin)
        self.assertEqual(d.price_decision(180_000_000, cells[wrong])[1], 'NO_SURFACE')

    def test_local_summary_small_ties_and_no_confirmation(self):
        candidate = dict(token='new', key=KEY, city='تهران', price=180_000_000,
                         economics={'cell': self.surface})
        row = dict(token='old', real_brand='Honda', real_model='Click 150', city='تهران', is_copy=0,
                   model_variant='DEFAULT', production_year=1402, mileage_bucket=2, condition_tier=1,
                   price=180_000_000, status='PROCESSED_OK', is_valid_ad=1, is_real_price=1, flag_installment=0,
                   is_processed=1, engine_condition='سالم', document_status='کامل', flag_engine_issue=0,
                   flag_accident=0, flag_incomplete_docs=0, flag_swap=0, availability_known=False,
                   crawled_at=(NOW-timedelta(days=1)).isoformat())
        rows = [dict(row, token=str(i)) for i in range(12)] + [dict(row, token='new'), dict(row, token='missing', model_variant=None), dict(row, token='wrong-city', city='کرج')]
        result = m.local_summary(candidate, rows, 7, NOW, NOW-timedelta(hours=2))
        self.assertEqual(result['sample_size_after_filters'], 12)
        self.assertEqual(result['missing_label_count'], 1)
        self.assertEqual(result['mad_toman'], 0)
        self.assertEqual(result['empirical_percentile'], .5)
        self.assertEqual(result['availability_unknown_n'], 12)
        self.assertFalse(result['strict_confirmation_authorized'])
        self.assertEqual(result['observational_assessment'], 'INSUFFICIENT_DATA')
        self.assertEqual(len(result['sample_evidence']), 12)
        self.assertEqual(m.local_summary(candidate, [], 7, NOW, NOW)['sample_size_after_filters'], 0)

    def test_postgres_exact_query_compiles(self):
        from sqlalchemy import select, tuple_
        stmt = select(m.S).where(tuple_(*(m.S.c[k] for k in d.KEY)).in_([KEY]))
        self.assertIn('IN', str(stmt.compile(dialect=postgresql.dialect())))
