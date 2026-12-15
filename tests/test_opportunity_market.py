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


def fixture(key=KEY, day=DAY):
    group = dict(zip(d.GROUP, key[:len(d.GROUP)]))
    history = dict(group, id=1, sample_count=100, total_surface_cells=1, publishable_cells=1,
                   algorithm='fixture-v1', identity_key='fixture', is_reliable=True, date=day,
                   market_payload={'statistics': {'tested_samples': 0, 'total_samples': 100, 'price_p50': 200_000_000}, 'tier_counts': {'A': 1}},
                   mape=0., coverage_percent=0., price_low=190_000_000, price_mid=200_000_000, price_high=210_000_000)
    surface = dict(zip(d.KEY, key), id=2, snapshot_id=1, reliability_tier='A', publish_state='APPROVED',
                   is_reliable=True, is_factory=False, estimated_mape_pct=None,
                   estimated_interval_coverage_pct=None, isotonic_change_pct=None,
                   price_low=190_000_000, price_mid=200_000_000, price_high=210_000_000)
    return history, surface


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
        self.history, self.surface = fixture()
        seed(self.db, self.history, self.surface)

    def test_toman_units(self):
        self.assertEqual(d.price_decision(180_000_000, [self.surface])[0]['gmid'], 20_000_000)

    def test_exact_cells_context_and_bounded_sql(self):
        trace = []
        event.listen(self.engine, 'before_cursor_execute', lambda conn, cursor, stmt, *a: trace.append(stmt))
        m.begin_read(self.db)
        cells = m.read_prices(self.db, [KEY, KEY])
        self.db.rollback()
        self.assertEqual(cells[KEY][0]['price_mid'], 200_000_000)
        self.assertEqual(sum(stmt.lstrip().upper().startswith('SELECT') for stmt in trace), 1)
        selected, _, _ = d.shortlist([dict(token='a', key=KEY, price=180_000_000, risk_codes=[], input_sha256='a'*64)], cells)
        context = m.read_shortlist_groups(self.db, selected)[m.shortlist_group_id(selected[0])]
        self.assertIsNone(context['mape'])
        self.assertEqual(context['tested_samples'], 0)
        self.assertEqual(sum(stmt.lstrip().upper().startswith('SELECT') for stmt in trace), 2)
        self.assertFalse(any(stmt.lstrip().upper().startswith(('INSERT', 'UPDATE', 'DELETE')) for stmt in trace))
        wrong = KEY[:5]+(1403,)+KEY[6:]
        cells = m.read_prices(self.db, [wrong])
        self.assertEqual(cells.get(wrong, []), [])
        self.db.rollback()

    def test_updated_price_and_older_surfaces_are_accepted(self):
        self.db.execute(update(m.S).where(m.S.c.id == 2).values(price_mid=201_000_000))
        self.db.commit()
        cells = m.read_prices(self.db, [KEY])
        self.assertEqual(cells[KEY][0]['price_mid'], 201_000_000)
        self.db.rollback()
        # A newer history for another model does not invalidate this published cell.
        self.db.execute(insert(m.H), dict(self.history, id=3, motorcycle_model_id=999,
                                         date=DAY+timedelta(days=7)))
        self.db.commit()
        cells = m.read_prices(self.db, [KEY])
        self.assertEqual(cells[KEY][0]['snapshot_date'], DAY.isoformat())
        self.assertEqual(cells[KEY][0]['price_mid'], 201_000_000)
        self.db.rollback()
        candidate = dict(key=KEY, economics={'cell': cells[KEY][0]})
        self.assertEqual(m.read_shortlist_groups(self.db, [candidate])[m.shortlist_group_id(candidate)]['status'],
                         'OBSERVATIONAL')
        self.db.rollback()

    def test_history_only_after_shortlist_and_failure_is_optional(self):
        # 388 groups x 31 history rows would exceed the original 12k cap.
        # The new query must not load history for the rejected groups at all.
        history, surfaces, candidates = [], [], []
        for i in range(1, 389):
            key = (1000+i,)+KEY[1:]
            h, s = fixture(key)
            s.update(id=1000+i, snapshot_id=10000+i*31)
            surfaces.append(s)
            for offset in range(31):
                history.append(dict(h, id=s['snapshot_id']+offset, date=DAY-timedelta(days=offset)))
            candidates.append(dict(token=str(i), key=key, price=180_000_000 if i == 1 else 200_000_000,
                                   risk_codes=[], input_sha256='a'*64))
        self.db.execute(insert(m.H), history)
        self.db.execute(insert(m.S), surfaces)
        self.db.commit()
        m.begin_read(self.db)
        cells = m.read_prices(self.db, [c['key'] for c in candidates])
        self.db.rollback()
        selected, _, _ = d.shortlist(candidates, cells)
        self.assertEqual([c['token'] for c in selected], ['1'])
        gid = m.shortlist_group_id(selected[0])
        with patch.object(m, 'MAX_HISTORY_ROWS', 31):
            self.assertEqual(m.read_shortlist_groups(self.db, selected)[gid]['status'], 'OBSERVATIONAL')
        with patch.object(m, 'MAX_HISTORY_ROWS', 30):
            self.assertEqual(m.read_shortlist_groups(self.db, selected), {gid: {'status': 'UNAVAILABLE'}})
        self.assertFalse(self.db.in_transaction())
        with patch.object(m, '_bounded_rows', side_effect=RuntimeError('synthetic history failure')):
            self.assertEqual(m.read_shortlist_groups(self.db, selected), {gid: {'status': 'UNAVAILABLE'}})
            self.assertEqual(m.read_shortlist_groups(self.db, []), {})
        self.assertFalse(self.db.in_transaction())
        self.assertEqual(selected[0]['economics']['cell']['price_mid'], 200_000_000)

    def test_group_context_distinguishes_snapshot_dates(self):
        older = DAY-timedelta(days=2)
        self.db.execute(insert(m.H), dict(self.history, id=3, date=older, price_mid=190_000_000))
        self.db.commit()
        a = dict(key=KEY, economics={'cell': {'snapshot_date': DAY.isoformat()}})
        b = dict(key=KEY, economics={'cell': {'snapshot_date': older.isoformat()}})
        groups = m.read_shortlist_groups(self.db, [a,b])
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[m.shortlist_group_id(a)]['date'], DAY.isoformat())
        self.assertEqual(groups[m.shortlist_group_id(b)]['date'], older.isoformat())

    def test_duplicates_absent_and_row_cap(self):
        duplicate = dict(self.surface, id=3, is_reliable=False)
        self.db.execute(insert(m.S), duplicate)
        self.db.commit()
        rows = m.read_prices(self.db, [KEY])
        self.assertEqual(d.price_decision(180_000_000, rows[KEY])[1], 'AMBIGUOUS_SURFACE')
        with patch.object(m, 'MAX_PRICE_ROWS', 1), self.assertRaisesRegex(d.OpportunityUnavailable, 'ROW_BUDGET'):
            m.read_prices(self.db, [KEY])
        self.db.rollback()
        wrong = KEY[:5]+(1403,)+KEY[6:]
        cells = m.read_prices(self.db, [wrong])
        self.assertEqual(d.price_decision(180_000_000, cells.get(wrong, []))[1], 'NO_SURFACE')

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
