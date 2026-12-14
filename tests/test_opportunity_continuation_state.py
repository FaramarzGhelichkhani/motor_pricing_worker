"""Pure and disposable SQLite tests; no project DB, credentials or network."""
from datetime import datetime, timedelta, timezone
import unittest
from uuid import uuid4
from sqlalchemy import create_engine, insert, select, text
from sqlalchemy.orm import Session
from opportunities.continuation_state import (ContinuationUnavailable as Error,
    MemberState, eligible_for_review, new_member, review_ttl_minutes, transition)
from opportunities.continuation_members import M, advance, eligible_members, read_state, values

NOW = datetime(2026, 12, 14, 8, tzinfo=timezone.utc)


def fresh():
    return new_member(NOW, NOW, ttl_minutes=1440)


def detector():
    return transition(transition(fresh(), 'PROCESSING_OK', NOW), 'ENRICHMENT_OK', NOW)


def ranked_pending():
    return transition(detector(), 'DETECTOR_RESULT', NOW, reason='SHORTLISTED')


class StateTests(unittest.TestCase):
    def test_ttl_default_explicit_and_invalid(self):
        self.assertEqual(review_ttl_minutes({}), 1440)
        self.assertEqual(review_ttl_minutes({'OPPORTUNITY_REVIEW_TTL_MINUTES': '2880'}), 2880)
        for value in ('0', '-1', '10081', '', '1.5', ' 1440', 'true'):
            with self.subTest(value=value), self.assertRaises(Error):
                review_ttl_minutes({'OPPORTUNITY_REVIEW_TTL_MINUTES': value})

    def test_fixed_expiry_boundary_and_no_reset(self):
        original = fresh()
        delayed = transition(original, 'RETRY_WAIT', NOW+timedelta(hours=3), reason='PROCESSOR_UNAVAILABLE')
        self.assertEqual(delayed.first_seen_at, original.first_seen_at)
        self.assertEqual(delayed.expires_at, NOW+timedelta(days=1))
        self.assertTrue(eligible_for_review(delayed, delayed.expires_at))
        self.assertFalse(eligible_for_review(delayed, delayed.expires_at+timedelta(microseconds=1)))
        with self.assertRaises(Error):
            transition(delayed, 'EXPIRE', delayed.expires_at)
        expired = transition(delayed, 'PROCESSING_OK', delayed.expires_at+timedelta(seconds=1))
        self.assertEqual(expired.status, 'EXPIRED')
        with self.assertRaises(Error):
            transition(expired, 'PROCESSING_OK', expired.updated_at)

    def test_canonical_rejection_not_a_temporary_failure(self):
        blocked = transition(fresh(), 'PROCESSING_REJECTED', NOW, reason='INVALID_AD')
        self.assertEqual(blocked.status, 'INELIGIBLE')
        with self.assertRaises(Error):
            transition(fresh(), 'PROCESSING_REJECTED', NOW, reason='TIMEOUT')

    def test_detector_decisions_distinct(self):
        for reason, status in (('WATCHLIST_NO_MATCH','INELIGIBLE'),
                               ('ECONOMIC_FILTER_NOT_MET','INELIGIBLE'),
                               ('SHORTLIST_LIMIT','NOT_SHORTLISTED'),
                               ('NO_SURFACE','RETRY_WAIT'), ('PIN_SCOPE_MISSING','RETRY_WAIT'),
                               ('AMBIGUOUS_SURFACE','BLOCKED'), ('MEMBER_HEALTH_UNVERIFIED','BLOCKED'),
                               ('SCIENTIFIC_CONFLICT_OR_INVALID_INPUT','BLOCKED')):
            with self.subTest(reason=reason):
                result = transition(detector(), 'DETECTOR_RESULT', NOW, reason=reason)
                self.assertEqual(result.status, status)
                self.assertEqual(result.reason, reason)
                if status != 'RETRY_WAIT':
                    with self.assertRaises(Error):
                        transition(result, 'DETECTOR_RESULT', NOW, reason='SHORTLISTED')

    def test_known_failure_successor_and_no_unknown_replay(self):
        first, second = uuid4(), uuid4()
        state = transition(ranked_pending(), 'RESERVE', NOW, evaluation_id=first)
        with self.assertRaises(Error):
            transition(state, 'RANKING_FAILED', NOW, reason='TIMEOUT', evaluation_id=second)
        failed = transition(state, 'RANKING_FAILED', NOW, reason='UNAVAILABLE', evaluation_id=first)
        with self.assertRaises(Error):
            transition(failed, 'RESERVE', NOW, evaluation_id=second)
        retry = transition(failed, 'RESERVE', NOW, evaluation_id=second, predecessor_id=first)
        self.assertEqual(retry.evaluation_id, second)
        self.assertEqual(retry.expires_at, state.expires_at)
        unknown = transition(retry, 'OUTCOME_UNKNOWN', NOW, evaluation_id=second)
        with self.assertRaises(Error):
            transition(unknown, 'RESERVE', NOW, evaluation_id=uuid4(), predecessor_id=second)

    def test_invalid_or_unknown_provider_output_cannot_open_successor(self):
        eid = uuid4()
        for reason, expected in (('TRUNCATED','BLOCKED'), ('REFUSED','BLOCKED'),
                                 ('RESPONSE_SCHEMA_INVALID','BLOCKED'),
                                 ('TRANSPORT_UNKNOWN','OUTCOME_UNKNOWN')):
            with self.subTest(reason=reason):
                reserved = transition(ranked_pending(), 'RESERVE', NOW, evaluation_id=eid)
                failed = transition(reserved, 'RANKING_FAILED', NOW, reason=reason, evaluation_id=eid)
                self.assertEqual(failed.status, expected)
                with self.assertRaises(Error):
                    transition(failed, 'RESERVE', NOW, evaluation_id=uuid4(), predecessor_id=eid)

    def test_valid_decision_final_even_after_expiry(self):
        eid = uuid4()
        state = transition(ranked_pending(), 'RESERVE', NOW, evaluation_id=eid)
        decision = transition(state, 'DECIDED', NOW+timedelta(days=1, seconds=1), evaluation_id=eid)
        self.assertEqual(decision.status, 'DECIDED')
        self.assertFalse(eligible_for_review(decision, decision.updated_at))
        with self.assertRaises(Error):
            transition(decision, 'RESERVE', decision.updated_at, evaluation_id=uuid4())

    def test_expiry_does_not_discard_unknown_reservation(self):
        eid = uuid4()
        state = transition(ranked_pending(), 'RESERVE', NOW, evaluation_id=eid)
        with self.assertRaises(Error):
            transition(state, 'EXPIRE', NOW+timedelta(days=2))
        unknown = transition(state, 'OUTCOME_UNKNOWN', NOW+timedelta(days=2), evaluation_id=eid)
        self.assertEqual(unknown.status, 'OUTCOME_UNKNOWN')

    def test_naive_and_bad_chronology_rejected(self):
        with self.assertRaises(Error):
            new_member(NOW.replace(tzinfo=None), NOW, ttl_minutes=1440)
        with self.assertRaises(Error):
            new_member(NOW, NOW-timedelta(seconds=1), ttl_minutes=1440)
        with self.assertRaises(Error):
            transition(fresh(), 'PROCESSING_OK', NOW-timedelta(seconds=1))


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        with self.engine.begin() as conn:
            conn.execute(text("ATTACH DATABASE ':memory:' AS public"))
            conn.execute(text('''CREATE TABLE public.worker_cycle_members (
                run_id CHAR(32) NOT NULL, token TEXT NOT NULL UNIQUE,
                first_seen_at DATETIME NOT NULL, processing_status TEXT NOT NULL,
                opportunity_expires_at DATETIME, opportunity_updated_at DATETIME,
                opportunity_stage TEXT, opportunity_status TEXT, opportunity_reason TEXT,
                opportunity_revision INTEGER, opportunity_evaluation_id CHAR(32),
                PRIMARY KEY (run_id, token))'''))
        self.db = Session(self.engine)
        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.db.close)

    def add(self, token, state=None):
        run = uuid4()
        self.db.execute(insert(M).values(run_id=run, token=token,
                         first_seen_at=state.first_seen_at if state else NOW,
                         processing_status='PROCESSED_OK', **(values(state) if state else {})))
        self.db.commit()
        return run

    def test_bounded_order_excludes_legacy_terminal_expired_and_reserved(self):
        self.add('legacy')
        self.add('terminal', transition(detector(), 'DETECTOR_RESULT', NOW, reason='WATCHLIST_NO_MATCH'))
        self.add('expired', new_member(NOW-timedelta(days=2), NOW, ttl_minutes=1440))
        self.add('reserved', transition(ranked_pending(), 'RESERVE', NOW, evaluation_id=uuid4()))
        early = self.add('early', new_member(NOW-timedelta(hours=1), NOW, ttl_minutes=1440))
        self.add('late', fresh())
        self.assertEqual([(r,t) for r,t,_ in eligible_members(self.db, NOW, limit=1)], [(early,'early')])
        self.assertEqual([t for _,t,_ in eligible_members(self.db, NOW, limit=10)], ['early','late'])
        legacy = self.db.execute(select(M).where(M.c.token=='legacy')).mappings().one()
        self.assertIsNone(read_state(self.db, legacy))

    def test_compare_and_set_does_not_commit_or_change_canonical_state(self):
        state = fresh()
        run = self.add('a', state)
        next_state = advance(self.db, run, 'a', state, 'PROCESSING_OK', NOW)
        self.assertEqual(next_state.revision, 1)
        self.db.rollback()
        row = self.db.execute(select(M).where(M.c.token=='a')).mappings().one()
        self.assertEqual(read_state(self.db, row), state)
        advance(self.db, run, 'a', state, 'PROCESSING_OK', NOW)
        self.db.commit()
        with self.assertRaisesRegex(Error, 'MEMBER_STATE_CHANGED'):
            advance(self.db, run, 'a', state, 'PROCESSING_OK', NOW)
        self.db.rollback()
        row = self.db.execute(select(M).where(M.c.token=='a')).mappings().one()
        self.assertEqual(read_state(self.db, row), next_state)
        self.assertEqual(row['processing_status'], 'PROCESSED_OK')
        self.assertEqual(row['run_id'], run)

    def test_wrong_origin_and_uninitialized_rejected(self):
        self.add('a', fresh())
        with self.assertRaisesRegex(Error, 'MEMBER_STATE_CHANGED'):
            advance(self.db, uuid4(), 'a', fresh(), 'PROCESSING_OK', NOW)
        with self.assertRaisesRegex(Error, 'MEMBER_STATE_UNINITIALIZED'):
            advance(self.db, uuid4(), 'a', None, 'PROCESSING_OK', NOW)


if __name__ == '__main__':
    unittest.main()
