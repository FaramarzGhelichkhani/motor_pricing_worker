"""Phase 1A tests. Synthetic HTTP only; SQLite by default, optional isolated PG.

Set PHASE1A_TEST_DATABASE_URL to an existing disposable PostgreSQL database
on loopback with a name ending in _test. No Docker required. Never use production.
"""
import os
import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch
from uuid import uuid4
from tempfile import TemporaryDirectory
from pathlib import Path
from zoneinfo import ZoneInfo

# The dedicated runner isolates imports and blocks Python network access.
if os.getenv("PHASE1A_ISOLATED_TEST") != "1":
    raise unittest.SkipTest("Use python tests/run_phase1a_tests.py")

from sqlalchemy import create_engine, select, inspect, text, insert
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from core.database import Base
from core.models import RawListing, CrawlerState
from core.operational_models import operational_metadata, cycle_runs as runs, cycle_members as members
from tasks import cycle_tracking as tracking
from pipeline._00_crawler import DivarEnterpriseCrawler
import main

TEHRAN = ZoneInfo("Asia/Tehran")


class TrackingCases:
    def test_metadata_separate(self):
        self.assertNotIn(runs.name, Base.metadata.tables)
        self.assertNotIn(members.name, Base.metadata.tables)

    def test_operational_day_and_duplicate_slot(self):
        slot = datetime(2026, 12, 13, tzinfo=TEHRAN)
        context = tracking.create_run(self.db, slot)
        row = self.db.execute(select(runs).where(runs.c.run_id == context.run_id)).mappings().one()
        self.assertEqual(row["operational_day"].isoformat(), "2026-12-12")
        self.db.rollback()
        with self.assertRaises(tracking.DuplicateSlot):
            tracking.create_run(self.db, slot.astimezone(timezone.utc))
        tracking.create_run(self.db)
        tracking.create_run(self.db)

    def context(self):
        context = tracking.create_run(self.db)
        return tracking.start_crawl(self.db, context.run_id, context.attempt_id)

    def crawler(self, context=None, http=None):
        with patch("pipeline._00_crawler.get_crawler_session", return_value=http or Mock()):
            return DivarEnterpriseCrawler(self.db, target_pages=1, run_context=context)

    def test_insert_conflict_and_atomic_membership(self):
        crawler = self.crawler()
        crawler.save_raw_batch([("old", {"keep": True})])
        context = self.context()
        tracked = self.crawler(context)
        self.assertEqual(tracked.save_raw_batch([("old", {}), ("a", {"x": 1}), ("b", {"x": 2})]), 2)
        self.assertEqual(tracked.save_raw_batch([("a", {})]), 0)
        rows = self.db.execute(select(members.c.token, members.c.first_seen_at)).all()
        self.assertEqual({r.token for r in rows}, {"a", "b"})
        for token, stamp in rows:
            self.assertEqual(stamp, self.db.get(RawListing, token).crawled_at)
        self.assertIn("keep", self.db.get(RawListing, "old").raw_json)

    def test_commit_and_reopen(self):
        context = self.context()
        self.crawler(context).save_raw_batch([("a", {"x": 1})])
        self.db.close()
        with Session(self.engine) as other:
            self.assertIsNotNone(other.get(RawListing, "a"))
            self.assertEqual(other.execute(select(members.c.token)).scalar_one(), "a")

    def test_stale_owner_cannot_insert_or_complete(self):
        context = self.context()
        with self.assertRaises(tracking.TrackingAbort):
            tracking.replace_stopped_attempt(self.db, context)
        tracking.replace_stopped_attempt(self.db, context, stopped_owner_confirmed=True)
        with self.assertRaises(tracking.TrackingAbort):
            self.crawler(context).save_raw_batch([("a", {"x": 1})])
        self.assertIsNone(self.db.get(RawListing, "a"))
        self.db.rollback()
        with self.assertRaises(tracking.TrackingAbort):
            tracking.mark_crawl_complete(self.db, context, {"complete": True, "completion_reason": "PAGE_LIMIT"})

    def test_membership_failure_falls_back_only_after_invalidation(self):
        context = self.context()
        # Existing membership without Raw simulates a conflicting retained token.
        self.db.execute(insert(members).values(run_id=context.run_id, token="a",
                        first_seen_at=datetime.now(timezone.utc)))
        self.db.commit()
        self.assertEqual(self.crawler(context).save_raw_batch([("a", {"x": 1}), ("b", {"x": 2})]), 2)
        self.assertFalse(context.valid)
        self.assertIsNotNone(self.db.get(RawListing, "b"))
        self.assertEqual(self.db.execute(select(members.c.token)).scalars().all(), ["a"])
        self.assertEqual(self.db.execute(select(runs.c.tracking_integrity)).scalar_one(), "INVALID")
        self.db.rollback()

    def test_invalidation_failure_never_falls_back(self):
        context = self.context()
        self.db.execute(insert(members).values(run_id=context.run_id, token="a",
                        first_seen_at=datetime.now(timezone.utc)))
        self.db.commit()
        with patch.object(tracking, "_invalidate_run", side_effect=RuntimeError("test")):
            with self.assertRaises(tracking.TrackingAbort):
                self.crawler(context).save_raw_batch([("a", {"x": 1}), ("b", {"x": 2})])
        self.assertIsNone(self.db.get(RawListing, "a"))
        self.assertIsNone(self.db.get(RawListing, "b"))

    def test_commit_ack_lost_after_commit(self):
        context = self.context()
        commit = self.db.commit
        def ambiguous_commit():
            commit()
            raise OSError("simulated lost response")
        with patch.object(self.db, "commit", side_effect=ambiguous_commit):
            self.assertEqual(self.crawler(context).save_raw_batch([("a", {"x": 1})]), 1)
        self.assertTrue(context.valid)
        self.assertEqual(self.db.execute(select(members.c.token)).scalar_one(), "a")
        self.assertIsNotNone(self.db.get(RawListing, "a"))

    def test_commit_ack_lost_after_rollback(self):
        context = self.context()
        commit = self.db.commit
        calls = 0
        def ambiguous_commit():
            nonlocal calls
            calls += 1
            if calls == 1:
                self.db.rollback()
                raise OSError("simulated lost response")
            commit()
        with patch.object(self.db, "commit", side_effect=ambiguous_commit):
            self.assertEqual(self.crawler(context).save_raw_batch([("a", {"x": 1})]), 1)
        self.assertFalse(context.valid)
        self.assertEqual(self.db.execute(select(runs.c.tracking_integrity)).scalar_one(), "INVALID")
        self.assertEqual(self.db.execute(select(members.c.token)).all(), [])
        self.assertIsNotNone(self.db.get(RawListing, "a"))

    def test_http_trace_membership_failure_fallback(self):
        context = self.context()
        self.db.execute(insert(members).values(run_id=context.run_id, token="a",
                        first_seen_at=datetime.now(timezone.utc)))
        self.db.commit()
        http = Mock()
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": "a"}}],
            "pagination": {"data": {"page": 2}},
        }
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = {"seo": {"post_seo_schema": {"model": "fixture"}}}
        with patch("pipeline._00_crawler.time.sleep"):
            result = self.crawler(context, http).run(force_new_cycle=True)
        tracking.mark_crawl_complete(self.db, context, result)
        self.assertEqual((http.post.call_count, http.get.call_count), (1, 1))
        row = self.db.execute(select(runs)).mappings().one()
        self.assertEqual((row["tracking_integrity"], row["run_status"]), ("INVALID", "PARTIAL"))

    def test_http_trace_and_durable_end(self):
        context = self.context()
        http = Mock()
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": t}} for t in ("a", "b")],
            "pagination": {"data": {"page": 2}},
        }
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = {"seo": {"post_seo_schema": {"model": "fixture"}}}
        crawler = self.crawler(context, http)
        with patch("pipeline._00_crawler.time.sleep"):
            result = crawler.run(force_new_cycle=True)
        self.assertEqual((http.post.call_count, http.get.call_count), (1, 2))
        tracking.mark_crawl_complete(self.db, context, result)
        row = self.db.execute(select(runs)).mappings().one()
        self.assertEqual(row["crawl_status"], "COMPLETE")
        self.assertEqual(row["run_status"], "RUNNING")
        self.assertEqual(row["evaluation_status"], "BLOCKED")
        self.assertEqual(row["metrics"]["inserted_tokens"], 2)

    def test_ambiguous_empty_list_not_complete(self):
        context = self.context()
        http = Mock()
        http.post.return_value.json.return_value = {"list_widgets": [], "pagination": {}}
        with patch("pipeline._00_crawler.time.sleep"):
            result = self.crawler(context, http).run(force_new_cycle=True)
        self.assertFalse(result["complete"])
        tracking.mark_crawl_complete(self.db, context, result)
        self.assertEqual(self.db.execute(select(runs.c.run_status)).scalar_one(), "PARTIAL")

    def test_unrecognized_detail_schema_is_partial(self):
        context = self.context()
        http = Mock()
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": "a"}}],
            "pagination": {"data": {"page": 2}},
        }
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = {"unexpected": True}
        with patch("pipeline._00_crawler.time.sleep"):
            result = self.crawler(context, http).run(force_new_cycle=True)
        self.assertFalse(result["complete"])
        self.assertEqual(result["schema_failures"], 1)
        # Tracking does not change the legacy raw payload or storage decision.
        self.assertIsNotNone(self.db.get(RawListing, "a"))

    def test_unresolved_detail_not_complete(self):
        context = self.context()
        http = Mock()
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": "a"}}],
            "pagination": {"data": {"page": 2}},
        }
        http.get.return_value.status_code = 404
        with patch("pipeline._00_crawler.time.sleep"):
            result = self.crawler(context, http).run(force_new_cycle=True)
        self.assertFalse(result["complete"])
        self.assertEqual(result["detail_transient_unresolved"], 1)
        self.assertEqual(http.get.call_count, 1)

    def test_tracking_failure_does_not_retry_page(self):
        context = self.context()
        http = Mock()
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": "a"}}],
            "pagination": {"data": {"page": 2}},
        }
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = {"seo": {"post_seo_schema": {"model": "fixture"}}}
        with patch("pipeline._00_crawler.time.sleep"), patch(
                "pipeline._00_crawler.save_tracked_batch", side_effect=tracking.TrackingAbort("test")):
            with self.assertRaises(tracking.TrackingAbort):
                self.crawler(context, http).run(force_new_cycle=True)
        self.assertEqual((http.post.call_count, http.get.call_count), (1, 1))


class SQLiteTrackingTests(TrackingCases, unittest.TestCase):
    def setUp(self):
        # File-backed temporary SQLite survives connection invalidation.
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine = create_engine("sqlite:///" + str(Path(directory.name) / "tracking.sqlite3"))
        RawListing.__table__.create(self.engine)
        CrawlerState.__table__.create(self.engine)
        operational_metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.db.close)


@unittest.skipUnless(os.getenv("PHASE1A_TEST_DATABASE_URL"), "isolated PostgreSQL URL not supplied")
class PostgreSQLTrackingTests(TrackingCases, unittest.TestCase):
    def setUp(self):
        url = make_url(os.environ["PHASE1A_TEST_DATABASE_URL"])
        if (url.get_backend_name() != "postgresql" or url.host not in ("127.0.0.1", "localhost", "::1")
                or not (url.database or "").endswith("_test") or url.query):
            self.fail("Use a disposable loopback PostgreSQL database ending in _test, without URL options")
        admin = create_engine(url)
        schema = "phase1a_" + uuid4().hex
        with admin.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA "{schema}"'))
        self.addCleanup(admin.dispose)
        def drop_schema():
            with admin.begin() as conn:
                conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        self.addCleanup(drop_schema)
        self.engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
        self.addCleanup(self.engine.dispose)
        RawListing.__table__.create(self.engine)
        CrawlerState.__table__.create(self.engine)
        operational_metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.addCleanup(self.db.close)


class SchedulerTests(unittest.TestCase):
    def test_legacy_without_operational_tables(self):
        engine = create_engine("sqlite:///:memory:")
        self.addCleanup(engine.dispose)
        RawListing.__table__.create(engine)
        CrawlerState.__table__.create(engine)
        with Session(engine) as db, patch("pipeline._00_crawler.get_crawler_session", return_value=Mock()):
            self.assertEqual(DivarEnterpriseCrawler(db).save_raw_batch([("a", {"x": 1})]), 1)
        self.assertNotIn(runs.name, inspect(engine).get_table_names())

    def test_legacy_create_all_excludes_operational_metadata(self):
        # Only the legacy Raw/Crawler subset is created in this test DB.
        engine = create_engine("sqlite:///:memory:")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine, tables=[RawListing.__table__, CrawlerState.__table__])
        self.assertNotIn(runs.name, inspect(engine).get_table_names())
        self.assertNotIn(members.name, inspect(engine).get_table_names())

    def test_flag_default_off(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(main.run_tracking_enabled())

    def test_spawn_failure(self):
        context = Mock()
        with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_SCHEDULER_ENABLED": "true"}), \
             patch.object(tracking, "prepare_run", return_value=context), \
             patch.object(tracking, "mark_spawn_failed") as failure, \
             patch("main.subprocess.run", side_effect=OSError("test")):
            main.run_scheduled_job("crawl_and_process", datetime(2026, 12, 13, 9, tzinfo=TEHRAN))
        failure.assert_called_once_with(context, "SPAWN_FAILED")

    def test_due_slot_is_not_actual_start(self):
        due = datetime(2026, 12, 13, tzinfo=TEHRAN)
        with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true"}), \
             patch("main.run_scheduled_job") as spawn:
            job = main.register_crawl_job("00:00")
            self.addCleanup(main.schedule.cancel_job, job)
            job.next_run = due.astimezone().replace(tzinfo=None)
            job.job_func()
        spawn.assert_called_once_with("crawl_and_process", scheduled_slot=due)

    def test_duplicate_slot_does_not_spawn(self):
        with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_SCHEDULER_ENABLED": "true"}), \
             patch.object(tracking, "prepare_run", side_effect=tracking.DuplicateSlot("test")), \
             patch("main.subprocess.run") as spawn:
            main.run_scheduled_job("crawl_and_process", datetime(2026, 12, 13, 9, tzinfo=TEHRAN))
        spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
