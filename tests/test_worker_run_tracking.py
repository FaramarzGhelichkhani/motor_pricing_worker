"""Phase 1A tests. Synthetic HTTP only; SQLite by default, optional isolated PG.

SQLite uses disposable files by default. Optional PG requires the dedicated
runner --postgres flag, an approved phase1a_test endpoint and limited test role.
No Docker required. Never use production.
"""
import os
import json
import re
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from datetime import datetime, timezone
from unittest.mock import Mock, patch
from uuid import uuid4
from tempfile import TemporaryDirectory
from pathlib import Path
from zoneinfo import ZoneInfo

# The dedicated runner isolates imports and blocks Python network access.
if os.getenv("PHASE1A_ISOLATED_TEST") != "1":
    raise unittest.SkipTest("Use python tests/run_phase1a_tests.py")

from sqlalchemy import create_engine, select, inspect, text, insert, update, event
from phase1a_pg_config import validate_test_url, backend_matches, REMOTE_APPROVAL
from sqlalchemy.orm import Session
from sqlalchemy.exc import DBAPIError
from core.database import Base
from core.models import RawListing, CrawlerState
from core.operational_models import operational_metadata, cycle_runs as runs, cycle_members as members
from core.crawl_schedule import SLOTS, SCHEDULE_VERSION
from tasks import cycle_tracking as tracking
from pipeline._00_crawler import DivarEnterpriseCrawler
from test_divar_extractor_regression import fixture
import main

TEHRAN = ZoneInfo("Asia/Tehran")


class TrackingCases:
    def test_metadata_separate(self):
        self.assertNotIn(runs.name, Base.metadata.tables)
        self.assertNotIn(members.name, Base.metadata.tables)
        self.assertNotIn(runs.key, Base.metadata.tables)
        self.assertNotIn(members.key, Base.metadata.tables)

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

    def crawler(self, context=None, http=None, target_pages=1):
        with patch("pipeline._00_crawler.get_crawler_session", return_value=http or Mock()):
            return DivarEnterpriseCrawler(self.db, target_pages=target_pages, run_context=context)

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

    def test_page_log_accounts_for_existing_saved_and_failed_details(self):
        from requests.exceptions import RetryError, Timeout
        context = self.context()
        self.db.add(RawListing(token="existing", raw_json="{}", is_processed=1))
        self.db.commit()
        http = Mock()
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": t}}
                             for t in ("existing", "good", "limited", "missing", "empty", "timeout", "json")],
            "pagination": {"data": {"page": 2}},
        }
        good = Mock(status_code=200)
        good.json.return_value = fixture()
        empty = Mock(status_code=200)
        empty.json.return_value = {}
        bad_json = Mock(status_code=200)
        bad_json.json.side_effect = ValueError("synthetic JSON")
        http.get.side_effect = [good, RetryError("too many 429 error responses"), Mock(status_code=404),
                                empty, Timeout(), bad_json]
        with patch("pipeline._00_crawler.time.sleep"), patch("builtins.print") as log:
            result = self.crawler(context, http).run(force_new_cycle=True)
        tracking.mark_crawl_complete(self.db, context, result)
        row = self.db.execute(select(runs)).mappings().one()
        self.assertEqual(row["metrics"]["inserted_tokens"], 1)
        self.assertEqual(result["existing_tokens"], 1)
        self.assertEqual(result["unaccounted_tokens"], 5)
        self.assertEqual((http.post.call_count, http.get.call_count), (1, 6))
        output = " ".join(str(call) for call in log.call_args_list)
        self.assertIn("found=7 existing=1 detail_requested=6 saved=1 detail_failed=5 insert_conflict=0", output)
        self.assertIn("unique_found=7 existing=1 confirmed_saved=1", output)
        for reason in ("HTTP_429", "HTTP_404", "EMPTY_DETAIL", "TIMEOUT", "JSON_ERROR"):
            self.assertIn(f"'{reason}': 1", output)
        self.assertNotIn("synthetic JSON", output)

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


    def test_registration_ack_lost_after_commit(self):
        slot = datetime(2026, 12, 13, 9, tzinfo=TEHRAN)
        commit = self.db.commit

        def lost_ack():
            commit()
            raise OSError("synthetic acknowledgement loss")

        with patch.object(self.db, "commit", side_effect=lost_ack):
            context = tracking.create_run(self.db, slot)
        row = self.db.execute(select(runs)).mappings().one()
        self.assertEqual(row["run_id"], context.run_id)
        self.assertEqual(row["attempt_id"], context.attempt_id)
        self.assertEqual(row["crawl_status"], "NOT_STARTED")

    def test_registration_ack_lost_after_rollback_no_second_insert(self):
        slot = datetime(2026, 12, 13, 9, tzinfo=TEHRAN)

        def lost_ack():
            self.db.rollback()
            raise OSError("synthetic acknowledgement loss")

        with patch.object(self.db, "commit", side_effect=lost_ack):
            with self.assertRaises(tracking.RegistrationUnconfirmed):
                tracking.create_run(self.db, slot)
        self.assertEqual(self.db.execute(select(runs)).all(), [])

    def test_registration_resolution_connection_unavailable(self):
        slot = datetime(2026, 12, 13, 9, tzinfo=TEHRAN)
        commit = self.db.commit

        def lost_ack():
            commit()
            raise OSError("synthetic acknowledgement loss")

        with patch.object(self.db, "commit", side_effect=lost_ack), patch.object(
                self.db, "invalidate", side_effect=OSError("test")):
            with self.assertRaises(tracking.TrackingAbort):
                tracking.create_run(self.db, slot)
        # Committed orphan, no retry and no second run.
        with Session(self.engine) as other:
            row = other.execute(select(runs)).mappings().one()
            self.assertEqual(row["crawl_status"], "NOT_STARTED")

    def test_start_rejects_bad_contract(self):
        cases = ({"tracking_integrity": "INVALID"}, {"schedule_version": "wrong"},
                 {"job_name": "wrong"}, {"operational_day": datetime(2020, 1, 1).date()})
        for i, values in enumerate(cases):
            with self.subTest(values=values):
                # Manual day is not compared to current day, so use scheduled.
                slot = datetime(2026, 12, 13 + i, 9, tzinfo=TEHRAN)
                context = tracking.create_run(self.db, slot)
                self.db.execute(update(runs).where(runs.c.run_id == context.run_id).values(**values))
                self.db.commit()
                with self.assertRaises(tracking.TrackingAbort):
                    tracking.start_crawl(self.db, context.run_id, context.attempt_id)
                self.assertEqual(self.db.execute(select(runs.c.crawl_status).where(
                    runs.c.run_id == context.run_id)).scalar_one(), "NOT_STARTED")
                self.db.rollback()

    def test_start_cas_rechecks_integrity_and_attempt(self):
        for values in ({"tracking_integrity": "INVALID"}, {"attempt_id": uuid4()}):
            context = tracking.create_run(self.db)
            original = tracking._cas

            def changed_before_cas(db, ctx, expected, **kw):
                db.execute(update(runs).where(runs.c.run_id == ctx.run_id).values(**values))
                return original(db, ctx, expected, **kw)

            with patch.object(tracking, "_cas", side_effect=changed_before_cas):
                with self.assertRaises(tracking.OwnershipLost):
                    tracking.start_crawl(self.db, context.run_id, context.attempt_id)
            self.assertEqual(self.db.execute(select(runs.c.crawl_status).where(
                runs.c.run_id == context.run_id)).scalar_one(), "NOT_STARTED")
            self.db.rollback()

    def test_processing_owner_after_complete_and_partial(self):
        for complete in (True, False):
            context = self.context()
            tracking.mark_crawl_complete(self.db, context, {
                "complete": complete, "completion_reason": "PAGE_LIMIT" if complete else "EMPTY_LIST_UNVERIFIED"})
            tracking.verify_processing_owner(self.db, context)
            self.db.execute(update(runs).where(runs.c.run_id == context.run_id).values(attempt_id=uuid4()))
            self.db.commit()
            with self.assertRaises(tracking.OwnershipLost):
                tracking.verify_processing_owner(self.db, context)

    def test_stale_child_never_enters_processor(self):
        self.crawler().save_raw_batch([("pending", {"x": 1})])
        context = tracking.create_run(self.db)
        crawler = Mock()

        def crawl(**kw):
            tracking.replace_stopped_attempt(self.db, context, stopped_owner_confirmed=True)
            return {"complete": True, "completion_reason": "PAGE_LIMIT"}

        crawler.run.side_effect = crawl
        with patch("core.database.get_db", return_value=iter([self.db])), patch(
                "pipeline.DivarEnterpriseCrawler", return_value=crawler), patch(
                "tasks.process_batch.run_processing_cycle") as processor:
            with self.assertRaises(tracking.OwnershipLost):
                main.job_crawl_and_process((context.run_id, context.attempt_id))
        processor.assert_not_called()
        self.assertEqual(self.db.get(RawListing, "pending").is_processed, 0)
        crawler.run.assert_called_once_with(force_new_cycle=True)

    def test_completion_unknown_never_enters_processor(self):
        self.crawler().save_raw_batch([("pending", {"x": 1})])
        context = tracking.create_run(self.db)
        crawler = Mock()
        crawler.run.return_value = {"complete": True, "completion_reason": "PAGE_LIMIT"}
        with patch("core.database.get_db", return_value=iter([self.db])), patch(
                "pipeline.DivarEnterpriseCrawler", return_value=crawler), patch(
                "tasks.process_batch.run_processing_cycle") as processor, patch.object(
                tracking, "mark_crawl_complete", side_effect=tracking.CompletionUnconfirmed("test")):
            with self.assertRaises(tracking.CompletionUnconfirmed):
                main.job_crawl_and_process((context.run_id, context.attempt_id))
        processor.assert_not_called()
        self.assertEqual(self.db.get(RawListing, "pending").is_processed, 0)

    def test_owned_partial_continues_existing_processor(self):
        self.crawler().save_raw_batch([("pending", {"x": 1})])
        context = tracking.create_run(self.db)
        crawler = Mock()
        crawler.run.return_value = {"complete": False, "completion_reason": "PAGINATION_END_UNVERIFIED"}

        def process(db, batch_size):
            db.execute(update(RawListing).where(RawListing.token == "pending").values(is_processed=1))
            db.commit()
            return 1

        with patch("core.database.get_db", return_value=iter([self.db])), patch(
                "pipeline.DivarEnterpriseCrawler", return_value=crawler), patch(
                "tasks.process_batch.run_processing_cycle", side_effect=process) as processor, patch("main.time.sleep"):
            main.job_crawl_and_process((context.run_id, context.attempt_id))
        processor.assert_called_once()
        row = self.db.execute(select(runs)).mappings().one()
        self.assertEqual((row["run_status"], row["crawl_status"], row["evaluation_status"]),
                         ("PARTIAL", "PARTIAL", "BLOCKED"))

    def test_spawn_failure_durable_and_not_overwriting_started_attempt(self):
        for started, error, expected in (
                (False, OSError("test"), "SPAWN_FAILED"),
                (False, subprocess.CalledProcessError(1, ["test"]), "CHILD_EXIT_BEFORE_CRAWL"),
                (True, subprocess.CalledProcessError(1, ["test"]), None)):
            context = tracking.create_run(self.db)
            if started:
                tracking.start_crawl(self.db, context.run_id, context.attempt_id)
            with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_SCHEDULER_ENABLED": "true"}), \
                 patch.object(tracking, "prepare_run", return_value=context), \
                 patch("core.database.SessionLocal", side_effect=lambda: Session(self.engine)), \
                 patch("core.database.engine", self.engine), \
                 patch("main.subprocess.run", side_effect=error):
                main.run_scheduled_job("crawl_and_process", datetime(2026, 12, 13, 9, tzinfo=TEHRAN))
            row = self.db.execute(select(runs).where(runs.c.run_id == context.run_id)).mappings().one()
            self.assertEqual(row["error_code"], expected)
            self.assertEqual(row["crawl_status"], "RUNNING" if started else "FAILED")
            self.assertEqual(row["run_status"], "RUNNING" if started else "FAILED")
            self.assertEqual(row["failure_stage"], None if started else "SPAWN")
            self.db.rollback()

    def test_failure_marker_preserves_primary_cause(self):
        context = self.context()
        tracking._invalidate_run(self.db, context)
        tracking.mark_crawl_failed(self.db, context, error_code="TRACKED_RAW_INSERT_FAILED")
        row = self.db.execute(select(runs)).mappings().one()
        self.assertEqual(row["error_code"], "MEMBERSHIP_FAILED")
        self.assertEqual(row["failure_stage"], "TRACKING")
        self.assertEqual(row["metrics"]["final_error_code"], "TRACKED_RAW_INSERT_FAILED")

    def test_invalidation_commit_unknown_does_not_store_raw(self):
        context = self.context()
        self.db.execute(insert(members).values(run_id=context.run_id, token="a",
                        first_seen_at=datetime.now(timezone.utc)))
        self.db.commit()
        commit = self.db.commit

        def lost_ack():
            commit()
            raise OSError("invalidation acknowledgement lost")

        with patch.object(self.db, "commit", side_effect=lost_ack):
            with self.assertRaises(tracking.TrackingAbort):
                self.crawler(context).save_raw_batch([("a", {"x": 1}), ("b", {"x": 2})])
        self.assertIsNone(self.db.get(RawListing, "a"))
        self.assertIsNone(self.db.get(RawListing, "b"))
        self.assertEqual(self.db.execute(select(runs.c.tracking_integrity)).scalar_one(), "INVALID")

    def test_rollback_failure_no_fallback(self):
        context = self.context()
        self.db.execute(insert(members).values(run_id=context.run_id, token="a",
                        first_seen_at=datetime.now(timezone.utc)))
        self.db.commit()
        with patch.object(self.db, "rollback", side_effect=OSError("test")), patch.object(
                tracking, "_fallback") as fallback:
            with self.assertRaises(tracking.TrackingAbort):
                self.crawler(context).save_raw_batch([("a", {"x": 1}), ("b", {"x": 2})])
        fallback.assert_not_called()
        with Session(self.engine) as other:
            self.assertIsNone(other.get(RawListing, "b"))

    def test_raw_statement_failure_does_not_retry_network(self):
        context = self.context()
        http = Mock()
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": "a"}}],
            "pagination": {"data": {"page": 2}},
        }
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = fixture()
        crawler = self.crawler(context, http)
        # Failure during statement construction, not a network failure.
        with patch("pipeline._00_crawler.time.sleep"), patch(
                "pipeline._00_crawler.pg_insert" if self.engine.dialect.name == "postgresql"
                else "pipeline._00_crawler.sqlite_insert", side_effect=OSError("test")):
            with self.assertRaises(tracking.RawStorageFailed):
                crawler.run(force_new_cycle=True)
        self.assertEqual((http.post.call_count, http.get.call_count), (1, 1))

    def test_raw_storage_failure_distinct_from_tracking_lock(self):
        context = self.context()
        from sqlalchemy.dialects.sqlite import insert as si
        from sqlalchemy.dialects.postgresql import insert as pi
        stmt = (pi if self.engine.dialect.name == "postgresql" else si)(RawListing.__table__).values(
            token="bad", raw_json=None).on_conflict_do_nothing(index_elements=["token"])
        with self.assertRaises(tracking.RawStorageFailed):
            tracking.save_tracked_batch(self.db, context, RawListing.__table__, stmt)
        self.assertIsNone(self.db.get(RawListing, "bad"))
        self.db.rollback()

    def test_membership_failure_after_prior_committed_batch(self):
        context = self.context()
        tracked = self.crawler(context)
        tracked.save_raw_batch([("first", {"x": 1})])
        self.db.execute(insert(members).values(run_id=context.run_id, token="second",
                        first_seen_at=datetime.now(timezone.utc)))
        self.db.commit()
        tracked.save_raw_batch([("second", {"x": 2}), ("third", {"x": 3})])
        self.assertFalse(context.valid)
        self.assertEqual(set(self.db.execute(select(members.c.token)).scalars()), {"first", "second"})
        self.assertIsNotNone(self.db.get(RawListing, "third"))

    def test_mixed_commit_evidence_aborts_without_fallback(self):
        context = self.context()
        self.crawler().save_raw_batch([("mixed", {"x": 1})])
        stamp = self.db.get(RawListing, "mixed").crawled_at
        self.db.rollback()
        with patch.object(tracking, "_fallback") as fallback:
            with self.assertRaises(tracking.TrackingAbort):
                tracking._resolve_commit(self.db, context, RawListing.__table__,
                                         [{"token": "mixed", "crawled_at": stamp}], Mock())
        fallback.assert_not_called()

    def test_commit_resolution_connection_failure_no_fallback(self):
        context = self.context()
        with patch.object(self.db, "invalidate", side_effect=OSError("test")), patch.object(
                tracking, "_fallback") as fallback:
            with self.assertRaises(tracking.TrackingAbort):
                tracking._resolve_commit(self.db, context, RawListing.__table__,
                                         [{"token": "a", "crawled_at": None}], Mock())
        fallback.assert_not_called()

    def test_operational_constraints_reject_invalid_state(self):
        from sqlalchemy.exc import IntegrityError
        context = tracking.create_run(self.db)
        for values in ({"tracking_integrity": "UNKNOWN"}, {"trigger_type": "SCHEDULED"},
                       {"run_status": "UNKNOWN"}, {"run_status": "SUCCESS"}, {"crawl_status": "UNKNOWN"},
                       {"finished_at": datetime(2000, 1, 1, tzinfo=timezone.utc)}):
            with self.subTest(values=values):
                with self.assertRaises(IntegrityError):
                    self.db.execute(update(runs).where(runs.c.run_id == context.run_id).values(**values))
                    self.db.commit()
                self.db.rollback()
        with self.assertRaises(IntegrityError):
            self.db.execute(insert(members).values(run_id=uuid4(), token="no-run",
                            first_seen_at=datetime.now(timezone.utc)))
            self.db.commit()
        self.db.rollback()

    def test_registration_orphan_blocks_second_spawn(self):
        slot = datetime(2026, 12, 13, 9, tzinfo=TEHRAN)
        context = tracking.create_run(self.db, slot)
        # Simulate parent death after durable registration and before spawn.
        with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_SCHEDULER_ENABLED": "true"}), \
                patch.object(tracking, "prepare_run", side_effect=lambda s: tracking.create_run(self.db, s)), \
                patch("main.subprocess.run") as spawn:
            main.run_scheduled_job("crawl_and_process", slot)
            spawn.assert_not_called()
        self.assertEqual(self.db.execute(select(runs.c.run_id)).scalar_one(), context.run_id)
        self.assertEqual(self.db.execute(select(runs.c.crawl_status)).scalar_one(), "NOT_STARTED")

    def test_query_count_per_raw_batch(self):
        counts = []
        context = self.context()
        for tracked in (False, True):
            statements = []
            def record(conn, cursor, statement, parameters, execution_context, executemany):
                statements.append(statement)
            event.listen(self.engine, "before_cursor_execute", record)
            try:
                self.crawler(context if tracked else None).save_raw_batch(
                    [("tracked-q" if tracked else "legacy-q", fixture())])
            finally:
                event.remove(self.engine, "before_cursor_execute", record)
            counts.append(len(statements))
        self.assertEqual(counts, [1, 5 if self.engine.dialect.name == "postgresql" else 3])

    def test_detail_structure_matrix(self):
        invalid = ({}, {"seo": {}}, {"sections": []}, {"webengage": {}},
                   {"seo": {"post_seo_schema": {}}}, {"sections": [{"widgets": []}]},
                   {"seo": {"meta": "only"}}, {"share": {"title": "only"}},
                   {"sections": [{"section_name": "LIST_DATA", "widgets": [None]}]})
        valid = (fixture(), {"webengage": {"price": 0}},
                 {"seo": {"post_seo_schema": {"model": "fixture"}}},
                 {"sections": fixture()["sections"]})
        for payload in invalid + valid:
            with self.subTest(payload=payload):
                observation = tracking.CrawlObservation()
                observation.discovered.add("x")
                observation.accounted.add("x")
                observation.completion_reason = "PAGE_LIMIT"
                observation.record_detail("x", payload)
                self.assertEqual(observation.result()["complete"], payload in valid)

    def test_malformed_nested_detail_persists_partial_without_extra_http(self):
        # Both independent-review reproductions, plus a healthy control.
        from pipeline._01_extractor import extract_raw_cleaned_features
        cases = (
            ({"seo": {"post_seo_schema": {"model": "fixture"}}, "sections": [None]}, False),
            ({"seo": {"post_seo_schema": {"model": "fixture", "offers": ["invalid"]}}}, False),
            (fixture(), True),
        )
        for i, (payload, complete) in enumerate(cases):
            with self.subTest(case=i):
                context = self.context()
                token = f"nested-review-{i}"
                http = Mock()
                http.post.return_value.json.return_value = {
                    "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": token}}],
                    "pagination": {"data": {"page": 2}},
                }
                http.get.return_value.status_code = 200
                http.get.return_value.json.return_value = payload
                with patch("pipeline._00_crawler.time.sleep"):
                    result = self.crawler(context, http).run(force_new_cycle=True)
                self.assertEqual(result["complete"], complete)
                tracking.mark_crawl_complete(self.db, context, result)
                self.assertEqual((http.post.call_count, http.get.call_count), (1, 1))
                # Read committed state from a different session.
                with Session(self.engine) as reader:
                    run = reader.execute(select(runs).where(
                        runs.c.run_id == context.run_id)).mappings().one()
                    raw = reader.get(RawListing, token)
                    self.assertEqual(raw.raw_json, json.dumps(payload, ensure_ascii=False))
                    self.assertEqual(raw.is_processed, 0)
                    self.assertEqual(run["crawl_status"], "COMPLETE" if complete else "PARTIAL")
                    self.assertEqual(run["run_status"], "RUNNING" if complete else "PARTIAL")
                    self.assertEqual(run["evaluation_status"], "BLOCKED")
                    self.assertEqual(run["metrics"]["complete"], complete)
                    self.assertEqual(run["metrics"]["schema_failures"], 0 if complete else 1)
                    self.assertEqual(run["metrics"]["inserted_tokens"], 1)
                    self.assertEqual(reader.execute(select(members.c.token).where(
                        members.c.run_id == context.run_id)).scalar_one(), token)
                    # Prove the original extraction failure without changing the extractor.
                    if complete:
                        self.assertTrue(extract_raw_cleaned_features(raw.raw_json)["brand_model_raw"])
                    else:
                        with self.assertRaises(AttributeError):
                            extract_raw_cleaned_features(raw.raw_json)

    def test_known_nested_shapes_checked_before_positive_evidence(self):
        # A valid model must not mask a malformed consumed container.
        base = {"seo": {"post_seo_schema": {"model": "fixture"}}}
        for extra in (
                {"sections": None}, {"sections": [None]}, {"sections": [{"widgets": None}]},
                {"sections": [{"widgets": [None]}]}, {"share": None}, {"city": ["bad"]},
                {"seo": {"post_seo_schema": {"model": "fixture", "offers": ["bad"]}}},
                {"seo": {"post_seo_schema": {"model": "fixture", "mileageFromOdometer": "bad"}}},
                {"seo": {"post_seo_schema": {"model": "fixture"}, "web_info": ["bad"]}},
                {"sections": [{"section_name": "LIST_DATA", "widgets": [
                    {"widget_type": "GROUP_INFO_ROW", "data": {"items": [None]}}]}]},
                {"sections": [{"section_name": "LIST_DATA", "widgets": [
                    {"widget_type": "WRAPPER_ROW", "data": {"chip_list": {"chips": [None]}}}]}]},
                {"sections": [{"section_name": "LIST_DATA", "widgets": [
                    {"widget_type": "SELECTOR_ROW", "data": {"action": {"payload": {
                        "modal_page": {"widget_list": [None]}}}}}]}]},
                {"sections": [{"section_name": "TITLE", "widgets": [
                    {"widget_type": "EXPANDABLE_SECTION", "data": {"widget_list": [None]}}]}]},
        ):
            with self.subTest(extra=extra):
                self.assertFalse(tracking._detail_has_evidence(dict(base, **extra)))
        # Missing optional fields, tolerated null maps, and unknown fields
        # are not schema failures when positive evidence exists.
        for payload in (
                base, fixture(), dict(base, sections=[], webengage=None, city=None),
                {"seo": {"post_seo_schema": {"model": "fixture", "offers": None,
                                             "mileageFromOdometer": None}, "web_info": None}},
                dict(base, unknown={"anything": [None]}, sections=[
                    {"section_name": "OTHER", "widgets": [{"widget_type": "UNKNOWN", "data": None}]}]),
        ):
            with self.subTest(payload=payload):
                self.assertTrue(tracking._detail_has_evidence(payload))

    def test_pagination_matrix_preserves_http_behavior(self):
        # Even with a valid detail, empty cursor is not verified terminal evidence.
        for i, pagination in enumerate(({}, {"data": None}, {"data": {}}, {"data": []})):
            with self.subTest(pagination=pagination):
                context = self.context()
                http = Mock()
                token = f"pag{i}"
                http.post.return_value.json.return_value = {
                    "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": token}}],
                    "pagination": pagination,
                }
                http.get.return_value.status_code = 200
                http.get.return_value.json.return_value = fixture()
                with patch("pipeline._00_crawler.time.sleep"):
                    result = self.crawler(context, http).run(force_new_cycle=True)
                self.assertFalse(result["complete"])
                self.assertEqual(result["pages_completed"], 1)
                self.assertEqual((http.post.call_count, http.get.call_count), (1, 1))
                self.assertEqual(json.loads(self.db.get(RawListing, token).raw_json), fixture())
                self.db.rollback()

    def test_pagination_missing_null_malformed_diagnostic(self):
        for value in (None, [], "bad", {"data": []}, {"data": "bad"}, {"data": None}, {}):
            observation = tracking.CrawlObservation()
            observation.record_pagination(value, None)
            self.assertTrue(observation.pagination_unverified)
        observation = tracking.CrawlObservation()
        observation.record_pagination({"data": {"page": 2}}, {"page": 2})
        self.assertTrue(observation.pagination_unverified)

    def test_pagination_nonadjacent_loop_detected_without_extra_http(self):
        context = self.context()
        http = Mock()
        http.post.return_value.json.side_effect = [
            {"list_widgets": [{"widget_type": "POST_ROW", "data": {"token": f"loop{i}"}}],
             "pagination": {"data": {"cursor": cursor}}} for i, cursor in enumerate(("A", "B", "A"))]
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = fixture()
        with patch("pipeline._00_crawler.time.sleep"):
            result = self.crawler(context, http, target_pages=3).run(force_new_cycle=True)
        self.assertTrue(result["pagination_unverified"])
        self.assertFalse(result["complete"])
        self.assertEqual((http.post.call_count, http.get.call_count), (3, 3))

    def test_retry_attempt_count_excludes_terminal_failure(self):
        context = self.context()
        http = Mock()
        http.post.side_effect = OSError("offline")
        crawler = self.crawler(context, http)
        with patch("pipeline._00_crawler.time.sleep"):
            with self.assertRaises(RuntimeError):
                crawler.run(force_new_cycle=True)
        result = crawler.observation.result()
        self.assertEqual((result["page_failures"], result["retries_scheduled"], result["retry_attempts"]), (6, 5, 5))
        self.assertFalse(result["complete"])
        self.assertEqual(http.post.call_count, 6)

    def test_http_trace_legacy_vs_tracked(self):
        traces = []
        for tracked in (False, True):
            context = self.context() if tracked else None
            http = Mock()
            token = "tracked" if tracked else "legacy"
            http.post.side_effect = [OSError("offline"), http.post.return_value]
            http.post.return_value.json.return_value = {
                "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": token}}],
                "pagination": {"data": {"page": 2}},
            }
            http.get.return_value.status_code = 200
            http.get.return_value.json.return_value = fixture()
            with patch("pipeline._00_crawler.time.sleep"), patch("pipeline._00_crawler.random.choice", return_value="fixture-agent"):
                self.crawler(context, http).run(force_new_cycle=True)
            traces.append([(name, tuple(str(a).replace(token, "TOKEN") for a in args),
                            str(kw).replace(token, "TOKEN"))
                           for name, args, kw in http.mock_calls if name in ("post", "get")])
        self.assertEqual(traces[0], traces[1])

    def test_detail_empty_containers_are_partial_and_raw_preserved(self):
        for i, payload in enumerate(({"seo": {}}, {"sections": []}, {"webengage": {}})):
            context = self.context()
            token = f"empty{i}"
            http = Mock()
            http.post.return_value.json.return_value = {
                "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": token}}],
                "pagination": {"data": {"page": 2}}}
            http.get.return_value.status_code = 200
            http.get.return_value.json.return_value = payload
            with patch("pipeline._00_crawler.time.sleep"), patch("builtins.print") as log:
                result = self.crawler(context, http).run(force_new_cycle=True)
            self.assertFalse(result["complete"])
            self.assertIn("complete=False", " ".join(str(c) for c in log.call_args_list))
            self.assertEqual(json.loads(self.db.get(RawListing, token).raw_json), payload)
            self.assertEqual((http.post.call_count, http.get.call_count), (1, 1))
            self.db.rollback()


class SQLiteTrackingTests(TrackingCases, unittest.TestCase):
    def setUp(self):
        # File-backed temporary SQLite survives connection invalidation.
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine = create_engine("sqlite:///" + str(Path(directory.name) / "tracking.sqlite3"),
                                    execution_options={"schema_translate_map": {"public": None}})

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(dbapi_connection, _):
            dbapi_connection.execute("PRAGMA foreign_keys=ON")

        RawListing.__table__.create(self.engine)
        CrawlerState.__table__.create(self.engine)
        operational_metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.db.close)


PG_OPT_IN = os.getenv("PHASE1A_POSTGRES_OPT_IN") == "1"
MIGRATION = Path(__file__).resolve().parents[1] / "migrations" / "001_worker_cycle_tracking.sql"
MIGRATION_1B = MIGRATION.with_name("002_worker_processing_completion.sql")


def _pg_admin(test):
    try:
        url = validate_test_url(os.environ.get("PHASE1A_TEST_DATABASE_URL"),
                                allow_remote=os.getenv(REMOTE_APPROVAL) == "1")
    except ValueError:
        test.fail("Use an explicitly approved phase1a_test endpoint with a dedicated limited role")
    engine = create_engine(url)
    test.addCleanup(engine.dispose)
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT current_database() AS db, current_user AS usr,
                   host(inet_server_addr()) AS server, inet_server_port() AS port,
                   r.rolsuper, r.rolcreaterole, r.rolcreatedb, r.rolreplication,
                   r.rolbypassrls,
                   has_database_privilege(current_user, current_database(), 'CREATE') AS db_create,
                   has_schema_privilege(current_user, 'public', 'USAGE') AS public_usage,
                   has_schema_privilege(current_user, 'public', 'CREATE') AS public_create,
                   NOT EXISTS (SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                       WHERE n.nspname='public' AND c.relkind IN ('r','p','v','m','f','S')) AS public_empty
            FROM pg_roles r WHERE r.rolname = current_user
        """)).mappings().one()
        if (not backend_matches(url, row)
                or any(row[k] for k in ("rolsuper", "rolcreaterole", "rolcreatedb",
                                        "rolreplication", "rolbypassrls"))):
            test.fail("PostgreSQL endpoint or least-privilege test role could not be verified")
        if not all(row[k] for k in ("db_create", "public_usage", "public_create")):
            test.fail("Grant CREATE on phase1a_test and USAGE, CREATE on its public schema to the test role")
        if not row["public_empty"]:
            test.fail("PostgreSQL tests require an empty disposable public schema; no automatic cleanup")
    return engine, url


def _apply_sql(engine, script):
    # The migration controls its own BEGIN/COMMIT; no production auto-DDL.
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        try:
            conn.exec_driver_sql(script)
        except Exception:
            conn.exec_driver_sql("ROLLBACK")
            raise


@unittest.skipUnless(PG_OPT_IN, "PostgreSQL not explicitly requested (--postgres)")
class PostgreSQLTrackingTests(TrackingCases, unittest.TestCase):
    def setUp(self):
        admin, url = _pg_admin(self)
        self.schema = "phase1a_" + uuid4().hex
        with admin.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA "{self.schema}"'))
        def drop_schema():
            with admin.begin() as conn:
                conn.execute(text(f'DROP SCHEMA "{self.schema}" CASCADE'))
        self.addCleanup(drop_schema)
        self.engine = create_engine(url, connect_args={"options": f"-csearch_path={self.schema}"},
                                    execution_options={"schema_translate_map": {"public": self.schema}})
        self.addCleanup(self.engine.dispose)
        RawListing.__table__.create(self.engine)
        CrawlerState.__table__.create(self.engine)
        # Run the migration's actual DDL, with only schema qualifiers mapped
        # to the isolated UUID schema. Exact public migration has a separate test.
        script = MIGRATION.read_text(encoding="utf-8").replace("public.", f'"{self.schema}".')
        _apply_sql(self.engine, script)
        _apply_sql(self.engine, MIGRATION_1B.read_text(encoding="utf-8").replace("public.", f'"{self.schema}".'))
        self.db = Session(self.engine)
        self.addCleanup(self.db.close)

    def _fast_bounds(self, db):
        db.execute(text("SET LOCAL lock_timeout = '150ms'"))
        db.execute(text("SET LOCAL statement_timeout = '2s'"))

    def test_same_slot_lock_timeout_never_spawns_legacy(self):
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        for commit_first in (True, False):
            slot = datetime(2026, 12, 13 if commit_first else 14, 9, tzinfo=TEHRAN)
            with Session(self.engine) as holder:
                holder.execute(pg_insert(runs).values(
                    run_id=uuid4(), attempt_id=uuid4(), job_name="crawl_and_process",
                    scheduled_slot=slot, trigger_type="SCHEDULED", schedule_version=SCHEDULE_VERSION,
                    operational_day=tracking.operational_day(slot), tracking_integrity="VALID",
                    run_status="RUNNING", crawl_status="NOT_STARTED", processing_status="NOT_VERIFIED",
                    evaluation_status="BLOCKED"))
                with patch.object(tracking, "_bounded", side_effect=self._fast_bounds), patch.object(
                        tracking, "prepare_run", side_effect=lambda s: tracking.create_run(self.db, s)), patch(
                        "main.subprocess.run") as spawn, patch.dict(os.environ, {
                        "WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_SCHEDULER_ENABLED": "true"}):
                    main.run_scheduled_job("crawl_and_process", slot)
                    spawn.assert_not_called()
                holder.commit() if commit_first else holder.rollback()
            self.assertEqual(self.db.execute(select(runs.c.run_id).where(
                runs.c.scheduled_slot == slot)).first() is not None, commit_first)
            self.db.rollback()

    def test_table_lock_timeout_never_spawns(self):
        with Session(self.engine) as holder:
            holder.execute(text(f'LOCK TABLE "{self.schema}".worker_cycle_runs IN ACCESS EXCLUSIVE MODE'))
            with patch.object(tracking, "_bounded", side_effect=self._fast_bounds), patch.object(
                    tracking, "prepare_run", side_effect=lambda s: tracking.create_run(self.db, s)), patch(
                    "main.subprocess.run") as spawn, patch.dict(os.environ, {
                    "WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_SCHEDULER_ENABLED": "true"}):
                main.run_scheduled_job("crawl_and_process", datetime(2026, 12, 13, 9, tzinfo=TEHRAN))
                spawn.assert_not_called()
            holder.rollback()

    def test_two_recovery_attempts_only_one_succeeds(self):
        context = self.context()
        barrier = Barrier(2)

        def replace_owner():
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                try:
                    tracking.replace_stopped_attempt(db, context, stopped_owner_confirmed=True)
                    return True
                except tracking.OwnershipLost:
                    return False

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(lambda _: replace_owner(), range(2)))
        self.assertEqual(sorted(outcomes), [False, True])
        with self.assertRaises(tracking.OwnershipLost):
            tracking.verify_processing_owner(self.db, context)

    def test_recovery_contends_with_final_batch_owner_lock(self):
        context = self.context()
        original_commit = self.db.commit

        def contend_before_commit():
            # The actual batch has inserted both Raw and Membership and still
            # holds the run row lock. A second session cannot fence it yet.
            with Session(self.engine) as contender, patch.object(
                    tracking, "_bounded", side_effect=self._fast_bounds):
                with self.assertRaises(DBAPIError):
                    tracking.replace_stopped_attempt(contender, context, stopped_owner_confirmed=True)
            original_commit()

        with patch.object(self.db, "commit", side_effect=contend_before_commit):
            self.assertEqual(self.crawler(context).save_raw_batch([("final", fixture())]), 1)
        self.assertEqual(self.db.execute(select(members.c.token)).scalar_one(), "final")
        self.db.rollback()

    def test_dbapi_connection_closed_before_commit(self):
        context = self.context()
        # Real driver connection closure, before COMMIT reaches the server.
        @event.listens_for(self.engine, "commit", once=True)
        def disconnect(conn):
            conn.connection.driver_connection.close()

        self.assertEqual(self.crawler(context).save_raw_batch([("disconnect", fixture())]), 1)
        self.assertFalse(context.valid)
        self.assertEqual(self.db.execute(select(members.c.token)).all(), [])
        self.assertIsNotNone(self.db.get(RawListing, "disconnect"))

    def test_dbapi_commit_response_lost_after_commit(self):
        import psycopg2
        context = self.context()
        original_commit = self.engine.dialect.do_commit
        calls = 0

        def lost_ack(connection):
            nonlocal calls
            calls += 1
            original_commit(connection)
            if calls == 1:
                getattr(connection, "driver_connection", connection).close()
                raise psycopg2.OperationalError("server closed the connection unexpectedly")

        # Real database commit and real driver closure, synthetic ACK error.
        # This is not a wire-level TCP lost-COMMIT-response test.
        with patch.object(self.engine.dialect, "do_commit", side_effect=lost_ack):
            self.assertEqual(self.crawler(context).save_raw_batch([("ack", fixture())]), 1)
        self.assertTrue(context.valid)
        self.assertEqual(self.db.execute(select(members.c.token)).scalar_one(), "ack")

    def test_schema_mapping_ignores_search_path(self):
        context = self.context()
        self.db.execute(text("SET LOCAL search_path = pg_catalog"))
        self.assertEqual(self.db.execute(select(runs.c.run_id)).scalar_one(), context.run_id)
        self.db.rollback()


@unittest.skipUnless(PG_OPT_IN, "PostgreSQL not explicitly requested (--postgres)")
class PostgreSQLMigrationTests(unittest.TestCase):
    def test_literal_migration_and_rollback(self):
        # Additional explicit gate: dedicated, empty public schema only.
        admin, _ = _pg_admin(self)
        script = MIGRATION.read_text(encoding="utf-8")
        with admin.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            if not conn.execute(text("SELECT pg_try_advisory_lock(192784101)")).scalar_one():
                self.fail("Another migration test is active")
            try:
                existing = conn.execute(text("""
                    SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                    WHERE n.nspname='public' AND c.relkind IN ('r','p','v','m','f','S')
                """)).scalar_one()
                if existing:
                    self.fail("Exact migration test requires an empty disposable public schema")
                # Force failure before COMMIT, then prove no table survived.
                bad = script.rsplit("COMMIT;", 1)[0] + "SELECT 1/0; COMMIT;"
                with self.assertRaises(DBAPIError):
                    try:
                        conn.exec_driver_sql(bad)
                    finally:
                        conn.exec_driver_sql("ROLLBACK")
                self.assertNotIn(runs.name, inspect(conn).get_table_names(schema="public"))
                self.assertNotIn(members.name, inspect(conn).get_table_names(schema="public"))
                conn.exec_driver_sql(script)
                try:
                    upgrade = MIGRATION_1B.read_text(encoding="utf-8")
                    bad_upgrade = upgrade.rsplit("COMMIT;", 1)[0] + "SELECT 1/0; COMMIT;"
                    with self.assertRaises(DBAPIError):
                        try:
                            conn.exec_driver_sql(bad_upgrade)
                        finally:
                            conn.exec_driver_sql("ROLLBACK")
                    self.assertNotIn("process_finished_at", {c["name"] for c in
                        inspect(conn).get_columns(runs.name, schema="public")})
                    try:
                        conn.exec_driver_sql(upgrade)
                    except Exception:
                        conn.exec_driver_sql("ROLLBACK")
                        raise
                    inspector = inspect(conn)
                    for table in (runs, members):
                        columns = {c["name"]: c for c in inspector.get_columns(table.name, schema="public")}
                        self.assertEqual(set(columns), {c.name for c in table.columns})
                        for col in table.columns:
                            actual = columns[col.name]
                            self.assertEqual(actual["nullable"], col.nullable)
                            self.assertEqual(str(actual["type"].compile(dialect=conn.dialect)),
                                             str(col.type.compile(dialect=conn.dialect)))
                            if col.server_default is not None:
                                expected = str(col.server_default.arg)
                                if expected == "NOT_VERIFIED":
                                    expected = "'NOT_VERIFIED'"
                                self.assertEqual(re.sub(r"::[a-z ]+$", "", actual["default"]), expected)
                            else:
                                self.assertIsNone(actual["default"])
                        self.assertEqual(inspector.get_pk_constraint(table.name, schema="public")["constrained_columns"],
                                         [c.name for c in table.primary_key.columns])
                        from sqlalchemy import UniqueConstraint, CheckConstraint
                        self.assertEqual({x["name"] for x in inspector.get_unique_constraints(table.name, schema="public")},
                                         {c.name for c in table.constraints if isinstance(c, UniqueConstraint)})
                        self.assertEqual({x["name"] for x in inspector.get_check_constraints(table.name, schema="public")},
                                         {c.name for c in table.constraints if isinstance(c, CheckConstraint)})
                        self.assertEqual({x["name"] for x in inspector.get_indexes(table.name, schema="public")
                                          if not x.get("duplicates_constraint")},
                                         {i.name for i in table.indexes})
                    fk = inspector.get_foreign_keys(members.name, schema="public")
                    self.assertEqual(len(fk), 1)
                    self.assertEqual((fk[0]["referred_table"], fk[0]["referred_columns"], fk[0]["constrained_columns"]),
                                     (runs.name, ["run_id"], ["run_id"]))
                    # Versioned migration must reject reapplication, not hide drift.
                    with self.assertRaises(DBAPIError):
                        try:
                            conn.exec_driver_sql(script)
                        finally:
                            conn.exec_driver_sql("ROLLBACK")
                    self.assertIn(runs.name, inspect(conn).get_table_names(schema="public"))
                finally:
                    # Only the two tables created by this exact test, no CASCADE.
                    conn.exec_driver_sql("DROP TABLE public.worker_cycle_members")
                    conn.exec_driver_sql("DROP TABLE public.worker_cycle_runs")
            finally:
                conn.execute(text("SELECT pg_advisory_unlock(192784101)"))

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

    def test_legacy_orchestration_without_operational_queries(self):
        engine = create_engine("sqlite:///:memory:")
        self.addCleanup(engine.dispose)
        RawListing.__table__.create(engine)
        CrawlerState.__table__.create(engine)
        with Session(engine) as db:
            db.execute(insert(RawListing).values(token="pending", raw_json="{}", is_processed=0))
            db.commit()
            statements = []
            def record(conn, cursor, statement, parameters, execution_context, executemany):
                statements.append(statement)
            event.listen(engine, "before_cursor_execute", record)

            def process(db, batch_size):
                db.execute(update(RawListing).where(RawListing.token == "pending").values(is_processed=1))
                db.commit()
                return 1

            with patch("core.database.get_db", return_value=iter([db])), patch(
                    "pipeline.DivarEnterpriseCrawler"), patch("tasks.process_batch.run_processing_cycle",
                    side_effect=process) as processor, patch("main.time.sleep"):
                main.job_crawl_and_process()
            processor.assert_called_once()
            self.assertFalse(any("worker_cycle_" in stmt for stmt in statements))

    def test_runner_strips_inherited_pg_and_runtime_environment(self):
        from run_phase1a_tests import isolated_environment
        inherited = {"PATH": "fixture-path", "PGHOST": "untrusted", "PGSERVICE": "untrusted",
                     "PGOPTIONS": "untrusted", "PHASE1A_POSTGRES_OPT_IN": "1",
                     "PHASE1A_TEST_DATABASE_URL": "untrusted", "GEMINI_API_KEY": "untrusted",
                     "DATABASE_URL": "untrusted", "HTTPS_PROXY": "untrusted"}
        env = isolated_environment(inherited, False)
        self.assertEqual(env["PATH"], "fixture-path")
        self.assertEqual(env["DATABASE_URL"], "sqlite:///:memory:")
        self.assertEqual(env["GEMINI_API_KEY"], "isolated-test-key")
        self.assertEqual(env["PHASE1A_POSTGRES_OPT_IN"], "0")
        for key in ("PGHOST", "PGSERVICE", "PGOPTIONS", "PHASE1A_TEST_DATABASE_URL", "HTTPS_PROXY"):
            self.assertNotIn(key, env)

    def test_flag_default_off(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(main.run_tracking_enabled())

    def test_heavy_jobs_remain_serial_subprocesses(self):
        with patch.dict(os.environ, {"WORKER_SCHEDULER_ENABLED":"true",
                                     "WORKER_RUN_TRACKING_ENABLED":"false",
                                     "ESTIMATOR_ENABLED":"true"}), patch("main.subprocess.run") as spawn:
            for name in ("crawl_and_process","notifications","update_main","zero_prices",
                         "factory_prices","dollar_price","estimator"):
                main.run_scheduled_job(name)
        self.assertEqual(spawn.call_count,7)
        for invocation in spawn.call_args_list:
            self.assertTrue(invocation.kwargs["check"])
            self.assertEqual(invocation.kwargs["env"]["OMP_NUM_THREADS"],"1")
            self.assertEqual(invocation.args[0][:2],[main.sys.executable,"-u"])
        self.assertEqual(spawn.call_args_list[1].args[0][-2:],["--run-job","notifications"])
        self.assertEqual(spawn.call_args_list[-1].args[0][-3:],["-m","tasks.estimator_runner","--publish"])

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

    def test_registration_failures_never_spawn_legacy(self):
        for error in (tracking.TrackingUnavailable("REGISTRATION_LOCK_CONTENTION"),
                      tracking.TrackingUnavailable("REGISTRATION_TIMEOUT"),
                      tracking.TrackingUnavailable("REGISTRATION_DEADLOCK"),
                      tracking.RegistrationUnconfirmed("RUN_REGISTRATION_COMMIT_UNKNOWN"),
                      RuntimeError("test")):
            with self.subTest(error=type(error).__name__), patch.dict(os.environ, {
                    "WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_SCHEDULER_ENABLED": "true"}), patch.object(
                    tracking, "prepare_run", side_effect=error), patch("main.subprocess.run") as spawn:
                main.run_scheduled_job("crawl_and_process", datetime(2026, 12, 13, 9, tzinfo=TEHRAN))
                spawn.assert_not_called()

    def test_manual_registration_failure_and_untracked_override(self):
        with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_SCHEDULER_ENABLED": "true"}), \
                patch.object(tracking, "prepare_run", side_effect=tracking.TrackingUnavailable("test")), \
                patch("main.job_crawl_and_process") as crawl:
            with self.assertRaises(SystemExit):
                main.run_child_job("crawl_and_process")
            with self.assertRaises(SystemExit):
                main.run_child_job("crawl_and_process", without_tracking=True)
            crawl.assert_not_called()

    def test_tracking_off_and_invalid_flag_legacy(self):
        for flag in ("false", "invalid"):
            with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": flag, "WORKER_SCHEDULER_ENABLED": "true"}), \
                    patch("main.job_crawl_and_process") as crawl, patch.object(tracking, "prepare_run") as register:
                main.run_child_job("crawl_and_process")
                crawl.assert_called_once_with()
                register.assert_not_called()

    def test_missing_slot_and_timezone_mismatch_do_not_spawn(self):
        with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_SCHEDULER_ENABLED": "true"}), \
                patch.object(tracking, "prepare_run") as register, patch("main.subprocess.run") as spawn:
            main.run_scheduled_job("crawl_and_process")
            job = main.register_crawl_job("00:00")
            self.addCleanup(main.schedule.cancel_job, job)
            job.next_run = datetime(2026, 12, 13, 9, tzinfo=TEHRAN).astimezone().replace(tzinfo=None)
            job.job_func()
            register.assert_not_called()
            spawn.assert_not_called()

    def test_schedule_single_source_and_date_boundaries(self):
        self.assertEqual(SCHEDULE_VERSION, "tehran-crawl-v1:" + ",".join(SLOTS))
        self.assertEqual(main.SLOTS, tracking.SLOTS)
        for dt, expected in ((datetime(2027, 1, 1, tzinfo=TEHRAN), "2026-12-31"),
                             (datetime(2027, 2, 1, tzinfo=TEHRAN), "2027-01-31")):
            self.assertEqual(tracking.operational_day(dt.astimezone(timezone.utc)).isoformat(), expected)

    def test_real_run_pending_preserves_old_due_slot(self):
        from datetime import timedelta
        with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true"}), patch("main.run_scheduled_job") as spawn:
            job = main.register_crawl_job("00:00")
            self.addCleanup(main.schedule.cancel_job, job)
            due = (datetime.now(TEHRAN) - timedelta(days=2)).replace(hour=0, minute=0, second=0, microsecond=0)
            job.next_run = due.astimezone().replace(tzinfo=None)
            main.schedule.run_pending()
            spawn.assert_called_once_with("crawl_and_process", scheduled_slot=due)

    def test_duplicate_slot_does_not_spawn(self):
        with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_SCHEDULER_ENABLED": "true"}), \
             patch.object(tracking, "prepare_run", side_effect=tracking.DuplicateSlot("test")), \
             patch("main.subprocess.run") as spawn:
            main.run_scheduled_job("crawl_and_process", datetime(2026, 12, 13, 9, tzinfo=TEHRAN))
        spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
