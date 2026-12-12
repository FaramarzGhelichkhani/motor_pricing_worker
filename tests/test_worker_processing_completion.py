"""Phase 1B synthetic SQLite integration and opt-in reviewer-owned PostgreSQL.

Run using tests/run_phase1a_tests.py (includes 1A and 1B; --postgres optional).
No real Divar/Gemini calls. Temporary databases and schemas are cleaned up.
"""
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

if os.getenv("PHASE1A_ISOLATED_TEST") != "1":
    raise unittest.SkipTest("Use python tests/run_phase1a_tests.py")

from sqlalchemy import create_engine, event, select, update, delete, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from core.models import RawListing, ProcessedListing, CrawlerState
from core.operational_models import operational_metadata, cycle_runs as runs, cycle_members as members
from pipeline._00_crawler import DivarEnterpriseCrawler
from tasks import cycle_tracking as tracking
from tasks import processing_completion as completion
from test_divar_extractor_regression import fixture
from test_worker_run_tracking import _pg_admin, _apply_sql, PG_OPT_IN, MIGRATION
import main

MIGRATION_1B = MIGRATION.with_name("002_worker_processing_completion.sql")
FLAGS = {"WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_PROCESSING_COMPLETION_ENABLED": "true",
         "WORKER_SINGLE_PROCESSOR_CONFIRMED": "true", "WORKER_SCHEDULER_ENABLED": "true"}


def ai_result(token, *, valid=True, confidence=.99):
    fields = dict(token=token, corrected_brand="Yamaha", corrected_model="Aerox 155",
                  is_valid_ad=valid, confidence_score=confidence, is_system_guess_correct=True,
                  is_copy=False, seller_type="private", technical_score=4, is_real_price=True)
    for flag in ("clean accessories new_consumables first_owner white_doc full_docs incomplete_docs "
                 "insurance accident engine_issue installment swap urgent service new").split():
        fields["flag_" + flag] = False
    return SimpleNamespace(**fields)


class CompletionCases:
    def start(self, records=(), *, complete=True, finish_crawl=True):
        context = tracking.create_run(self.db)
        context = tracking.start_crawl(self.db, context.run_id, context.attempt_id)
        with patch("pipeline._00_crawler.get_crawler_session", return_value=Mock()):
            crawler = DivarEnterpriseCrawler(self.db, run_context=context)
            crawler.save_raw_batch(list(records))
        if finish_crawl:
            tracking.mark_crawl_complete(self.db, context, {
                "complete": complete, "completion_reason": "PAGE_LIMIT" if complete else "EMPTY_LIST_UNVERIFIED",
                "pages_completed": 1})
        return context

    def add_backlog(self, token, payload=None):
        self.db.add(RawListing(token=token, raw_json=json.dumps(payload or fixture(), ensure_ascii=False),
                               is_processed=0))
        self.db.commit()

    def save_result(self, token, status="PROCESSED_OK", *, raw_state=1, valid=None, created_at=None):
        raw = self.db.get(RawListing, token)
        if raw is not None:
            raw.is_processed = raw_state
        values = {"token": token, "status": status,
                  "is_valid_ad": valid if valid is not None else int(status in ("PROCESSED_OK", "QUARANTINE"))}
        if created_at is not None:
            values["created_at"] = created_at
        self.db.merge(ProcessedListing(**values))
        self.db.commit()

    def row(self, context):
        with Session(self.engine) as reader:
            return reader.execute(select(runs).where(runs.c.run_id == context.run_id)).mappings().one()

    def statuses(self, context):
        with Session(self.engine) as reader:
            return dict(reader.execute(select(members.c.token, members.c.processing_status).where(
                members.c.run_id == context.run_id)).all())

    def finalize(self, context, metrics=None, **kw):
        return completion.finalize_run(self.db, context, metrics, **kw)

    def test_terminal_statuses_and_durable_success(self):
        names = ("PROCESSED_OK", "QUARANTINE", "INVALID_AD", "INVALID_TITLE_SPAM",
                 "INVALID_PRICE_RANGE", "INVALID_OLD_YEAR")
        context = self.start([(s, fixture()) for s in names])
        for status in names:
            self.save_result(status, status)
        outcome = self.finalize(context)
        self.assertEqual(outcome["run_status"], "SUCCESS")
        self.assertEqual(self.statuses(context), {s: s for s in names})
        row = self.row(context)
        self.assertEqual((row["processing_status"], row["evaluation_status"]), ("COMPLETE", "BLOCKED"))
        self.assertEqual(row["metrics"]["member_outcomes"]["finalized"], 6)
        self.assertIsNotNone(row["finished_at"])
        # A stale/repeated finalization must not rewrite a successful run.
        with self.assertRaises(tracking.OwnershipLost):
            self.finalize(context)

    def test_pending_failed_missing_inconsistent_and_stale_never_success(self):
        tokens = ("pending", "failed", "missing_raw", "missing_processed", "unknown",
                  "bad_flag", "stale_processed", "raw_mismatch", "null_state")
        context = self.start([(t, fixture()) for t in tokens])
        self.save_result("pending", raw_state=0)
        self.save_result("failed", raw_state=-1)
        self.db.execute(delete(RawListing).where(RawListing.token == "missing_raw"))
        self.db.execute(update(RawListing).where(RawListing.token == "missing_processed").values(is_processed=1))
        self.db.execute(update(RawListing).where(RawListing.token == "null_state").values(is_processed=None))
        self.db.commit()
        self.save_result("unknown", "SOMETHING_ELSE")
        self.save_result("bad_flag", "PROCESSED_OK", valid=0)
        self.save_result("stale_processed", created_at=datetime(2000, 1, 1, tzinfo=timezone.utc))
        self.save_result("raw_mismatch")
        self.db.execute(update(RawListing).where(RawListing.token == "raw_mismatch").values(
            crawled_at=datetime(2000, 1, 1, tzinfo=timezone.utc)))
        self.db.commit()
        outcome = self.finalize(context, queue_pending=0)
        self.assertEqual(outcome["run_status"], "PARTIAL")
        self.assertEqual(self.statuses(context), {
            "pending": "PENDING", "failed": "RAW_FAILED", "missing_raw": "MISSING_RAW",
            "missing_processed": "MISSING_PROCESSED", "unknown": "PROCESSED_STATE_UNKNOWN",
            "bad_flag": "PROCESSED_STATE_UNKNOWN", "stale_processed": "PROCESSED_IDENTITY_UNCONFIRMED",
            "raw_mismatch": "RAW_IDENTITY_MISMATCH", "null_state": "RAW_STATE_UNKNOWN"})
        self.assertEqual(self.row(context)["evaluation_status"], "BLOCKED")

    def test_empty_verified_cohort_and_backlog_are_distinct(self):
        context = self.start()
        self.add_backlog("old")
        outcome = self.finalize(context, completion.ProcessingMetrics(), queue_pending=1)
        self.assertEqual(outcome["run_status"], "SUCCESS")
        self.assertEqual(outcome["members"]["total"], 0)
        self.assertEqual(self.row(context)["metrics"]["queue_pending_at_exit"], 1)
        self.assertEqual(self.db.get(RawListing, "old").is_processed, 0)

    def test_invalid_or_partial_crawl_cannot_promote(self):
        context = self.start([("a", fixture())], complete=False)
        self.save_result("a")
        self.assertEqual(self.finalize(context)["run_status"], "PARTIAL")
        other = self.start([("b", fixture())], finish_crawl=False)
        tracking._invalidate_run(self.db, other)
        tracking.mark_crawl_complete(self.db, other, {"complete": True, "completion_reason": "PAGE_LIMIT"})
        self.save_result("b")
        self.assertEqual(self.finalize(other)["run_status"], "PARTIAL")
        self.assertEqual(self.row(other)["tracking_integrity"], "INVALID")

    def test_member_count_mismatch_blocks_success(self):
        context = self.start([("a", fixture())])
        self.save_result("a")
        self.db.execute(delete(members).where(members.c.run_id == context.run_id))
        self.db.commit()
        self.assertEqual(self.finalize(context)["run_status"], "PARTIAL")
        self.assertFalse(self.row(context)["metrics"]["verified_crawl"])
        self.assertEqual(self.row(context)["tracking_integrity"], "INVALID")
        with patch.dict(os.environ, FLAGS):
            with self.assertRaises(tracking.TrackingAbort):
                completion.recover_run(self.db, context.run_id, context.attempt_id,
                                       stopped_owner_confirmed=True)

    def test_processor_int_metrics_and_backlog_with_real_canonical_saves(self):
        context = self.start([
            ("ok", fixture()), ("invalid", fixture()), ("quarantine", fixture()),
            ("local", fixture(price="۱,۰۰۰ تومان"))])
        self.add_backlog("old", fixture(price="۱,۰۰۰ تومان"))
        from tasks import process_batch as processor
        metrics = completion.ProcessingMetrics()
        with patch.object(processor, "ai_client") as ai, patch.object(processor, "engine") as rules, patch.object(
                processor, "normalize_ai_output", return_value=("Yamaha", "Aerox 155")):
            rules.rule_engine_guess.return_value = ("Yamaha", "Aerox 155")
            ai.analyze_batch.side_effect = [None, SimpleNamespace(results=[
                ai_result("ok"), ai_result("ok"), ai_result("invalid", valid=False),
                ai_result("quarantine", confidence=.7), ai_result("unknown")])]
            first = processor.run_processing_cycle(self.db, metrics=metrics)
            second = processor.run_processing_cycle(self.db, metrics=metrics)
            self.assertEqual((first, second), (2, 3))
            self.assertIs(type(first), int)
            self.assertEqual(ai.analyze_batch.call_count, 2)
            self.assertIs(type(processor.run_processing_cycle(self.db)), int)
        self.assertEqual(self.finalize(context, metrics)["run_status"], "SUCCESS")
        data = self.row(context)["metrics"]["processing_attempt"]
        self.assertEqual((data["selected_attempts"], data["unique_selected"]), (8, 5))
        self.assertEqual((data["locally_rejected"], data["ai_submitted"], data["ai_returned"]), (2, 6, 5))
        self.assertEqual((data["ai_finalized"], data["processed_ok"], data["invalid"], data["quarantine"]), (3, 1, 3, 1))
        self.assertEqual((data["member_finalized"], data["backlog_finalized"], data["ai_empty_batches"]), (4, 1, 1))
        self.assertNotIn("old", self.statuses(context))
        self.assertEqual(data["extraction_health_attempts"].get("extraction_errors", 0), 0)
        self.assertEqual(self.db.get(ProcessedListing, "ok").price, 285000000)

    def test_collector_on_off_canonical_and_ai_payload_parity(self):
        from tasks import process_batch as processor
        snapshots, payloads = [], []
        for tracked in (False, True):
            token = "tracked-parity" if tracked else "legacy-parity"
            self.add_backlog(token)
            metrics = completion.ProcessingMetrics() if tracked else None
            with patch.object(processor, "ai_client") as ai, patch.object(processor, "engine") as rules, patch.object(
                    processor, "normalize_ai_output", return_value=("Yamaha", "Aerox 155")):
                rules.rule_engine_guess.return_value = ("Yamaha", "Aerox 155")
                ai.analyze_batch.return_value = SimpleNamespace(results=[ai_result(token)])
                result = (processor.run_processing_cycle(self.db, metrics=metrics) if tracked
                          else processor.run_processing_cycle(self.db))
                self.assertIs(type(result), int)
                self.assertEqual(result, 1)
                ai.analyze_batch.assert_called_once()
                payloads.append([{k: v for k, v in p.items() if k != "token"}
                                 for p in ai.analyze_batch.call_args.args[0]])
            saved = self.db.get(ProcessedListing, token)
            snapshots.append({c.name: getattr(saved, c.name) for c in ProcessedListing.__table__.columns
                              if c.name not in ("token", "created_at", "url")})
            self.assertEqual(self.db.get(RawListing, token).is_processed, 1)
        self.assertEqual(payloads[0], payloads[1])
        self.assertEqual(snapshots[0], snapshots[1])

    def test_ai_save_failure_remains_raw_failed(self):
        context = self.start([("a", fixture())])
        from tasks import process_batch as processor
        metrics = completion.ProcessingMetrics()
        with patch.object(processor, "ai_client") as ai, patch.object(processor, "engine") as rules, patch.object(
                processor, "normalize_ai_output", return_value=("Yamaha", "Aerox 155")), patch.object(
                self.db, "merge", side_effect=RuntimeError("test")):
            rules.rule_engine_guess.return_value = ("Yamaha", "Aerox 155")
            ai.analyze_batch.return_value = SimpleNamespace(results=[ai_result("a")])
            self.assertEqual(processor.run_processing_cycle(self.db, metrics=metrics), 0)
        self.assertEqual(self.db.get(RawListing, "a").is_processed, -1)
        self.assertIsNone(self.db.get(ProcessedListing, "a"))
        self.assertEqual(self.finalize(context, metrics, queue_pending=0)["run_status"], "PARTIAL")
        self.assertEqual(self.statuses(context), {"a": "RAW_FAILED"})
        data = self.row(context)["metrics"]["processing_attempt"]
        self.assertEqual((data["db_failed"], data["ai_finalized"]), (1, 0))

    def test_collector_failure_does_not_change_canonical_result(self):
        context = self.start([("local", fixture(price="۱,۰۰۰ تومان"))])
        from tasks import process_batch as processor
        metrics = completion.ProcessingMetrics()
        with patch.object(metrics, "record", side_effect=RuntimeError("test")), patch.object(
                processor, "ai_client") as ai:
            self.assertEqual(processor.run_processing_cycle(self.db, metrics=metrics), 1)
            ai.analyze_batch.assert_not_called()
        self.assertFalse(metrics.valid)
        self.assertEqual(self.db.get(RawListing, "local").is_processed, 1)
        self.assertEqual(self.finalize(context, metrics)["run_status"], "SUCCESS")
        self.assertFalse(self.row(context)["metrics"]["processing_attempt"]["available"])

    def test_local_save_failure_is_not_finalized(self):
        context = self.start([("local", fixture(price="۱,۰۰۰ تومان"))])
        from tasks import process_batch as processor
        metrics = completion.ProcessingMetrics()
        with patch.object(processor, "_save_rejected", side_effect=RuntimeError("test")), patch.object(
                processor, "ai_client") as ai:
            self.assertEqual(processor.run_processing_cycle(self.db, metrics=metrics), 0)
            ai.analyze_batch.assert_not_called()
        self.assertEqual(self.db.get(RawListing, "local").is_processed, 0)
        self.assertEqual(self.finalize(context, metrics)["run_status"], "PARTIAL")
        data = self.row(context)["metrics"]["processing_attempt"]
        self.assertEqual((data["db_failed"], data["locally_rejected"], data["unique_finalized"]), (1, 0, 0))

    def test_finalization_sidecar_write_failure_rolls_back_all_changes(self):
        context = self.start([("a", fixture()), ("b", fixture())])
        self.save_result("a")
        self.save_result("b", "QUARANTINE")
        def fail_run_update(conn, cursor, statement, params, ctx, many):
            if statement.lstrip().upper().startswith("UPDATE") and "worker_cycle_runs" in statement:
                raise RuntimeError("synthetic run update failure")
        event.listen(self.engine, "before_cursor_execute", fail_run_update)
        try:
            with self.assertRaises(tracking.CompletionUnconfirmed):
                self.finalize(context)
        finally:
            event.remove(self.engine, "before_cursor_execute", fail_run_update)
        self.assertEqual(self.statuses(context), {"a": "NOT_VERIFIED", "b": "NOT_VERIFIED"})
        self.assertEqual(self.row(context)["run_status"], "RUNNING")
        with patch.dict(os.environ, FLAGS):
            self.assertEqual(completion.recover_run(
                self.db, context.run_id, context.attempt_id, stopped_owner_confirmed=True
            )["run_status"], "SUCCESS")

    def test_processing_error_without_terminal_members_is_failed_stage(self):
        context = self.start([("a", fixture())])
        outcome = self.finalize(context, processing_error=True)
        self.assertEqual((outcome["run_status"], outcome["processing_status"]), ("PARTIAL", "FAILED"))
        self.assertEqual(self.row(context)["evaluation_status"], "BLOCKED")

    def test_processing_exception_does_not_create_success(self):
        context = self.start([("a", fixture())])
        self.save_result("a")
        self.assertEqual(self.finalize(context, processing_error=True)["run_status"], "PARTIAL")
        self.assertEqual(self.row(context)["error_code"], "PROCESSING_INTERRUPTED")

    def test_recovery_requires_stop_and_uses_same_cohort(self):
        context = self.start([("a", fixture()), ("b", fixture())])
        self.save_result("a")
        with patch.dict(os.environ, FLAGS):
            with self.assertRaises(tracking.TrackingAbort):
                completion.recover_run(self.db, context.run_id, context.attempt_id)
            with patch("tasks.process_batch.run_processing_cycle") as processor, patch(
                    "pipeline.DivarEnterpriseCrawler") as crawler:
                first = completion.recover_run(self.db, context.run_id, context.attempt_id,
                                               stopped_owner_confirmed=True)
                self.assertEqual(first["run_status"], "PARTIAL")
                self.assertNotEqual(first["attempt_id"], str(context.attempt_id))
                self.assertEqual(self.statuses(context), {"a": "PROCESSED_OK", "b": "PENDING"})
                with self.assertRaises(tracking.OwnershipLost):
                    self.finalize(context)
                with self.assertRaises(tracking.OwnershipLost):
                    completion.recover_run(self.db, context.run_id, context.attempt_id,
                                           stopped_owner_confirmed=True)
                # Simulate the original normal queue eventually saving b.
                self.save_result("b", "QUARANTINE")
                self.add_backlog("unrelated")
                second = completion.recover_run(self.db, context.run_id, first["attempt_id"],
                                                stopped_owner_confirmed=True)
                processor.assert_not_called()
                crawler.assert_not_called()
        self.assertEqual(second["run_status"], "SUCCESS")
        row = self.row(context)
        self.assertEqual(row["metrics"]["recovery"]["count"], 2)
        self.assertFalse(row["metrics"]["recovery"]["attempt_metrics_available"])
        self.assertEqual(row["evaluation_status"], "BLOCKED")
        self.assertEqual(self.statuses(context), {"a": "PROCESSED_OK", "b": "QUARANTINE"})
        self.assertEqual(self.db.get(RawListing, "unrelated").is_processed, 0)

    def test_recovery_orphan_and_interrupted_crawl_never_success(self):
        orphan = tracking.create_run(self.db)
        context = self.start([("a", fixture())], finish_crawl=False)
        self.save_result("a")
        with patch.dict(os.environ, FLAGS):
            first = completion.recover_run(self.db, orphan.run_id, orphan.attempt_id,
                                           stopped_owner_confirmed=True)
            second = completion.recover_run(self.db, context.run_id, context.attempt_id,
                                            stopped_owner_confirmed=True)
        self.assertEqual(first["run_status"], "FAILED")
        self.assertEqual(second["run_status"], "PARTIAL")
        for ctx in (orphan, context):
            row = self.row(ctx)
            self.assertEqual(row["tracking_integrity"], "INVALID")
            self.assertIsNone(row["crawl_finished_at"])
            self.assertEqual(row["evaluation_status"], "BLOCKED")

    def test_finalize_commit_unknown_no_second_write(self):
        context = self.start([("a", fixture())])
        self.save_result("a")
        commit = self.db.commit
        def ack_lost():
            commit()
            raise OSError("test")
        with patch.object(self.db, "commit", side_effect=ack_lost) as patched:
            with self.assertRaises(tracking.CompletionUnconfirmed):
                self.finalize(context)
            patched.assert_called_once()
        self.assertEqual(self.row(context)["run_status"], "SUCCESS")
        with patch.dict(os.environ, FLAGS):
            with self.assertRaises(tracking.TrackingAbort):
                completion.recover_run(self.db, context.run_id, context.attempt_id,
                                       stopped_owner_confirmed=True)

    def test_finalize_commit_rolled_back_requires_explicit_recovery(self):
        context = self.start([("a", fixture())])
        self.save_result("a")
        def lost_commit():
            self.db.rollback()
            raise OSError("test")
        with patch.object(self.db, "commit", side_effect=lost_commit) as patched:
            with self.assertRaises(tracking.CompletionUnconfirmed):
                self.finalize(context)
            patched.assert_called_once()
        self.assertEqual(self.row(context)["run_status"], "RUNNING")
        self.assertEqual(self.statuses(context), {"a": "NOT_VERIFIED"})
        with patch.dict(os.environ, FLAGS):
            result = completion.recover_run(self.db, context.run_id, context.attempt_id,
                                            stopped_owner_confirmed=True)
        self.assertEqual(result["run_status"], "SUCCESS")

    def test_gate_requires_confirmation_and_excludes_second_tracked_session(self):
        with patch.dict(os.environ, {"WORKER_SINGLE_PROCESSOR_CONFIRMED": "false"}):
            with self.assertRaises(tracking.TrackingAbort):
                with completion.processor_gate(self.db):
                    self.fail("unconfirmed gate opened")
        with patch.dict(os.environ, FLAGS), completion.processor_gate(self.db) as gate:
            gate.check()
            with Session(self.engine) as second:
                with self.assertRaisesRegex(tracking.TrackingAbort, "PROCESSOR_BUSY"):
                    with completion.processor_gate(second):
                        self.fail("second gate opened")
        with patch.dict(os.environ, FLAGS), completion.processor_gate(self.db) as gate:
            gate.check()

    def test_success_constraint_rejects_unverified_transition(self):
        context = tracking.create_run(self.db)
        with self.assertRaises(IntegrityError):
            self.db.execute(update(runs).where(runs.c.run_id == context.run_id).values(run_status="SUCCESS"))
            self.db.commit()
        self.db.rollback()

    def test_main_real_crawl_and_processor_synthetic_success(self):
        context = tracking.create_run(self.db)
        http = Mock()
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": "new"}}],
            "pagination": {"data": {"page": 2}},
        }
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = fixture()
        from tasks import process_batch as processor
        with patch.dict(os.environ, FLAGS), patch("core.config.TARGET_PAGE", 1), patch(
                "core.database.get_db", return_value=iter([self.db])), patch(
                "pipeline._00_crawler.get_crawler_session", return_value=http), patch(
                "pipeline._00_crawler.time.sleep"), patch("main.time.sleep"), patch.object(
                processor, "ai_client") as ai, patch.object(processor, "engine") as rules, patch.object(
                processor, "normalize_ai_output", return_value=("Yamaha", "Aerox 155")):
            rules.rule_engine_guess.return_value = ("Yamaha", "Aerox 155")
            ai.analyze_batch.return_value = SimpleNamespace(results=[ai_result("new")])
            main.job_crawl_and_process((context.run_id, context.attempt_id))
            ai.analyze_batch.assert_called_once()
        self.assertEqual((http.post.call_count, http.get.call_count), (1, 1))
        self.assertEqual(self.row(context)["run_status"], "SUCCESS")
        self.assertEqual(self.row(context)["evaluation_status"], "BLOCKED")
        self.assertEqual(self.statuses(context), {"new": "PROCESSED_OK"})
        self.assertEqual(self.db.get(RawListing, "new").is_processed, 1)
        self.assertEqual(self.db.get(ProcessedListing, "new").price, 285000000)

    def test_main_loses_attempt_between_batches_no_second_call(self):
        context = tracking.create_run(self.db)
        crawler = Mock()
        def fake_crawl(**kw):
            current = tracking.RunContext(context.run_id, context.attempt_id, None, "MANUAL")
            with patch("pipeline._00_crawler.get_crawler_session", return_value=Mock()):
                real = DivarEnterpriseCrawler(self.db, run_context=current)
                real.save_raw_batch([("a", fixture()), ("b", fixture())])
            return {"complete": True, "completion_reason": "PAGE_LIMIT"}
        crawler.run.side_effect = fake_crawl
        new_attempt = uuid4()
        def fake_process(db, batch_size, **kw):
            self.save_result("a")
            # Deliberately simulate an unauthorized attempt change while active.
            # Real recovery requires stopped-owner evidence and the gate.
            db.execute(update(runs).where(runs.c.run_id == context.run_id).values(attempt_id=new_attempt))
            db.commit()
            return 1
        with patch.dict(os.environ, FLAGS), patch("core.database.get_db", return_value=iter([self.db])), patch(
                "pipeline.DivarEnterpriseCrawler", return_value=crawler), patch(
                "tasks.process_batch.run_processing_cycle", side_effect=fake_process) as processor, patch("main.time.sleep"):
            with self.assertRaises(tracking.OwnershipLost):
                main.job_crawl_and_process((context.run_id, context.attempt_id))
        processor.assert_called_once()
        self.assertEqual(self.db.get(RawListing, "b").is_processed, 0)
        self.assertEqual(self.row(context)["attempt_id"], new_attempt)
        self.assertEqual(self.row(context)["run_status"], "RUNNING")

    def test_main_no_progress_and_busy_gate(self):
        self.add_backlog("old")
        context = tracking.create_run(self.db)
        crawler = Mock()
        crawler.run.return_value = {"complete": True, "completion_reason": "PAGE_LIMIT"}
        with patch.dict(os.environ, FLAGS), patch("core.database.get_db", return_value=iter([self.db])), patch(
                "pipeline.DivarEnterpriseCrawler", return_value=crawler), patch(
                "tasks.process_batch.run_processing_cycle", return_value=0) as processor, patch("main.time.sleep") as sleep:
            with completion.processor_gate(self.db):
                with self.assertRaisesRegex(tracking.TrackingAbort, "PROCESSOR_BUSY"):
                    main.job_crawl_and_process((context.run_id, context.attempt_id))
                processor.assert_not_called()
                crawler.run.assert_not_called()
            main.job_crawl_and_process((context.run_id, context.attempt_id))
        self.assertEqual(processor.call_count, 5)
        self.assertEqual([x.args for x in sleep.call_args_list], [(15,)] * 5)
        self.assertEqual(self.row(context)["run_status"], "SUCCESS")  # no members, only old backlog
        self.assertEqual(self.row(context)["metrics"]["queue_pending_at_exit"], 1)

    def test_main_no_progress_with_member_is_partial(self):
        context = tracking.create_run(self.db)
        crawler = Mock()
        def fake_crawl(**kw):
            # Real Raw + Member insert from the current attempt, no external HTTP.
            row = self.row(context)
            current = tracking.RunContext(context.run_id, context.attempt_id, None, "MANUAL")
            with patch("pipeline._00_crawler.get_crawler_session", return_value=Mock()):
                real = DivarEnterpriseCrawler(self.db, run_context=current)
                real.save_raw_batch([("member", fixture())])
            return {"complete": True, "completion_reason": "PAGE_LIMIT"}
        crawler.run.side_effect = fake_crawl
        with patch.dict(os.environ, FLAGS), patch("core.database.get_db", return_value=iter([self.db])), patch(
                "pipeline.DivarEnterpriseCrawler", return_value=crawler), patch(
                "tasks.process_batch.run_processing_cycle", return_value=0) as processor, patch("main.time.sleep"):
            main.job_crawl_and_process((context.run_id, context.attempt_id))
        self.assertEqual(processor.call_count, 5)
        self.assertEqual(self.row(context)["run_status"], "PARTIAL")
        self.assertEqual(self.statuses(context), {"member": "PENDING"})


class SQLiteCompletionTests(CompletionCases, unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine = create_engine("sqlite:///" + str(Path(directory.name) / "completion.sqlite3"),
                                    execution_options={"schema_translate_map": {"public": None}})
        @event.listens_for(self.engine, "connect")
        def foreign_keys(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")
        for model in (RawListing, ProcessedListing, CrawlerState):
            model.__table__.create(self.engine)
        operational_metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.db.close)


@unittest.skipUnless(PG_OPT_IN, "PostgreSQL not explicitly requested (--postgres)")
class PostgreSQLCompletionTests(CompletionCases, unittest.TestCase):
    def setUp(self):
        admin, url = _pg_admin(self)
        schema = "phase1a_" + uuid4().hex
        with admin.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA "{schema}"'))
        def drop_schema():
            with admin.begin() as conn:
                conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        self.addCleanup(drop_schema)
        self.engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"},
                                    execution_options={"schema_translate_map": {"public": schema}})
        self.addCleanup(self.engine.dispose)
        for model in (RawListing, ProcessedListing, CrawlerState):
            model.__table__.create(self.engine)
        # Actual SQL from both draft migrations, with schema names isolated.
        for migration in (MIGRATION, MIGRATION_1B):
            _apply_sql(self.engine, migration.read_text(encoding="utf-8").replace("public.", f'"{schema}".'))
        self.db = Session(self.engine)
        self.addCleanup(self.db.close)

    def test_schema_preflight_rejects_1a_only_constraint(self):
        completion.require_completion_schema(self.db)
        # Revert only this disposable test schema's constraint to its 1A form.
        with self.engine.begin() as conn:
            conn.execute(text("ALTER TABLE worker_cycle_runs DROP CONSTRAINT ck_worker_cycle_run_status"))
            conn.execute(text("ALTER TABLE worker_cycle_runs ADD CONSTRAINT ck_worker_cycle_run_status "
                              "CHECK (run_status IN ('RUNNING', 'PARTIAL', 'FAILED'))"))
        with self.assertRaisesRegex(tracking.TrackingAbort, "PHASE_1B_SCHEMA_NOT_CONFIRMED"):
            completion.require_completion_schema(self.db)

    def test_gate_lost_connection_cannot_continue(self):
        with patch.dict(os.environ, FLAGS), completion.processor_gate(self.db) as gate:
            gate.connection.invalidate()
            with self.assertRaises(tracking.TrackingAbort):
                gate.check()

    def test_two_recoveries_cannot_both_claim(self):
        context = self.start([("a", fixture())])
        self.save_result("a")
        barrier = Barrier(2)
        def attempt(_):
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                try:
                    completion.recover_run(db, context.run_id, context.attempt_id,
                                           stopped_owner_confirmed=True)
                    return True
                except tracking.TrackingAbort:
                    return False
        with patch.dict(os.environ, FLAGS), ThreadPoolExecutor(max_workers=2) as pool:
            result = list(pool.map(attempt, range(2)))
        self.assertEqual(sorted(result), [False, True])
        self.assertEqual(self.row(context)["run_status"], "SUCCESS")


class ConfigurationTests(unittest.TestCase):
    def test_missing_confirmation_or_tracking_prevents_spawn(self):
        for config in ({"WORKER_RUN_TRACKING_ENABLED": "true", "WORKER_SINGLE_PROCESSOR_CONFIRMED": "false"},
                       {"WORKER_RUN_TRACKING_ENABLED": "false", "WORKER_SINGLE_PROCESSOR_CONFIRMED": "true"}):
            with patch.dict(os.environ, dict(FLAGS, **config)), patch("main.subprocess.run") as spawn, patch(
                    "tasks.cycle_tracking.prepare_run") as register:
                main.run_scheduled_job("crawl_and_process")
                spawn.assert_not_called()
                register.assert_not_called()
                with self.assertRaises(SystemExit):
                    main.run_child_job("crawl_and_process")


if __name__ == "__main__":
    unittest.main()
