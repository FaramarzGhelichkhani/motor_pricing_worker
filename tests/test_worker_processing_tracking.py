"""Phase 1B integration with temporary synthetic data, no real external calls.

Run via tests/run_phase1a_tests.py (includes 1A regression) or --postgres
with the same explicitly opted-in disposable PostgreSQL guard.
"""
import os
import importlib
import json
import runpy
import sys
import unittest
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

if os.getenv("PHASE1A_ISOLATED_TEST") != "1":
    raise unittest.SkipTest("Use python tests/run_phase1a_tests.py")

from sqlalchemy import select, update, insert, delete, event, text
from sqlalchemy.orm import Session
from sqlalchemy.exc import DBAPIError, IntegrityError
from core.models import RawListing, ProcessedListing
from core.operational_models import cycle_runs as runs, cycle_members as members
from tasks import cycle_tracking as tracking
from tasks import processing_tracking as pt
from test_divar_extractor_regression import fixture
import test_worker_run_tracking as base_tests
import main


class ProcessingCases:
    def new_run(self, tokens=(), *, complete=True, start=True):
        ctx = tracking.create_run(self.db)
        ctx = tracking.start_crawl(self.db, ctx.run_id, ctx.attempt_id)
        with patch("pipeline._00_crawler.get_crawler_session", return_value=Mock()):
            crawler = base_tests.DivarEnterpriseCrawler(self.db, target_pages=1, run_context=ctx)
            crawler.save_raw_batch([(token, fixture()) for token in tokens])
        tracking.mark_crawl_complete(self.db, ctx, {
            "complete": complete, "completion_reason": "PAGE_LIMIT" if complete else "EMPTY_LIST_UNVERIFIED"})
        if start:
            pt.start_processing(self.db, ctx)
        return ctx

    def outcome(self, token, status="PROCESSED_OK", valid=1, *, flag=1, older=False):
        stamp = self.db.get(RawListing, token).crawled_at
        self.db.execute(update(RawListing).where(RawListing.token == token).values(is_processed=flag))
        self.db.add(ProcessedListing(token=token, status=status, is_valid_ad=valid,
                                    created_at=stamp - timedelta(days=1) if older else stamp))
        self.db.commit()

    def read(self, ctx):
        with Session(self.engine) as reader:
            run = reader.execute(select(runs).where(runs.c.run_id == ctx.run_id)).mappings().one()
            outcomes = dict(reader.execute(select(members.c.token, members.c.processing_status)
                            .where(members.c.run_id == ctx.run_id)).all())
        return run, outcomes

    def finish(self, ctx, reason="QUEUE_EMPTY", metrics=None):
        return pt.finalize_run(self.db, ctx, metrics or pt.ProcessingMetrics(), reason)

    def test_all_terminal_statuses_and_no_canonical_writes(self):
        ctx = self.new_run(("ok", "quarantine", "invalid", "local"))
        for token, status, valid in (
                ("ok", "PROCESSED_OK", 1), ("quarantine", "QUARANTINE", 1),
                ("invalid", "INVALID_AD", 0), ("local", "INVALID_PRICE_RANGE", 0)):
            self.outcome(token, status, valid)
        statements = []
        def capture(conn, cursor, statement, params, context, executemany):
            statements.append(statement)
        event.listen(self.engine, "before_cursor_execute", capture)
        try:
            self.finish(ctx)
        finally:
            event.remove(self.engine, "before_cursor_execute", capture)
        run, outcomes = self.read(ctx)
        self.assertEqual(run["run_status"], "SUCCESS")
        self.assertEqual(run["processing_status"], "COMPLETE")
        self.assertEqual(run["evaluation_status"], "BLOCKED")
        self.assertIsNotNone(run["process_finished_at"])
        self.assertEqual(outcomes, {"ok": "PROCESSED_OK", "quarantine": "QUARANTINE",
                                   "invalid": "INVALID_AD", "local": "LOCAL_REJECTED"})
        self.assertFalse(any(s.lstrip().upper().startswith(("UPDATE RAW_LISTINGS", "UPDATE PROCESSED_LISTINGS",
                         "INSERT INTO RAW_LISTINGS", "INSERT INTO PROCESSED_LISTINGS",
                         "DELETE FROM RAW_LISTINGS", "DELETE FROM PROCESSED_LISTINGS"))
                         for s in statements))
        self.assertEqual(run["metrics"]["processing"]["member_finalized"], 4)
        self.assertEqual(run["metrics"]["processing"]["local_rejection_reasons"],
                         {"INVALID_PRICE_RANGE": 1})

    def test_pending_and_failed_member_are_not_success_even_if_processor_counts_progress(self):
        ctx = self.new_run(("pending", "failed", "ok"))
        self.db.execute(update(RawListing).where(RawListing.token == "failed").values(is_processed=-1))
        self.db.commit()
        self.outcome("ok")
        metrics = pt.ProcessingMetrics()
        metrics.returned_finalized = 99
        self.finish(ctx, "NO_PROGRESS", metrics)
        run, outcomes = self.read(ctx)
        self.assertEqual(run["run_status"], "PARTIAL")
        self.assertEqual(outcomes, {"pending": "PENDING", "failed": "DB_FAILED", "ok": "PROCESSED_OK"})
        self.assertEqual(run["metrics"]["processing"]["member_finalized"], 1)

    def test_inconsistent_rows_and_missing_raw_never_succeed(self):
        ctx = self.new_run(("orphan", "unknown", "badflag", "mismatch", "old", "missing", "replaced"))
        self.db.execute(update(RawListing).where(RawListing.token == "orphan").values(is_processed=1))
        self.db.commit()
        self.outcome("unknown", "UNEXPECTED")
        self.outcome("badflag", flag=None)
        self.outcome("mismatch", "INVALID_AD", 1)
        self.outcome("old", older=True)
        self.db.delete(self.db.get(RawListing, "missing"))
        self.db.commit()
        self.outcome("replaced")
        self.db.execute(update(RawListing).where(RawListing.token == "replaced").values(
            crawled_at=datetime(2000, 1, 1, tzinfo=timezone.utc)))
        self.db.commit()
        self.finish(ctx)
        run, outcomes = self.read(ctx)
        self.assertEqual(run["run_status"], "PARTIAL")
        self.assertEqual(set(outcomes.values()), {"INCONSISTENT"})

    def test_count_mismatch_blocks_success(self):
        ctx = self.new_run(("x",))
        self.outcome("x")
        row, _ = self.read(ctx)
        altered = dict(row["metrics"], inserted_tokens=2)
        self.db.execute(update(runs).where(runs.c.run_id == ctx.run_id).values(metrics=altered))
        self.db.commit()
        self.finish(ctx)
        run, _ = self.read(ctx)
        self.assertEqual(run["run_status"], "PARTIAL")
        self.assertFalse(run["metrics"]["processing"]["crawl_evidence_valid"])
        self.assertFalse(run["metrics"]["processing"]["member_scope_verified"])
        self.assertEqual(run["processing_status"], "UNVERIFIED")
        self.assertEqual(run["error_code"], "MEMBER_COUNT_UNVERIFIED")

    def test_deleted_membership_cannot_be_vacuously_complete(self):
        ctx = self.new_run(("lost-member",))
        self.outcome("lost-member")
        self.db.execute(delete(members).where(members.c.run_id == ctx.run_id))
        self.db.commit()
        self.finish(ctx)
        run, outcomes = self.read(ctx)
        self.assertEqual(outcomes, {})
        self.assertEqual(run["run_status"], "PARTIAL")
        self.assertEqual(run["processing_status"], "UNVERIFIED")
        self.assertEqual(run["evaluation_status"], "BLOCKED")
        summary = run["metrics"]["processing"]
        self.assertEqual((summary["expected_member_count"], summary["member_count"]), (1, 0))
        self.assertFalse(summary["member_count_verified"])

    def test_missing_or_noninteger_expected_count_is_unverified(self):
        for i, bad in enumerate((None, True, 1.0, "1")):
            ctx = self.new_run((f"bad-count-{i}",))
            self.outcome(f"bad-count-{i}")
            row, _ = self.read(ctx)
            altered = dict(row["metrics"], inserted_tokens=bad)
            self.db.execute(update(runs).where(runs.c.run_id == ctx.run_id).values(metrics=altered))
            self.db.commit()
            self.finish(ctx)
            run, _ = self.read(ctx)
            self.assertEqual(run["processing_status"], "UNVERIFIED")
            self.assertEqual(run["run_status"], "PARTIAL")

    def test_partial_crawl_cannot_promote_even_with_all_members_final(self):
        from core.operational_models import verified_member_scope
        from tasks.extraction_health import HealthMonitor
        ctx = self.new_run(("x",), complete=False)
        self.outcome("x")
        metrics = pt.ProcessingMetrics()
        metrics.health_monitor = HealthMonitor()
        metrics.health_monitor.record_extraction("x", {"missing": []}, {"publish_date": "1405-06-01"})
        self.finish(ctx, metrics=metrics)
        run, _ = self.read(ctx)
        self.assertEqual(run["run_status"], "PARTIAL")
        self.assertEqual(run["processing_status"], "COMPLETE")
        self.assertEqual(run["evaluation_status"], "BLOCKED")
        self.assertFalse(run["metrics"]["processing"]["crawl_evidence_valid"])
        self.assertTrue(run["metrics"]["processing"]["member_scope_verified"])
        self.assertTrue(run["metrics"]["health"]["cohort_evidence_valid"])
        self.assertTrue(verified_member_scope(run))

    def test_empty_verified_cohort_is_success(self):
        ctx = self.new_run()
        self.finish(ctx)
        run, outcomes = self.read(ctx)
        self.assertEqual(run["run_status"], "SUCCESS")
        self.assertEqual(outcomes, {})

    def test_backlog_separate_and_retry_counts_deduplicated(self):
        previous = self.new_run(("backlog",), complete=False)
        self.finish(previous, "NO_PROGRESS")
        ctx = self.new_run(("new",))
        self.db.add(RawListing(token="old-pending", raw_json="{}", is_processed=0))
        self.db.commit()
        self.outcome("backlog")
        self.outcome("new")
        metrics = pt.ProcessingMetrics()
        metrics.note("selected", ("backlog", "new", "old-pending"))
        metrics.note("selected", ("old-pending",))
        metrics.note("ai_finalized", ("new", "backlog"))
        self.finish(ctx, "NO_PROGRESS", metrics)
        run, outcomes = self.read(ctx)
        self.assertEqual(run["run_status"], "SUCCESS")
        self.assertEqual(outcomes, {"new": "PROCESSED_OK"})
        summary = run["metrics"]["processing"]
        self.assertEqual(summary["attempt_metrics"]["attempts"]["selected"], 4)
        self.assertEqual(summary["attempt_metrics"]["unique"]["selected"], 3)
        self.assertEqual(summary["attempt_metrics"]["backlog_selected"], 2)
        self.assertEqual(summary["backlog_finalized"], 1)
        self.assertEqual(summary["backlog_outcomes"]["PENDING"], 1)
        self.assertEqual(summary["backlog_scope"], "OBSERVED_SELECTED_TOKENS_ONLY")
        self.assertTrue(summary["backlog_snapshot_available"])
        self.assertEqual(summary["global_pending_at_finalization"], 1)
        self.assertFalse(summary["global_queue_empty_at_finalization"])
        old_run, old_outcomes = self.read(previous)
        self.assertEqual(old_run["run_status"], "PARTIAL")
        self.assertEqual(old_outcomes, {"backlog": "PENDING"})

    def test_optional_backlog_sql_failure_does_not_abort_member_finalization(self):
        ctx = self.new_run(("member",))
        self.outcome("member")
        self.db.add(RawListing(token="old-pending", raw_json="{}", is_processed=0))
        self.db.commit()
        metrics = pt.ProcessingMetrics()
        metrics.note("selected", ("member", "old-pending"))
        def broken_read(db, tokens):
            # Real SQL failure inside the optional savepoint; PostgreSQL
            # aborts that subtransaction until rollback to the savepoint.
            db.execute(text("SELECT * FROM phase1b_missing_fixture_relation"))
        with patch.object(pt, "_backlog_snapshot", side_effect=broken_read):
            self.finish(ctx, metrics=metrics)
        run, outcomes = self.read(ctx)
        self.assertEqual((run["run_status"], run["processing_status"]), ("SUCCESS", "COMPLETE"))
        self.assertEqual(outcomes, {"member": "PROCESSED_OK"})
        summary = run["metrics"]["processing"]
        self.assertFalse(summary["backlog_snapshot_available"])
        self.assertIsNone(summary["backlog_outcomes"])
        self.assertIsNone(summary["backlog_finalized"])
        self.assertEqual(summary["global_pending_at_finalization"], 1)

    def test_invalidated_connection_is_not_treated_as_optional_read_failure(self):
        ctx = self.new_run(("member",))
        self.outcome("member")
        metrics = pt.ProcessingMetrics()
        metrics.note("selected", ("member", "old"))
        # Synthetic driver failure classification; actual connection closure
        # and lost COMMIT response remain independent PostgreSQL checks.
        error = DBAPIError("synthetic read", {}, OSError("test"), connection_invalidated=True)
        with patch.object(pt, "_backlog_snapshot", side_effect=error):
            with self.assertRaises(tracking.CompletionUnconfirmed):
                self.finish(ctx, metrics=metrics)
        run, outcomes = self.read(ctx)
        self.assertEqual((run["run_status"], run["processing_status"]), ("RUNNING", "RUNNING"))
        self.assertEqual(outcomes, {"member": "NOT_VERIFIED"})
        self.assertEqual(self.db.get(RawListing, "member").is_processed, 1)

    def test_global_queue_failure_is_optional_and_not_reported_as_empty(self):
        ctx = self.new_run(("member",))
        self.outcome("member")
        def broken_read(db):
            db.execute(text("SELECT * FROM phase1b_missing_fixture_relation"))
        with patch.object(pt, "_pending_queue_count", side_effect=broken_read):
            self.finish(ctx)
        run, outcomes = self.read(ctx)
        self.assertEqual((run["run_status"], outcomes["member"]), ("SUCCESS", "PROCESSED_OK"))
        summary = run["metrics"]["processing"]
        self.assertIsNone(summary["global_pending_at_finalization"])
        self.assertIsNone(summary["global_queue_empty_at_finalization"])
        self.assertTrue(summary["backlog_snapshot_available"])

    def test_unobserved_pending_backlog_does_not_disappear_from_global_count(self):
        ctx = self.new_run(("member",))
        self.outcome("member")
        self.db.add(RawListing(token="unselected", raw_json="{}", is_processed=0))
        self.db.commit()
        metrics = pt.ProcessingMetrics()
        metrics.note("selected", ("member",))
        self.finish(ctx, "NO_PROGRESS", metrics)
        run, _ = self.read(ctx)
        summary = run["metrics"]["processing"]
        self.assertEqual(run["run_status"], "SUCCESS")
        self.assertEqual(summary["backlog_finalized"], 0)
        self.assertEqual(summary["backlog_outcomes"], {})
        self.assertEqual(summary["global_pending_at_finalization"], 1)
        self.assertFalse(summary["global_queue_empty_at_finalization"])

    def test_processor_exception_prevents_success_even_with_final_members(self):
        ctx = self.new_run(("ok",))
        self.outcome("ok")
        self.finish(ctx, "PROCESSOR_EXCEPTION")
        run, _ = self.read(ctx)
        self.assertEqual(run["run_status"], "PARTIAL")
        self.assertEqual(run["error_code"], "PROCESSOR_EXCEPTION")

    def test_start_and_finalize_reject_duplicate_attempt(self):
        ctx = self.new_run(("x",))
        with self.assertRaises(tracking.OwnershipLost):
            pt.start_processing(self.db, ctx)
        self.outcome("x")
        self.finish(ctx)
        with self.assertRaises(tracking.OwnershipLost):
            self.finish(ctx)
        with self.assertRaises(tracking.OwnershipLost):
            pt.verify_processing_attempt(self.db, ctx)

    def test_lost_ownership_cannot_finalize_or_enter_next_batch(self):
        ctx = self.new_run(("x",))
        self.db.execute(update(runs).where(runs.c.run_id == ctx.run_id).values(attempt_id=uuid4()))
        self.db.commit()
        with self.assertRaises(tracking.OwnershipLost):
            pt.verify_processing_attempt(self.db, ctx)
        with self.assertRaises(tracking.OwnershipLost):
            self.finish(ctx)
        run, outcomes = self.read(ctx)
        self.assertEqual(run["processing_status"], "RUNNING")
        self.assertEqual(outcomes["x"], "NOT_VERIFIED")

    def test_final_marker_and_member_update_atomic_on_failure(self):
        ctx = self.new_run(("x",))
        self.outcome("x")
        with patch.object(pt, "_change", side_effect=RuntimeError("test")):
            with self.assertRaises(tracking.CompletionUnconfirmed):
                self.finish(ctx)
        run, outcomes = self.read(ctx)
        self.assertEqual(run["processing_status"], "RUNNING")
        self.assertEqual(outcomes["x"], "NOT_VERIFIED")
        self.assertEqual(self.db.get(RawListing, "x").is_processed, 1)

    def test_recover_after_processing_commit_and_fence_old_attempt(self):
        ctx = self.new_run(("x",))
        self.outcome("x")
        with self.assertRaises(tracking.TrackingAbort):
            pt.recover_stopped_run(self.db, ctx.run_id, ctx.attempt_id)
        with patch("pipeline.DivarEnterpriseCrawler") as crawler, patch(
                "tasks.process_batch.run_processing_cycle") as processor:
            recovered = pt.recover_stopped_run(self.db, ctx.run_id, ctx.attempt_id, stopped_owner_confirmed=True)
            crawler.assert_not_called()
            processor.assert_not_called()
        self.assertEqual(recovered["run_status"], "SUCCESS")
        self.assertIsNone(recovered["attempt_metrics"])
        self.assertIsNone(recovered["backlog_finalized"])
        run, outcomes = self.read(ctx)
        self.assertNotEqual(run["attempt_id"], ctx.attempt_id)
        self.assertEqual(outcomes["x"], "PROCESSED_OK")
        self.assertEqual(run["evaluation_status"], "BLOCKED")
        with self.assertRaises(tracking.OwnershipLost):
            self.finish(ctx)
        with self.assertRaises(tracking.OwnershipLost):
            pt.recover_stopped_run(self.db, ctx.run_id, run["attempt_id"], stopped_owner_confirmed=True)

    def test_recover_pending_leaves_canonical_unchanged_and_partial_terminal(self):
        ctx = self.new_run(("x",))
        original = self.db.get(RawListing, "x").raw_json
        self.db.rollback()
        result = pt.recover_stopped_run(self.db, ctx.run_id, ctx.attempt_id, stopped_owner_confirmed=True)
        self.assertEqual(result["run_status"], "PARTIAL")
        row, outcomes = self.read(ctx)
        self.assertEqual(outcomes["x"], "PENDING")
        self.assertEqual(self.db.get(RawListing, "x").raw_json, original)
        self.assertEqual(self.db.get(RawListing, "x").is_processed, 0)
        self.db.rollback()
        with self.assertRaises(tracking.OwnershipLost):
            pt.recover_stopped_run(self.db, ctx.run_id, row["attempt_id"], stopped_owner_confirmed=True)

    def test_recover_orphan_and_interrupted_crawl(self):
        orphan = tracking.create_run(self.db)
        self.assertEqual(pt.recover_stopped_run(self.db, orphan.run_id, orphan.attempt_id,
                         stopped_owner_confirmed=True)["run_status"], "FAILED")
        ctx = tracking.create_run(self.db)
        ctx = tracking.start_crawl(self.db, ctx.run_id, ctx.attempt_id)
        with patch("pipeline._00_crawler.get_crawler_session", return_value=Mock()):
            crawler = base_tests.DivarEnterpriseCrawler(self.db, run_context=ctx)
            crawler.save_raw_batch([("x", fixture())])
        self.outcome("x")
        result = pt.recover_stopped_run(self.db, ctx.run_id, ctx.attempt_id, stopped_owner_confirmed=True)
        self.assertEqual(result["run_status"], "PARTIAL")
        run, outcomes = self.read(ctx)
        self.assertEqual(run["tracking_integrity"], "INVALID")
        self.assertEqual(run["processing_status"], "UNVERIFIED")
        self.assertEqual(outcomes["x"], "PROCESSED_OK")
        with self.assertRaises(tracking.OwnershipLost):
            pt.recover_stopped_run(self.db, ctx.run_id, run["attempt_id"], stopped_owner_confirmed=True)

    def test_final_commit_unknown_no_blind_retry(self):
        ctx = self.new_run(("x",))
        self.outcome("x")
        commit = self.db.commit
        def ack_lost():
            commit()
            raise OSError("synthetic commit ACK loss")
        with patch.object(self.db, "commit", side_effect=ack_lost):
            with self.assertRaises(tracking.CompletionUnconfirmed):
                self.finish(ctx)
        run, outcomes = self.read(ctx)
        self.assertEqual(run["run_status"], "SUCCESS")
        self.assertEqual(outcomes["x"], "PROCESSED_OK")
        with self.assertRaises(tracking.OwnershipLost):
            pt.recover_stopped_run(self.db, ctx.run_id, ctx.attempt_id, stopped_owner_confirmed=True)

    def test_optional_collector_real_processor_and_int_contract(self):
        ctx = self.new_run(("local", "good"))
        self.db.execute(update(RawListing).where(RawListing.token == "local").values(
            raw_json=json.dumps(fixture(price="۱,۰۰۰ تومان"), ensure_ascii=False)))
        self.db.commit()
        with patch("pipeline.AICritic"):
            processor = importlib.import_module("tasks.process_batch")
        fields = dict(token="good", corrected_brand="Yamaha", corrected_model="Aerox 155",
                      is_valid_ad=True, confidence_score=.99, is_system_guess_correct=True,
                      is_copy=False, seller_type="private", technical_score=4, is_real_price=True)
        for flag in ("clean accessories new_consumables first_owner white_doc full_docs incomplete_docs "
                     "insurance accident engine_issue installment swap urgent service new").split():
            fields["flag_" + flag] = False
        result = SimpleNamespace(**fields)
        metrics = pt.ProcessingMetrics()
        with patch.object(processor, "ai_client") as ai, patch.object(processor, "engine") as rules, patch.object(
                processor, "normalize_ai_output", return_value=("Yamaha", "Aerox 155")), patch("builtins.print") as log:
            rules.rule_engine_guess.return_value = ("Yamaha", "Aerox 155")
            ai.analyze_batch.return_value = None
            self.assertEqual(processor.run_processing_cycle(self.db, metrics=metrics), 1)
            ai.analyze_batch.return_value = SimpleNamespace(results=[result, result])
            returned = processor.run_processing_cycle(self.db, metrics=metrics)
            self.assertIs(type(returned), int)
            self.assertEqual(returned, 1)
            self.assertEqual(ai.analyze_batch.call_count, 2)
        output = " ".join(str(call) for call in log.call_args_list)
        self.assertIn("AI_missing=1", output)
        self.assertIn("AI_unmatched_or_duplicate=1", output)
        self.assertIn("'PROCESSED_OK': 1", output)
        self.assertIn("'INVALID_PRICE_RANGE': 1", output)
        self.finish(ctx, metrics=metrics)
        run, outcomes = self.read(ctx)
        self.assertEqual(outcomes, {"local": "LOCAL_REJECTED", "good": "PROCESSED_OK"})
        attempts = run["metrics"]["processing"]["attempt_metrics"]["attempts"]
        self.assertEqual(attempts["selected"], 3)
        self.assertEqual(attempts["local_finalized"], 1)
        self.assertEqual(attempts["ai_submitted"], 2)
        self.assertEqual(attempts["ai_returned"], 2)
        self.assertEqual(attempts["ai_finalized"], 1)

    def test_collector_failure_does_not_change_canonical_result(self):
        ctx = self.new_run(("local",))
        self.db.execute(update(RawListing).where(RawListing.token == "local").values(
            raw_json=json.dumps(fixture(price="۱,۰۰۰ تومان"), ensure_ascii=False)))
        self.db.commit()
        with patch("pipeline.AICritic"):
            processor = importlib.import_module("tasks.process_batch")
        metrics = pt.ProcessingMetrics()
        with patch.object(metrics, "note", side_effect=RuntimeError("test")), patch.object(processor, "ai_client") as ai:
            self.assertEqual(processor.run_processing_cycle(self.db, metrics=metrics), 1)
            ai.analyze_batch.assert_not_called()
        self.assertTrue(metrics.observation_failed)
        self.finish(ctx, metrics=metrics)
        run, outcomes = self.read(ctx)
        self.assertEqual(outcomes, {"local": "LOCAL_REJECTED"})
        self.assertEqual(run["run_status"], "SUCCESS")
        self.assertFalse(run["metrics"]["processing"]["attempt_metrics"]["collector_complete"])
        self.assertIsNone(run["metrics"]["processing"]["backlog_finalized"])

    def test_invalid_tracking_blocks_recovery_success(self):
        ctx = self.new_run(("x",), start=False)
        self.outcome("x")
        self.db.execute(update(runs).where(runs.c.run_id == ctx.run_id).values(tracking_integrity="INVALID"))
        self.db.commit()
        recovered = pt.recover_stopped_run(self.db, ctx.run_id, ctx.attempt_id, stopped_owner_confirmed=True)
        self.assertEqual(recovered["run_status"], "PARTIAL")
        run, _ = self.read(ctx)
        self.assertEqual(run["tracking_integrity"], "INVALID")
        self.assertEqual(run["evaluation_status"], "BLOCKED")

    def test_recover_after_finalization_rollback(self):
        ctx = self.new_run(("x",))
        self.outcome("x")
        def lost_ack():
            self.db.rollback()
            raise OSError("synthetic rollback before commit")
        with patch.object(self.db, "commit", side_effect=lost_ack):
            with self.assertRaises(tracking.CompletionUnconfirmed):
                self.finish(ctx)
        run, outcomes = self.read(ctx)
        self.assertEqual(run["processing_status"], "RUNNING")
        self.assertEqual(outcomes["x"], "NOT_VERIFIED")
        result = pt.recover_stopped_run(self.db, ctx.run_id, ctx.attempt_id, stopped_owner_confirmed=True)
        self.assertEqual(result["run_status"], "SUCCESS")

    def test_main_no_progress_with_real_members(self):
        ctx = tracking.create_run(self.db)
        http = Mock()
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": "x"}}],
            "pagination": {"data": {"page": 2}}}
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = fixture()
        with patch.dict(os.environ, {"WORKER_PROCESSING_TRACKING_ENABLED": "true", "WORKER_FRESH_FIRST_ENABLED": "true"}), patch(
                "core.config.TARGET_PAGE", 1), patch("core.database.get_db", return_value=iter([self.db])), patch(
                "pipeline._00_crawler.get_crawler_session", return_value=http), patch("main.time.sleep"), patch(
                "tasks.process_batch.run_processing_cycle", return_value=0) as processor:
            main.job_crawl_and_process((ctx.run_id, ctx.attempt_id))
        self.assertEqual(processor.call_count, 1)  # poison member is attempted once per bounded pass
        self.assertEqual((http.post.call_count, http.get.call_count), (1, 1))
        run, outcomes = self.read(ctx)
        self.assertEqual(run["run_status"], "PARTIAL")
        self.assertEqual(outcomes, {"x": "PENDING"})

    def test_main_fresh_first_is_opt_in_when_unset(self):
        ctx = tracking.create_run(self.db)
        http = Mock()
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": "x"}}],
            "pagination": {"data": {"page": 2}}}
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = fixture()
        with patch.dict(os.environ, {"WORKER_PROCESSING_TRACKING_ENABLED": "true"}), patch(
                "core.config.TARGET_PAGE", 1), patch("core.database.get_db", return_value=iter([self.db])), patch(
                "pipeline._00_crawler.get_crawler_session", return_value=http), patch("main.time.sleep"), patch(
                "tasks.process_batch.run_processing_cycle", return_value=0) as processor:
            os.environ.pop("WORKER_FRESH_FIRST_ENABLED", None)
            main.job_crawl_and_process((ctx.run_id, ctx.attempt_id))
        self.assertEqual(processor.call_count, 5)  # legacy bounded no-progress behavior
        run, outcomes = self.read(ctx)
        self.assertEqual(run["run_status"], "PARTIAL")
        self.assertEqual(outcomes, {"x": "PENDING"})

    def test_main_stale_processing_owner_stops_before_batch(self):
        ctx = tracking.create_run(self.db)
        http = Mock()
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": "x"}}],
            "pagination": {"data": {"page": 2}}}
        http.get.return_value.status_code = 200
        http.get.return_value.json.return_value = fixture()
        original = pt.verify_processing_attempt
        def fence(db, context):
            db.rollback()
            with Session(self.engine) as writer:
                writer.execute(update(runs).where(runs.c.run_id == ctx.run_id).values(attempt_id=uuid4()))
                writer.commit()
            original(db, context)
        with patch.dict(os.environ, {"WORKER_PROCESSING_TRACKING_ENABLED": "true"}), patch(
                "core.config.TARGET_PAGE", 1), patch("core.database.get_db", return_value=iter([self.db])), patch(
                "pipeline._00_crawler.get_crawler_session", return_value=http), patch("main.time.sleep"), patch(
                "tasks.process_batch.run_processing_cycle") as processor, patch.object(
                pt, "verify_processing_attempt", side_effect=fence):
            with self.assertRaises(tracking.OwnershipLost):
                main.job_crawl_and_process((ctx.run_id, ctx.attempt_id))
        processor.assert_not_called()
        run, outcomes = self.read(ctx)
        self.assertEqual(run["processing_status"], "RUNNING")
        self.assertEqual(outcomes, {"x": "NOT_VERIFIED"})

    def test_invalid_processing_status_constraints(self):
        ctx = self.new_run(("x",))
        for table, field in ((runs, "processing_status"), (members, "processing_status")):
            with self.assertRaises(IntegrityError):
                self.db.execute(update(table).where(table.c.run_id == ctx.run_id).values({field: "WRONG"}))
                self.db.commit()
            self.db.rollback()


class SQLiteProcessingTests(ProcessingCases, unittest.TestCase):
    def setUp(self):
        base_tests.SQLiteTrackingTests.setUp(self)
        ProcessedListing.__table__.create(self.engine)


@unittest.skipUnless(base_tests.PG_OPT_IN, "PostgreSQL not explicitly requested (--postgres)")
class PostgreSQLProcessingTests(ProcessingCases, unittest.TestCase):
    def setUp(self):
        base_tests.PostgreSQLTrackingTests.setUp(self)
        ProcessedListing.__table__.create(self.engine)

    def test_postgres_backlog_statement_timeout_savepoint(self):
        ctx = self.new_run(("member",))
        self.outcome("member")
        metrics = pt.ProcessingMetrics()
        metrics.note("selected", ("member", "backlog"))
        def timeout_read(db, tokens):
            db.execute(text("SET LOCAL statement_timeout = '50ms'"))
            db.execute(text("SELECT pg_sleep(0.2)"))
        with patch.object(pt, "_backlog_snapshot", side_effect=timeout_read):
            self.finish(ctx, metrics=metrics)
        run, outcomes = self.read(ctx)
        self.assertEqual((run["run_status"], run["processing_status"]), ("SUCCESS", "COMPLETE"))
        self.assertEqual(outcomes, {"member": "PROCESSED_OK"})
        self.assertIsNone(run["metrics"]["processing"]["backlog_outcomes"])
        self.assertFalse(run["metrics"]["processing"]["backlog_snapshot_available"])

    def test_two_processing_claims_same_run_only_one_succeeds(self):
        ctx = self.new_run(("x",), start=False)
        barrier = Barrier(2)
        def claim(_):
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                try:
                    pt.start_processing(db, ctx)
                    return True
                except tracking.OwnershipLost:
                    return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(claim, range(2))), [False, True])

    def test_two_stopped_owner_recoveries_only_one_succeeds(self):
        ctx = self.new_run(("x",))
        self.outcome("x")
        barrier = Barrier(2)
        def reconcile(_):
            with Session(self.engine) as db:
                barrier.wait(timeout=5)
                try:
                    pt.recover_stopped_run(db, ctx.run_id, ctx.attempt_id, stopped_owner_confirmed=True)
                    return True
                except tracking.OwnershipLost:
                    return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(reconcile, range(2))), [False, True])


class ProcessingConfigTests(unittest.TestCase):
    def test_entrypoint_reconcile_refuses_disabled_flags(self):
        # Execute the actual entry point in-process; no subprocess or database.
        with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "false",
                        "WORKER_PROCESSING_TRACKING_ENABLED": "false"}), patch.object(
                sys, "argv", ["main.py", "--reconcile-stopped-run", "fake", "fake", "--all-writers-stopped"]):
            with self.assertRaisesRegex(SystemExit, "Both tracking flags"):
                runpy.run_path(main.__file__, run_name="__main__")

    def test_entrypoint_reconcile_dispatches_exact_ids(self):
        db = Mock()
        context_manager = Mock()
        context_manager.__enter__ = Mock(return_value=db)
        context_manager.__exit__ = Mock(return_value=False)
        with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true",
                        "WORKER_PROCESSING_TRACKING_ENABLED": "true"}), patch.object(
                sys, "argv", ["main.py", "--reconcile-stopped-run", "run-fixture", "attempt-fixture",
                              "--all-writers-stopped"]), patch(
                "core.database.SessionLocal", return_value=context_manager), patch.object(
                pt, "recover_stopped_run", return_value={"run_status": "PARTIAL"}) as recover:
            with self.assertRaises(SystemExit) as result:
                runpy.run_path(main.__file__, run_name="__main__")
        self.assertEqual(result.exception.code, 0)
        recover.assert_called_once_with(db, "run-fixture", "attempt-fixture", stopped_owner_confirmed=True)

    def test_default_off_and_dependency_fail_closed(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(main.processing_tracking_enabled())
        with patch.dict(os.environ, {"WORKER_PROCESSING_TRACKING_ENABLED": "true",
                        "WORKER_RUN_TRACKING_ENABLED": "false", "WORKER_SCHEDULER_ENABLED": "true"}), patch(
                "main.subprocess.run") as spawn, patch("main.job_crawl_and_process") as crawl:
            main.run_scheduled_job("crawl_and_process")
            with self.assertRaises(SystemExit):
                main.run_child_job("crawl_and_process")
            spawn.assert_not_called()
            crawl.assert_not_called()
