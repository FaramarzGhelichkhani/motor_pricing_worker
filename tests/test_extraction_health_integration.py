"""Phase 2 integration; reuse the guarded disposable 1A/1B databases."""
import importlib
import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch
from uuid import uuid4

if os.getenv("PHASE1A_ISOLATED_TEST") != "1":
    raise unittest.SkipTest("Use python tests/run_phase1a_tests.py")

from sqlalchemy import insert, select, update, text
from core.models import RawListing, ProcessedListing
from core.operational_models import cycle_runs as runs
from tasks import cycle_tracking as tracking, processing_tracking as pt, extraction_health as h
from test_divar_extractor_regression import fixture
from test_extraction_health import sample
import test_worker_processing_tracking as base
import test_worker_run_tracking as db_cases
import main


class HealthIntegrationCases:
    new_run = base.ProcessingCases.new_run
    outcome = base.ProcessingCases.outcome
    read = base.ProcessingCases.read
    finish = base.ProcessingCases.finish

    def processor(self):
        with patch("pipeline.AICritic"):
            return importlib.import_module("tasks.process_batch")

    def test_health_on_off_preserves_http_raw_and_canonical_results(self):
        processor = self.processor()
        payload = fixture(price="توافقی", mileage="۰")
        results = []
        for enabled in (False, True):
            token = "on" if enabled else "off"
            ctx = tracking.create_run(self.db)
            http = Mock()
            http.post.return_value.status_code = 200
            http.post.return_value.json.return_value = {
                "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": token}}],
                "pagination": {"data": {"page": 2}}}
            http.get.return_value.status_code = 200
            http.get.return_value.json.return_value = payload
            with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true",
                            "WORKER_PROCESSING_TRACKING_ENABLED": "true",
                            "DIVAR_HEALTH_MONITORING_ENABLED": str(enabled).lower()}), patch(
                    "core.config.TARGET_PAGE", 1), patch("core.database.get_db", return_value=iter([self.db])), patch(
                    "pipeline._00_crawler.get_crawler_session", return_value=http), patch("main.time.sleep"), patch(
                    "pipeline._00_crawler.random.choice", return_value="fixture-agent"), patch.object(
                    processor, "ai_client") as ai:
                main.job_crawl_and_process((ctx.run_id, ctx.attempt_id))
                ai.analyze_batch.assert_not_called()
            row, outcomes = self.read(ctx)
            self.assertEqual(row["run_status"], "SUCCESS")
            self.assertEqual(outcomes, {token: "LOCAL_REJECTED"})
            raw = self.db.get(RawListing, token)
            processed = self.db.get(ProcessedListing, token)
            self.assertEqual(raw.raw_json, json.dumps(payload, ensure_ascii=False))
            self.assertEqual(raw.is_processed, 1)
            results.append((processed.status, processed.price, processed.mileage, processed.publish_date,
                            http.post.call_args, str(http.get.call_args).replace(f"/{token}", "/TOKEN")))
            self.db.rollback()
            if enabled:
                health = row["metrics"]["health"]
                self.assertEqual(health["members"]["unique_affected"]["price_source"], 0)
                self.assertEqual(health["members"]["unique_affected"]["default_date_signal"], 1)
                self.assertEqual(health["crawl"]["counts"]["list_calls"], 1)
                self.assertEqual(health["crawl"]["counts"]["detail_calls"], 1)
                self.assertEqual(set(health["stages"]), {"crawl", "processing"})
                self.assertEqual(health["assessment"]["severity"], "INSUFFICIENT_DATA")
                self.assertFalse(health["baseline_sample"]["eligible"])  # manual
            else:
                self.assertNotIn("health", row["metrics"])
            self.assertEqual((http.post.call_count, http.get.call_count), (1, 1))
        self.assertEqual(results[0], results[1])

    def test_critical_checkpoint_precedes_retry_and_failure_marker_is_durable(self):
        ctx = tracking.create_run(self.db)
        processor = self.processor()
        http = Mock()
        http.post.return_value.status_code = 200
        http.post.return_value.json.return_value = {"unexpected": []}
        trace = []
        with patch.dict(os.environ, {"WORKER_RUN_TRACKING_ENABLED": "true",
                        "WORKER_PROCESSING_TRACKING_ENABLED": "true", "DIVAR_HEALTH_MONITORING_ENABLED": "true"}), patch(
                "core.config.TARGET_PAGE", 1), patch("core.database.get_db", return_value=iter([self.db])), patch(
                "pipeline._00_crawler.get_crawler_session", return_value=http), patch(
                "main.time.sleep", side_effect=lambda n: trace.append(n)), patch(
                "builtins.print", side_effect=lambda *a, **k: trace.append(str(a[0]))), patch.object(
                processor, "run_processing_cycle") as process:
            with self.assertRaisesRegex(RuntimeError, "six page failures"):
                main.job_crawl_and_process((ctx.run_id, ctx.attempt_id))
            process.assert_not_called()
        checkpoints = [i for i, v in enumerate(trace) if isinstance(v, str) and v.startswith("HEALTH SHADOW:")]
        self.assertEqual(len(checkpoints), 1)
        self.assertLess(checkpoints[0], trace.index(120))
        self.assertEqual([x for x in trace if isinstance(x, int)], [30, 30, 120, 60, 60])
        self.assertEqual((http.post.call_count, http.get.call_count), (6, 0))
        row, _ = self.read(ctx)
        self.assertEqual(row["run_status"], "FAILED")
        health = row["metrics"]["health"]
        self.assertEqual(health["assessment"]["severity"], "CRITICAL")
        self.assertEqual(health["crawl"]["unique_list_schema_pages"], 1)
        self.assertEqual(health["crawl"]["counts"]["list_schema_attempts"], 6)
        self.assertIsNone(health["members"])

    def test_extraction_retry_dedup_without_reextract_or_ai(self):
        ctx = self.new_run(("broken",))
        self.db.execute(update(RawListing).where(RawListing.token == "broken").values(raw_json="{broken"))
        self.db.commit()
        processor = self.processor()
        metrics = pt.ProcessingMetrics()
        metrics.health_monitor = h.HealthMonitor()
        with patch.object(processor, "ai_client") as ai, patch.object(
                processor, "extract_raw_cleaned_features", wraps=processor.extract_raw_cleaned_features) as extract:
            for _ in range(2):
                self.assertEqual(processor.run_processing_cycle(self.db, metrics=metrics), 0)
            self.assertEqual(extract.call_count, 2)
            ai.analyze_batch.assert_not_called()
        self.finish(ctx, "NO_PROGRESS", metrics)
        row, outcomes = self.read(ctx)
        health = row["metrics"]["health"]
        self.assertEqual(outcomes, {"broken": "PENDING"})
        self.assertEqual(health["members"]["unique_affected"]["extraction_errors"], 1)
        self.assertEqual(health["members"]["affected_attempts"]["extraction_errors"], 2)
        self.assertEqual(health["members"]["unique_extracted"], 0)
        self.assertIsNone(health["assessment"]["rates"]["price_source"]["rate"])
        self.assertEqual(self.db.get(RawListing, "broken").raw_json, "{broken")

    def test_optional_baseline_sql_failure_and_sanitized_error(self):
        ctx = self.new_run(("member",))
        self.outcome("member")
        metrics = pt.ProcessingMetrics()
        metrics.health_monitor = h.HealthMonitor()
        metrics.health_monitor.record_extraction("member", {"missing": []}, {"publish_date": "1405-03-01"})
        def fail(db, *args):
            db.execute(text("SELECT * FROM phase2_missing_fixture_relation"))
        with patch.object(pt, "load_baseline", side_effect=fail), patch.object(pt, "_pending_queue_count", side_effect=fail):
            self.finish(ctx, metrics=metrics)
        row, outcomes = self.read(ctx)
        self.assertEqual((row["run_status"], outcomes["member"]), ("SUCCESS", "PROCESSED_OK"))
        health = row["metrics"]["health"]
        self.assertFalse(health["assessment"]["baseline_available"])
        self.assertEqual(sum(health["optional_read_errors"].values()), 2)
        self.assertNotIn("phase2_missing_fixture_relation", json.dumps(health))
        self.assertIsNone(row["metrics"]["processing"]["global_pending_at_finalization"])

    def test_monitor_failure_does_not_change_canonical_result(self):
        ctx = self.new_run(("local",))
        self.db.execute(update(RawListing).where(RawListing.token == "local").values(
            raw_json=json.dumps(fixture(price="۱,۰۰۰ تومان"), ensure_ascii=False)))
        self.db.commit()
        processor = self.processor()
        metrics = pt.ProcessingMetrics()
        metrics.health_monitor = h.HealthMonitor()
        with patch.object(metrics.health_monitor, "record_extraction", side_effect=RuntimeError("fixture")), patch.object(
                processor, "ai_client") as ai:
            self.assertEqual(processor.run_processing_cycle(self.db, metrics=metrics), 1)
            ai.analyze_batch.assert_not_called()
        self.finish(ctx, metrics=metrics)
        row, outcomes = self.read(ctx)
        self.assertEqual((row["run_status"], outcomes["local"]), ("SUCCESS", "LOCAL_REJECTED"))
        self.assertFalse(row["metrics"]["health"]["collection_complete"])
        self.assertFalse(row["metrics"]["health"]["baseline_sample"]["eligible"])

    def test_report_failure_with_corrupt_prior_health_commits(self):
        for i, bad in enumerate(({"assessment": 1}, {"assessment": {"reason_codes": 1}},
                                 {"assessment": {"severity": "CRITICAL", "reason_codes": None}})):
            token = f"member-{i}"
            ctx = self.new_run((token,))
            self.outcome(token)
            row, _ = self.read(ctx)
            self.db.execute(update(runs).where(runs.c.run_id == ctx.run_id).values(
                metrics=dict(row["metrics"], health=bad)))
            self.db.commit()
            metrics = pt.ProcessingMetrics()
            metrics.health_monitor = h.HealthMonitor()
            with patch.object(metrics.health_monitor, "report", side_effect=ValueError("fixture")):
                self.finish(ctx, metrics=metrics)
            row, outcomes = self.read(ctx)
            self.assertEqual((row["run_status"], outcomes[token]), ("SUCCESS", "PROCESSED_OK"))
            health = row["metrics"]["health"]
            self.assertFalse(health["collection_complete"])
            self.assertIsNone(health["baseline_sample"])
            self.assertIn("HEALTH_REPORT_UNAVAILABLE", health["assessment"]["reason_codes"])
            self.assertFalse(health["assessment"]["evaluation_authorized"])

    def test_baseline_query_excludes_late_manual_invalid_and_old_samples(self):
        now = datetime.now(timezone.utc)
        row = {"run_id": uuid4(), "job_name": "crawl_and_process", "schedule_version": "test-version",
               "started_at": now, "operational_day": now.date()}
        report = sample(40).report({str(i): "PROCESSED_OK" for i in range(40)}, None, natural=True)
        baseline_sample = report["baseline_sample"]
        health = {key: report[key] for key in ("version", "collection_complete", "cohort_evidence_valid", "baseline_sample")}
        def add(i, **overrides):
            start = now - timedelta(days=2, minutes=i)
            finish = start + timedelta(seconds=30)
            values = dict(run_id=uuid4(), attempt_id=uuid4(), job_name=row["job_name"],
                          schedule_version=row["schedule_version"], scheduled_slot=start,
                          operational_day=start.date(), trigger_type="SCHEDULED", tracking_integrity="VALID",
                          run_status="SUCCESS", crawl_status="COMPLETE", processing_status="COMPLETE",
                          evaluation_status="BLOCKED", started_at=start, crawl_finished_at=finish,
                          process_finished_at=finish, finished_at=finish,
                          metrics={"health": health})
            values.update(overrides)
            self.db.execute(insert(runs).values(**values))
        for i in range(5):
            add(i)
        add(6, trigger_type="MANUAL", scheduled_slot=None)
        add(7, finished_at=now+timedelta(seconds=30))
        add(8, operational_day=(now-timedelta(days=20)).date())
        add(9, schedule_version="wrong")
        add(10, run_status="PARTIAL", tracking_integrity="INVALID")
        add(11, metrics={"health": dict(health, baseline_sample=dict(baseline_sample, version="old"))})
        add(12, run_status="PARTIAL", crawl_status="PARTIAL",
            metrics={"health": health, "processing": {"member_scope_verified": True, "recovered": False}})
        # Old partial data and unverified scopes must not be retroactively admitted.
        add(13, run_status="PARTIAL", crawl_status="PARTIAL", metrics={"health": health})
        add(14, run_status="PARTIAL", crawl_status="PARTIAL",
            metrics={"health": health, "processing": {"member_scope_verified": False}})
        # Newer ineligible rows must not consume the valid sample limit.
        for i in range(32):
            add(-i-1, metrics={})
        add(-40, metrics={"health": dict(health, recovered=True, collection_complete=False)})
        add(-41, metrics={"health": dict(health, recovered=True)})
        add(-42, metrics={"health": dict(health, collection_complete=False)})
        add(-43, metrics={"health": dict(health, collection_complete="true")})
        add(-44, metrics={"health": dict(health, collection_complete=1)})
        add(-45, metrics={"health": health, "processing": {"recovered": True}})
        add(-46, metrics={"health": dict(health, cohort_evidence_valid=False)})
        add(-47, metrics={"health": dict(health, baseline_sample=dict(baseline_sample, eligible="true"))})
        add(-48, metrics={"health": dict(health, recovered=None)})
        add(-49, metrics={"health": dict(health, version="old")})
        # Structurally eligible but invalid counters: Python must skip these.
        bad = dict(baseline_sample, member=dict(baseline_sample["member"], unique_attempted=-1))
        for i in range(32):
            add(-100-i, metrics={"health": dict(health, baseline_sample=bad)})
        self.db.commit()
        result = h.load_baseline(self.db, row)
        self.assertEqual(result["runs"], 6)
        self.assertEqual(result["denominators"]["price_source"], 240)
        self.assertTrue(result["scan_complete"])
        self.db.rollback()
        for i in range(h.BASELINE_SCAN_LIMIT):
            add(-200-i, metrics={"health": dict(health, baseline_sample=bad)})
        self.db.commit()
        truncated = h.load_baseline(self.db, row)
        self.assertEqual(truncated["runs"], 0)
        self.assertFalse(truncated["scan_complete"])
        self.db.rollback()
        # More than the scan budget exists, but newest 32 valid samples suffice.
        for i in range(h.BASELINE_LIMIT + 1):
            add(-400-i)
        self.db.commit()
        capped = h.load_baseline(self.db, row)
        self.assertEqual(capped["runs"], h.BASELINE_LIMIT)
        self.assertTrue(capped["scan_complete"])
        self.db.rollback()

    def test_recovery_does_not_invent_health_or_baseline(self):
        ctx = self.new_run(("member",))
        self.outcome("member")
        row, _ = self.read(ctx)
        self.db.execute(update(runs).where(runs.c.run_id == ctx.run_id).values(
            metrics=dict(row["metrics"], health=h.HealthMonitor().crawl_report())))
        self.db.commit()
        pt.recover_stopped_run(self.db, ctx.run_id, ctx.attempt_id, stopped_owner_confirmed=True)
        row, outcomes = self.read(ctx)
        self.assertEqual(outcomes, {"member": "PROCESSED_OK"})
        health = row["metrics"]["health"]
        self.assertIsNone(health["members"])
        self.assertIsNone(health["baseline_sample"])
        self.assertTrue(health["recovered"])
        self.assertFalse(health["collection_complete"])


class SQLiteHealthIntegrationTests(HealthIntegrationCases, unittest.TestCase):
    def setUp(self):
        base.SQLiteProcessingTests.setUp(self)


@unittest.skipUnless(db_cases.PG_OPT_IN, "PostgreSQL not explicitly requested (--postgres)")
class PostgreSQLHealthIntegrationTests(HealthIntegrationCases, unittest.TestCase):
    def setUp(self):
        base.PostgreSQLProcessingTests.setUp(self)


class HealthConfigTests(unittest.TestCase):
    def test_health_flag_default_off(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(main.health_monitoring_enabled())
        with patch.dict(os.environ, {"DIVAR_HEALTH_MONITORING_ENABLED": "invalid"}):
            self.assertFalse(main.health_monitoring_enabled())
