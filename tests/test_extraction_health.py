"""Pure Phase 2 diagnostics tests, no application import or network needed."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from tasks import extraction_health as h


def sample(n, missing=0):
    m = h.HealthMonitor()
    for i in range(n):
        m.record_extraction(str(i), {"missing": ["price_source"] if i < missing else []},
                            {"publish_date": "1405-03-01"})
    return m


def baseline():
    return h.build_baseline([sample(40).report({str(i): "PROCESSED_OK" for i in range(40)},
                                               None, natural=True)["baseline_sample"] for _ in range(5)])


class HealthTests(unittest.TestCase):
    def test_retry_dedup_and_backlog_isolation(self):
        m = h.HealthMonitor()
        for _ in range(3):
            m.record_extraction("new", {"missing": ["mileage", "mileage"]}, {"publish_date": "1405-02-23"})
        m.record_extraction("new", {}, None)
        m.record_extraction("old", {"missing": ["price_source"]}, {"publish_date": "1405-03-01"})
        r = m.report({"new": "PENDING"}, None)
        self.assertEqual(r["members"]["unique_attempted"], 1)
        self.assertEqual(r["members"]["extraction_attempts"], 4)
        self.assertEqual(r["members"]["unique_affected"]["mileage"], 1)
        self.assertEqual(r["members"]["affected_attempts"]["mileage"], 3)
        self.assertEqual(r["members"]["unique_affected"]["extraction_errors"], 1)
        self.assertEqual(r["observed_backlog"]["unique_affected"]["price_source"], 1)
        self.assertEqual(set(r["member_evidence"]), {"new"})
        self.assertEqual(r["member_evidence"]["new"]["last_signals"], ["extraction_errors", "schema_warnings"])
        self.assertEqual(r["member_evidence"]["new"]["outcome"], "PENDING")
        self.assertIn("default_date_signal", r["member_evidence"]["new"]["first_signals"])

    def test_zero_and_small_sample_not_normal(self):
        for n in (0, 1, 29):
            m = sample(n)
            result = m.report({str(i): "PROCESSED_OK" for i in range(n)}, baseline())
            self.assertEqual(result["assessment"]["severity"], "INSUFFICIENT_DATA")
        self.assertIsNone(sample(0).report({}, None)["assessment"]["rates"]["price_source"]["rate"])

    def test_shadow_severity_and_no_authorization(self):
        for missing, severity in ((0, "NORMAL"), (10, "WARNING"), (25, "CRITICAL")):
            r = sample(40, missing).report({str(i): "PROCESSED_OK" for i in range(40)}, baseline())
            self.assertEqual(r["assessment"]["severity"], severity)
            self.assertFalse(r["assessment"]["live_alert_authorized"])
            self.assertFalse(r["assessment"]["evaluation_authorized"])

    def test_baseline_excludes_incomplete_ineligible_and_bad_counts(self):
        valid = sample(40).report({str(i): "PROCESSED_OK" for i in range(40)}, None, natural=True)["baseline_sample"]
        bad = sample(40).report({str(i): "PROCESSED_OK" for i in range(40)}, None, natural=True)["baseline_sample"]
        bad["member"]["unique_affected"]["price_source"] = 41
        base = h.build_baseline([valid, bad, None, dict(valid, eligible=False), dict(valid, version="old")])
        self.assertEqual(base["runs"], 1)
        self.assertEqual(base["denominators"]["price_source"], 40)
        r = sample(40).report({str(i): "PROCESSED_OK" for i in range(40)}, base)
        self.assertEqual(r["assessment"]["severity"], "INSUFFICIENT_DATA")

    def test_baseline_uses_actual_extraction_even_when_other_members_pending(self):
        m = sample(40)
        outcomes = {str(i): "PROCESSED_OK" for i in range(40)}
        outcomes["unattempted"] = "PENDING"
        report = m.report(outcomes, None, natural=True)
        self.assertTrue(report["baseline_sample"]["eligible"])
        base = h.build_baseline([report["baseline_sample"]])
        self.assertEqual(base["runs"],1)
        self.assertEqual(base["denominators"]["price_source"],40)

    def test_baseline_counts_observed_extraction_failures_without_fake_field_denominator(self):
        m = sample(40)
        m.record_extraction("failed", {}, None)
        outcomes = {str(i): "PROCESSED_OK" for i in range(40)}
        outcomes["failed"] = outcomes["unattempted"] = "PENDING"
        report = m.report(outcomes, None, natural=True)
        self.assertTrue(report["baseline_sample"]["eligible"])
        base = h.build_baseline([report["baseline_sample"]])
        self.assertEqual(base["runs"],1)
        self.assertEqual(base["denominators"]["extraction_errors"],41)
        self.assertEqual(base["affected"]["extraction_errors"],1)
        self.assertEqual(base["denominators"]["price_source"],40)

    def test_terminal_summary_stdout_failure_does_not_raise(self):
        with patch("builtins.print", side_effect=BrokenPipeError):
            h.log_summary("test")

    def test_exact_warning_boundaries(self):
        samples = [sample(30, n).report({str(i): "PROCESSED_OK" for i in range(30)},
                   None, natural=True)["baseline_sample"] for n in (4, 4, 4, 4, 5)]
        base = h.build_baseline(samples)
        for missing, severity in ((28, "NORMAL"), (29, "WARNING"), (30, "WARNING")):
            with self.subTest(missing=missing):
                result = sample(100, missing).report({str(i): "PROCESSED_OK" for i in range(100)}, base)
                self.assertEqual(result["assessment"]["severity"], severity)
        base = h.build_baseline([sample(40, 6).report({str(i): "PROCESSED_OK" for i in range(40)},
                                 None, natural=True)["baseline_sample"] for _ in range(5)])
        for missing, severity in ((29, "NORMAL"), (30, "WARNING"), (31, "WARNING")):
            result = sample(100, missing).report({str(i): "PROCESSED_OK" for i in range(100)}, base)
            self.assertEqual(result["assessment"]["severity"], severity)

    def test_truncated_baseline_cannot_report_normal(self):
        base = dict(baseline(), scan_complete=False)
        assessment = sample(40).report({str(i): "PROCESSED_OK" for i in range(40)}, base)["assessment"]
        self.assertEqual(assessment["severity"], "INSUFFICIENT_DATA")
        self.assertIn("BASELINE_SCAN_LIMIT_REACHED", assessment["reason_codes"])
        self.assertFalse(assessment["baseline_scan_complete"])

    def test_unavailable_report_handles_malformed_storage(self):
        for prior in (None, 1, [], {"assessment": 1}, {"assessment": {"reason_codes": 1}},
                      {"assessment": {"severity": [], "reason_codes": {"bad": 1}}}):
            with self.subTest(prior=prior):
                report = h.unavailable_report(prior)
                self.assertFalse(report["collection_complete"])
                self.assertIsNone(report["baseline_sample"])
                self.assertEqual(report["assessment"]["reason_codes"], ["HEALTH_REPORT_UNAVAILABLE"])
                self.assertEqual(report["assessment"]["severity"], "INSUFFICIENT_DATA")
        report = h.unavailable_report({"assessment": {"severity": "CRITICAL",
            "reason_codes": ["PERSISTENT_LIST_SHAPE_SUSPECTED", "arbitrary text"]}})
        self.assertEqual(report["assessment"]["severity"], "CRITICAL")
        self.assertEqual(report["assessment"]["reason_codes"],
                         ["PERSISTENT_LIST_SHAPE_SUSPECTED", "HEALTH_REPORT_UNAVAILABLE"])
        self.assertFalse(report["assessment"]["evaluation_authorized"])

    def test_invalid_cohort_and_truncated_collection_not_normal(self):
        m = sample(40)
        outcomes = {str(i): "PROCESSED_OK" for i in range(40)}
        for kw in ({"collector_complete": False}, {"evidence_valid": False}):
            r = m.report(outcomes, baseline(), natural=True, **kw)
            self.assertEqual(r["assessment"]["severity"], "INSUFFICIENT_DATA")
            self.assertFalse(r["baseline_sample"]["eligible"])
        with patch.object(h, "MAX_TOKENS", 1):
            m = sample(2)
        self.assertTrue(m.incomplete)
        self.assertEqual(len(m.extraction), 1)

    def test_list_schema_persistent_checkpoint_and_recovery(self):
        m = h.HealthMonitor()
        for _ in range(3):
            m.list_attempt(1)
            m.list_payload(1, {"list_widgets": [None]})
        with patch("builtins.print") as log:
            m.checkpoint(1)
        log.assert_called_once()
        self.assertEqual(m.crawl_report()["assessment"]["severity"], "CRITICAL")
        m.list_payload(1, {"list_widgets": []})
        self.assertEqual(m.crawl_report()["assessment"]["severity"], "WARNING")
        self.assertEqual(m.crawl_summary()["unique_list_schema_pages"], 1)
        self.assertEqual(m.crawl_summary()["counts"]["list_schema_attempts"], 3)

    def test_http_and_schema_separate(self):
        m = h.HealthMonitor()
        for status in (429, 503):
            m.list_attempt(1)
            m.list_status(status)
            m.list_error(1, "http")
            m.detail_attempt("x")
            m.detail_status(status)
            m.detail_result("x", None, False)
        r = m.crawl_report()
        self.assertEqual(r["assessment"]["severity"], "INSUFFICIENT_DATA")
        self.assertEqual(r["crawl"]["unique_list_schema_pages"], 0)
        self.assertEqual(r["crawl"]["unique_detail_schema_tokens"], 0)
        self.assertEqual(r["crawl"]["unique_detail_tokens"], 1)
        self.assertEqual(r["crawl"]["counts"]["detail_calls"], 2)
        m.detail_result("x", {}, True)
        self.assertEqual(m.crawl_report()["assessment"]["severity"], "WARNING")

    def test_dates_and_missing_source_use_existing_diagnostics(self):
        m = h.HealthMonitor()
        m.record_extraction("negotiable", {"missing": []}, {"price": 0, "publish_date": "1405-02-23"})
        r = m.report({"negotiable": "LOCAL_REJECTED"}, None)
        self.assertEqual(r["members"]["unique_affected"]["price_source"], 0)
        self.assertEqual(r["members"]["unique_affected"]["default_date_signal"], 1)
        self.assertEqual(r["date_source"], "DEFAULT_EQUALITY_ONLY_NOT_SOURCE_PROOF")

    def test_timing_and_safe_optional_error(self):
        m = h.HealthMonitor()
        with patch.object(h, "_peak_rss_bytes", return_value=123):
            m.start_stage("crawl")
            m.end_stage("crawl")
        self.assertGreaterEqual(m.stages["crawl"]["wall_seconds"], 0)
        self.assertEqual(m.stages["crawl"]["process_peak_rss_bytes"], 123)
        m.note_optional_error("baseline", SimpleNamespace(orig=SimpleNamespace(pgcode="57014")))
        m.note_optional_error("queue", RuntimeError("secret text must not be persisted"))
        self.assertEqual(dict(m.optional_errors), {"baseline:STATEMENT_TIMEOUT_OR_CANCEL": 1, "queue:READ_ERROR": 1})
        h.observe(m, "record_extraction", "x", None, {})
        self.assertTrue(m.incomplete)


if __name__ == "__main__":
    unittest.main()
