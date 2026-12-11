"""SQLite integration tests; all network operations are mocked."""
import importlib
import io
from contextlib import redirect_stdout
from unittest.mock import call
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
from core.models import RawListing, ProcessedListing, CrawlerState
from pipeline._00_crawler import DivarEnterpriseCrawler
from test_divar_extractor_regression import fixture


class PipelineProgressTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        for model in (RawListing, ProcessedListing, CrawlerState):
            model.__table__.create(self.engine)
        self.db = Session(self.engine)
        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.db.close)

    def add_raw(self, token, raw, processed=0):
        self.db.add(RawListing(token=token, raw_json=json.dumps(raw, ensure_ascii=False),
                               is_processed=processed))
        self.db.commit()

    def processor(self):
        # Avoid creating a real Gemini client, including on the first import.
        with patch("pipeline.AICritic"):
            return importlib.import_module("tasks.process_batch")

    def test_all_rejections_are_progress_without_gemini(self):
        for i in range(7):
            self.add_raw(str(i), fixture(price="۱,۰۰۰ تومان"))
        processor = self.processor()
        with patch.object(processor, "ai_client") as ai:
            for _ in range(7):
                self.assertEqual(processor.run_processing_cycle(self.db, batch_size=1), 1)
            self.assertEqual(processor.run_processing_cycle(self.db, batch_size=1), 0)
            ai.analyze_batch.assert_not_called()
        self.assertEqual(self.db.query(RawListing).filter_by(is_processed=1).count(), 7)
        self.assertEqual(self.db.query(ProcessedListing).filter_by(status="INVALID_PRICE_RANGE").count(), 7)

    def test_mixed_batch_api_failure_keeps_valid_pending(self):
        self.add_raw("bad", fixture(price="۱,۰۰۰ تومان"))
        self.add_raw("good", fixture())
        processor = self.processor()
        with patch.object(processor, "ai_client") as ai, patch.object(processor, "engine") as rules:
            ai.analyze_batch.return_value = None
            rules.rule_engine_guess.return_value = ("Yamaha", "Aerox 155")
            self.assertEqual(processor.run_processing_cycle(self.db), 1)
            self.assertEqual(processor.run_processing_cycle(self.db), 0)
            self.assertEqual(ai.analyze_batch.call_count, 2)
        self.assertEqual(self.db.get(RawListing, "bad").is_processed, 1)
        self.assertEqual(self.db.get(RawListing, "good").is_processed, 0)
        self.assertIsNone(self.db.get(ProcessedListing, "good"))

    def test_real_db_save_from_mocked_ai_result(self):
        self.add_raw("good", fixture())
        processor = self.processor()
        fields = dict(token="good", corrected_brand="Yamaha", corrected_model="Aerox 155",
                      is_valid_ad=True, confidence_score=.99, is_system_guess_correct=True,
                      is_copy=False, seller_type="private", technical_score=4, is_real_price=True)
        for flag in ("clean accessories new_consumables first_owner white_doc full_docs incomplete_docs "
                     "insurance accident engine_issue installment swap urgent service new").split():
            fields["flag_" + flag] = False
        result = SimpleNamespace(**fields)
        with patch.object(processor, "ai_client") as ai, patch.object(processor, "engine") as rules, \
                patch.object(processor, "normalize_ai_output", return_value=("Yamaha", "Aerox 155")):
            rules.rule_engine_guess.return_value = ("Yamaha", "Aerox 155")
            ai.analyze_batch.return_value = SimpleNamespace(results=[result, result])
            self.assertEqual(processor.run_processing_cycle(self.db), 1)
        saved = self.db.get(ProcessedListing, "good")
        self.assertEqual((saved.price, saved.mileage, saved.status), (285000000, 10000, "PROCESSED_OK"))
        self.assertEqual(self.db.get(RawListing, "good").is_processed, 1)

    def test_crawler_page_deduplicates_and_preserves_existing(self):
        self.add_raw("existing", {"keep": True}, processed=1)
        http = Mock()
        tokens = ["existing", "new0", "new0", "new1", "new2", "new3", "new4", "new5"]
        http.post.return_value.json.return_value = {
            "list_widgets": [{"widget_type": "POST_ROW", "data": {"token": t}} for t in tokens],
            "pagination": {"data": {"page": 2}},
        }
        seen_queries = []
        @event.listens_for(self.engine, "before_cursor_execute")
        def observe(conn, cursor, statement, params, context, executemany):
            if statement.lstrip().upper().startswith("SELECT") and "raw_listings" in statement:
                seen_queries.append(statement)
        with patch("pipeline._00_crawler.get_crawler_session", return_value=http), \
                patch("pipeline._00_crawler.time.sleep"):
            crawler = DivarEnterpriseCrawler(self.db, target_pages=1)
            with patch.object(crawler, "fetch_raw_detail", return_value=fixture()) as detail, \
                    patch.object(crawler, "save_raw_batch", wraps=crawler.save_raw_batch) as save:
                # The crawler clears its list after commit, so count batch sizes during invocation.
                sizes = []
                real_save = crawler.save_raw_batch
                def observe_batch(rows):
                    sizes.append(len(rows))
                    return real_save(rows)
                with patch.object(crawler, "save_raw_batch", side_effect=observe_batch):
                    crawler.run(force_new_cycle=True)
                self.assertEqual(sizes, [5, 1])
                self.assertEqual(detail.call_count, 6)
            self.assertEqual(len(seen_queries), 1)
            self.assertEqual(crawler.save_raw_batch([("existing", {"keep": False})]), 0)
        row = self.db.get(RawListing, "existing")
        self.assertEqual((json.loads(row.raw_json), row.is_processed), ({"keep": True}, 1))
        self.assertEqual(self.db.query(RawListing).count(), 7)
        http.close.assert_called_once()

    def test_crawler_stops_after_six_list_failures(self):
        http = Mock()
        http.post.side_effect = RuntimeError("offline")
        with patch("pipeline._00_crawler.get_crawler_session", return_value=http), \
                patch("pipeline._00_crawler.time.sleep") as sleep:
            crawler = DivarEnterpriseCrawler(self.db, target_pages=1)
            with self.assertRaisesRegex(RuntimeError, "six page failures"):
                crawler.run(force_new_cycle=True)
        self.assertEqual(http.post.call_count, 6)
        self.assertEqual(sleep.call_args_list, [call(30), call(30), call(120), call(60), call(60)])
        http.close.assert_called_once()
        self.assertEqual(self.db.query(RawListing).count(), 0)


    def test_crawler_recovers_on_fourth_attempt(self):
        http = Mock()
        response = Mock()
        response.json.return_value = {"list_widgets": [], "pagination": {}}
        http.post.side_effect = [RuntimeError("offline")] * 3 + [response]
        with patch("pipeline._00_crawler.get_crawler_session", return_value=http), \
                patch("pipeline._00_crawler.time.sleep") as sleep:
            DivarEnterpriseCrawler(self.db, target_pages=1).run(force_new_cycle=True)
        self.assertEqual(http.post.call_count, 4)
        self.assertEqual(sleep.call_args_list, [call(30), call(30), call(120)])

    def test_crawler_logs_missing_list_schema(self):
        http = Mock()
        http.post.return_value.json.return_value = {"unexpected": []}
        output = io.StringIO()
        with patch("pipeline._00_crawler.get_crawler_session", return_value=http), \
                patch("pipeline._00_crawler.time.sleep"), redirect_stdout(output):
            with self.assertRaisesRegex(RuntimeError, "six page failures"):
                DivarEnterpriseCrawler(self.db, target_pages=1).run(force_new_cycle=True)
        self.assertEqual(http.post.call_count, 6)
        self.assertIn("DIVAR_LIST_SCHEMA_SUSPECTED", output.getvalue())

    def test_health_warning_and_batch_summary(self):
        self.add_raw("changed", {"share": {"title": "test"}, "unexpected": "secret-contact"})
        self.add_raw("bad_shape", ["not", "an", "object"])
        processor = self.processor()
        output = io.StringIO()
        with patch.object(processor, "ai_client") as ai, redirect_stdout(output):
            self.assertEqual(processor.run_processing_cycle(self.db), 1)
            ai.analyze_batch.assert_not_called()
        log = output.getvalue()
        self.assertIn("DIVAR_SCHEMA_SUSPECTED token=changed", log)
        self.assertIn("DIVAR_SCHEMA_SUSPECTED token=bad_shape", log)
        self.assertIn("extraction_errors=1", log)
        self.assertIn("price_source=1", log)
        self.assertIn("schema_warnings=2", log)
        self.assertNotIn("secret-contact", log)
        self.assertEqual(self.db.get(RawListing, "bad_shape").is_processed, 0)


if __name__ == "__main__":
    unittest.main()
