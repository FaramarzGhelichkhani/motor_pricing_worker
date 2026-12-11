"""Regression tests for the standalone processor's queue logging."""
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch
import importlib


class ProcessLoggingTests(unittest.TestCase):
    def setUp(self):
        with patch("pipeline.AICritic"):
            self.module = importlib.import_module("process")
        self.db = Mock()

    def run_case(self, before, after, processed):
        self.db.query.return_value.filter.return_value.count.side_effect = [before, after]
        output = io.StringIO()
        with patch.object(self.module, "run_processing_cycle", return_value=processed) as cycle:
            with redirect_stdout(output):
                self.assertEqual(self.module.run_logged_cycle(self.db, 30), processed)
            cycle.assert_called_once_with(self.db, batch_size=30)
        self.assertEqual(self.db.rollback.call_count, 2)
        return output.getvalue()

    def test_pending_no_progress(self):
        log = self.run_case(1891, 1891, 0)
        self.assertIn("Pending listings: 1891 | Batch size: 30", log)
        self.assertIn("Remaining: 1891", log)
        self.assertIn("No processing progress", log)
        self.assertNotIn("Queue is empty", log)

    def test_empty_queue(self):
        log = self.run_case(0, 0, 0)
        self.assertIn("Queue is empty", log)
        self.assertNotIn("No processing progress", log)

    def test_partial_progress(self):
        log = self.run_case(1895, 1891, 4)
        self.assertIn("Finalized: 4 | Remaining: 1891", log)
        self.assertNotIn("No processing progress", log)
