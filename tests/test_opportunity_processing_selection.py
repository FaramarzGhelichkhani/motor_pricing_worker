"""Synthetic selector tests. Run using the isolated project runner."""
import os
import unittest
from datetime import timedelta
from unittest.mock import Mock
if os.getenv('PHASE1A_ISOLATED_TEST') != '1':
    raise unittest.SkipTest('Use isolated runner')
from sqlalchemy import update
from core.models import RawListing
from tasks.processing_selection import pending_tokens, process_selected
import test_worker_processing_tracking as _base


class SelectionTests(unittest.TestCase):
    setUp = _base.SQLiteProcessingTests.setUp
    tearDown = _base.SQLiteProcessingTests.tearDown
    new_run = _base.SQLiteProcessingTests.new_run
    def test_new_run_selection_excludes_old_backlog(self):
        old = self.new_run(('old',))
        current = self.new_run(('fresh',))
        self.assertEqual(pending_tokens(self.db, run_id=current.run_id), ['fresh'])
        self.assertEqual(pending_tokens(self.db, run_id=old.run_id), ['old'])

    def test_poison_row_does_not_repeat_within_pass(self):
        ctx = self.new_run(('a', 'b', 'c'))
        calls = []
        def processor(db, **kw):
            calls.append(kw['tokens'])
            return 0
        result, seen = process_selected(self.db, processor, run_id=ctx.run_id,
            batch_size=1, max_batches=2)
        self.assertEqual(result, 0)
        self.assertEqual(len(seen), 2)
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0], calls[1])

    def test_no_budget_no_processor(self):
        ctx = self.new_run(('a',))
        processor = Mock()
        self.assertEqual(process_selected(self.db, processor, run_id=ctx.run_id,
                         batch_size=1, max_batches=0), (0, set()))
        processor.assert_not_called()
