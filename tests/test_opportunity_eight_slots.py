"""Versioned schedule and report contracts (no scheduler or DB network)."""
from datetime import date, datetime, timedelta
from unittest import TestCase
from unittest.mock import patch
from core import crawl_schedule as s
from opportunities.notification_reports import expected_slots, slot_rows, daily_text


class EightSlotTests(TestCase):
    def test_flag_and_spacing(self):
        day = date(2026,12,15)
        with patch.dict('os.environ',{},clear=True):
            self.assertEqual(s.active_slots(),s.SLOTS)
            self.assertEqual(len(expected_slots(day)),4)
        with patch.dict('os.environ',{'WORKER_CRAWL_EIGHT_SLOTS_ENABLED':'true'},clear=True):
            self.assertEqual(s.active_slots(),s.EIGHT_SLOTS)
            slots = list(expected_slots(day).values())
            self.assertEqual(len(slots),8)
            self.assertTrue(all(b-a == timedelta(hours=3) for a,b in zip(slots,slots[1:])))
            self.assertEqual(s.operational_day(slots[-1]),day)
            self.assertEqual(slots[-1].date(),day+timedelta(days=1))
            for slot in slots:
                self.assertEqual(s.validate_slot(slot),slot)

    def test_legacy_validation_after_switch(self):
        day = date(2026,12,15)
        old = expected_slots(day,s.SCHEDULE_VERSION)['20:30']
        with patch.dict('os.environ',{'WORKER_CRAWL_EIGHT_SLOTS_ENABLED':'true'},clear=True):
            self.assertEqual(s.validate_slot(old,s.SCHEDULE_VERSION),old)
            with self.assertRaises(ValueError):
                s.validate_slot(old)
            self.assertIn(s.SCHEDULE_VERSION,s.compatible_source_versions(s.active_version()))
        self.assertNotIn(s.EIGHT_SCHEDULE_VERSION,s.compatible_source_versions(s.SCHEDULE_VERSION))

    def test_historical_and_new_daily_report(self):
        day = date(2026,12,15)
        def row(version,slot):
            return dict(trigger_type='SCHEDULED',schedule_version=version,operational_day=day,
                        scheduled_slot=expected_slots(day,version)[slot],run_status='SUCCESS',
                        finished_at=datetime.now().astimezone(),metrics={})
        with patch.dict('os.environ',{'WORKER_CRAWL_EIGHT_SLOTS_ENABLED':'true'},clear=True):
            legacy = '\n'.join(daily_text(day,[row(s.SCHEDULE_VERSION,'09:00')],[],shadow=True))
            self.assertEqual(legacy.count('MISSED'),3)
            new = '\n'.join(daily_text(day,[],[],shadow=True))
            self.assertEqual(new.count('MISSED'),8)
            self.assertIn('21:00',new)
            with self.assertRaisesRegex(ValueError,'MIXED_SCHEDULE_DAY'):
                slot_rows(day,[row(s.SCHEDULE_VERSION,'09:00'),row(s.EIGHT_SCHEDULE_VERSION,'12:00')])
