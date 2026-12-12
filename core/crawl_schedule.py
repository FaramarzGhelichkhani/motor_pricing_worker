"""Shared crawl schedule contract; no database or scientific imports."""
from datetime import timedelta
from zoneinfo import ZoneInfo

SLOTS = ("09:00", "15:00", "20:30", "00:00")
SCHEDULE_VERSION = "tehran-crawl-v1:" + ",".join(SLOTS)
TEHRAN = "Asia/Tehran"
JOB_NAME = "crawl_and_process"


def operational_day(slot):
    if slot.tzinfo is None or slot.utcoffset() is None:
        raise ValueError("Scheduled slot must be timezone aware")
    local = slot.astimezone(ZoneInfo(TEHRAN))
    return local.date() - timedelta(days=1) if local.strftime("%H:%M") == "00:00" else local.date()


def validate_slot(slot):
    if slot.tzinfo is None or slot.utcoffset() is None:
        raise ValueError("Naive scheduled slot")
    local = slot.astimezone(ZoneInfo(TEHRAN))
    if local.strftime("%H:%M") not in SLOTS or local.second or local.microsecond:
        raise ValueError("Unexpected scheduled slot")
    return slot
