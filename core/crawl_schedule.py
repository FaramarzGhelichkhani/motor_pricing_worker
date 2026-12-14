"""Shared crawl schedule contract; no database or scientific imports."""
from datetime import timedelta
import os
from zoneinfo import ZoneInfo

SLOTS = ("09:00", "15:00", "20:30", "00:00")
SCHEDULE_VERSION = "tehran-crawl-v1:" + ",".join(SLOTS)
EIGHT_SLOTS = ("03:00", "06:00", "09:00", "12:00", "15:00", "18:00", "21:00", "00:00")
EIGHT_SCHEDULE_VERSION = "tehran-crawl-v2:" + ",".join(EIGHT_SLOTS)
SCHEDULES = {SCHEDULE_VERSION: SLOTS, EIGHT_SCHEDULE_VERSION: EIGHT_SLOTS}
TEHRAN = "Asia/Tehran"
JOB_NAME = "crawl_and_process"


def active_version():
    """Opt-in, read at execution time (dotenv is loaded after imports)."""
    return EIGHT_SCHEDULE_VERSION if os.getenv(
        "WORKER_CRAWL_EIGHT_SLOTS_ENABLED", "false").strip().lower() in ("1","true","yes") else SCHEDULE_VERSION


def slots_for(version):
    if version not in SCHEDULES:
        raise ValueError("Unexpected schedule version")
    return SCHEDULES[version]


def compatible_source_versions(version):
    slots_for(version)
    return (SCHEDULE_VERSION, EIGHT_SCHEDULE_VERSION) if version == EIGHT_SCHEDULE_VERSION else (version,)


def active_slots():
    return slots_for(active_version())


def operational_day(slot):
    if slot.tzinfo is None or slot.utcoffset() is None:
        raise ValueError("Scheduled slot must be timezone aware")
    local = slot.astimezone(ZoneInfo(TEHRAN))
    return local.date() - timedelta(days=1) if local.strftime("%H:%M") == "00:00" else local.date()


def validate_slot(slot, version=None):
    if slot.tzinfo is None or slot.utcoffset() is None:
        raise ValueError("Naive scheduled slot")
    local = slot.astimezone(ZoneInfo(TEHRAN))
    if local.strftime("%H:%M") not in slots_for(version or active_version()) or local.second or local.microsecond:
        raise ValueError("Unexpected scheduled slot")
    return slot
