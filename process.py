import random
import time
from core.database import engine, Base, get_db
from core.models import RawListing
from tasks.process_batch import run_processing_cycle
from core.config import BATCH_SIZE


def init_system():
    print("🛠️ Creating PostgreSQL tables if they don't exist...")
    Base.metadata.create_all(bind=engine)


def pending_count(db):
    count = db.query(RawListing).filter(RawListing.is_processed == 0).count()
    db.rollback()  # Release the read transaction before network calls or sleep.
    return count


def run_logged_cycle(db, batch_size):
    before = pending_count(db)
    print(f"Pending listings: {before} | Batch size: {batch_size}", flush=True)
    started = time.monotonic()
    processed = run_processing_cycle(db, batch_size=batch_size)
    after = pending_count(db)
    print(f"Finalized: {processed} | Remaining: {after} | "
          f"Elapsed: {time.monotonic() - started:.2f}s", flush=True)
    if processed == 0:
        if after == 0:
            print("💤 Queue is empty. Waiting for new listings...", flush=True)
        else:
            print("⚠️ No processing progress; pending listings remain. "
                  "Retrying after a 10s pause...", flush=True)
    return processed


if __name__ == "__main__":
    init_system()
    print("🚀 Worker Started. Polling for new raw data...")
    db_gen = get_db()
    db = next(db_gen)
    while True:
        try:
            processed = run_logged_cycle(db, batch_size=BATCH_SIZE)
            if processed == 0:
                time.sleep(10)
            time.sleep(random.uniform(3.0, 5.0))
        except Exception as e:
            print(f"🔥 Critical Loop Error: {e}")
            db.rollback()
            time.sleep(10)
