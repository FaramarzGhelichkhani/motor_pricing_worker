"""Lightweight, serial scheduler; each job gets a fresh Python process."""
import os
import signal
import subprocess
import sys
import time

import schedule


def job_crawl_and_process():
    """وظیفه 1: کرال کردن و سپس پردازش آنی (ساعات 9,20، 15 و 00)"""
    from core.database import get_db
    from core.config import BATCH_SIZE, TARGET_PAGE
    from core.models import RawListing
    from pipeline import DivarEnterpriseCrawler
    from tasks.process_batch import run_processing_cycle

    print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] 🕷️ Starting Crawler Job...")
    
    db_gen = get_db()
    db = next(db_gen)
    
    try:
        # 1. اجرای کرالر
        print("start to crawl")
        crawler = DivarEnterpriseCrawler(db=db, target_pages=TARGET_PAGE)
        crawler.run(force_new_cycle=True)
        
        print("🧠 Crawler finished. Starting AI Processor immediately...")

        total_processed = 0
        consecutive_api_errors = 0 # شمارنده خطاهای متوالی API
        
        while True:
            pending_count = db.query(RawListing).filter(RawListing.is_processed == 0).count()
            if pending_count == 0:
                print("🏁 No more raw listings left. Processing queue is completely empty!")
                break
                
            print(f"⏳ Remaining raw listings to process: {pending_count}")
            
            processed_in_batch = run_processing_cycle(db, batch_size=BATCH_SIZE)
            
            if processed_in_batch == 0:
                # اگر آگهی در دیتابیس هست اما پردازشی انجام نشده، یعنی API ارور داده است
                consecutive_api_errors += 1
                print(f"⚠️ API Error or Empty Return (Attempt {consecutive_api_errors}/5). Retrying in 15s...")
                time.sleep(15)
                
                # اگر 5 بار پشت سر هم API ارور داد، کلا بیخیال شو تا شیفت بعدی
                if consecutive_api_errors >= 5:
                    print("🚨 Too many API errors. Aborting processing shift to save system limits.")
                    break
                continue # رفتن به ابتدای حلقه (تلاش مجدد)
                
            consecutive_api_errors = 0
            total_processed += processed_in_batch
            print(f"📦 Batch done. Total processed this shift: {total_processed}")
            
            time.sleep(5) # استراحت طبیعی برای جلوگیری از Rate Limit
    except Exception as e:
        print(f"🔥 Error in Crawl/Process Job: {e}")
    finally:
        db.close()


def enabled(name):
    return os.getenv(name, "true").strip().lower() in ("1", "true", "yes")


def run_child_job(name):
    # Imports happen only inside the child, never in the long-lived scheduler.
    if not enabled("WORKER_SCHEDULER_ENABLED"):
        raise SystemExit("Worker scheduler disabled; job execution refused.")
    if name == "crawl_and_process":
        job_crawl_and_process()
    elif name == "zero_prices":
        from tasks.zero_prices_task import sync_zero_prices_task
        sync_zero_prices_task()
    elif name == "factory_prices":
        from tasks.sync_factory_prices import sync_factory_prices
        sync_factory_prices()
    elif name == "dollar_price":
        from tasks.fetch_Dollar_price import sync_dollar_price_task
        sync_dollar_price_task()
    elif name == "update_main":
        from tasks.update_processed_listings import update_main
        update_main()
    else:
        raise SystemExit(f"Unknown Worker job: {name}")


def run_scheduled_job(name):
    if not enabled("WORKER_SCHEDULER_ENABLED"):
        return
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    env["MALLOC_ARENA_MAX"] = "2"
    if name == "estimator":
        if not enabled("ESTIMATOR_ENABLED"):
            return
        command = [sys.executable, "-u", "-m", "tasks.estimator_runner", "--publish"]
    else:
        command = [sys.executable, "-u", os.path.abspath(__file__), "--run-job", name]
    print(f"Starting isolated Worker job: {name}", flush=True)
    try:
        # Keep the original blocking/serial scheduling semantics.
        subprocess.run(command, check=True, env=env)
        print(f"Worker job exited successfully: {name}", flush=True)
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f"Worker job process failed: {name}: {exc}", flush=True)


def job_train_and_transfer():
    run_scheduled_job("estimator")


def register_jobs():
    for at in ("09:00", "15:00", "20:30", "00:00"):
        schedule.every().day.at(at).do(run_scheduled_job, "crawl_and_process")
    schedule.every().day.at("22:30").do(run_scheduled_job, "zero_prices")
    schedule.every().day.at("23:00").do(run_scheduled_job, "factory_prices")
    schedule.every().day.at("23:30").do(run_scheduled_job, "dollar_price")
    if enabled("ESTIMATOR_ENABLED"):
        schedule.every().day.at("03:00").do(job_train_and_transfer)
    schedule.every().day.at("06:00").do(run_scheduled_job, "update_main")


def stop_scheduler(signum, frame):
    raise SystemExit(0)


if __name__ == "__main__":
    # Preserve the old .env loading behavior without importing core.config.
    from dotenv import load_dotenv
    load_dotenv()

    if len(sys.argv) == 3 and sys.argv[1] == "--run-job":
        run_child_job(sys.argv[2])
        sys.exit(0)
    if len(sys.argv) != 1:
        raise SystemExit("Usage: main.py [--run-job NAME]")

    signal.signal(signal.SIGTERM, stop_scheduler)
    print("Initializing Motor Pricing Worker Daemon...", flush=True)
    print(f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    if not enabled("WORKER_SCHEDULER_ENABLED"):
        print("Worker scheduler disabled; no automatic jobs will run.", flush=True)
        while True:
            time.sleep(60)

    register_jobs()
    print("Scheduler is RUNNING. Waiting for next job...", flush=True)
    while True:
        schedule.run_pending()
        time.sleep(60)
