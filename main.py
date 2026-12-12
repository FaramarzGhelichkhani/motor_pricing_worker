"""Lightweight, serial scheduler; each job gets a fresh Python process."""
import os
import signal
import subprocess
import sys
import time

import schedule
from core.crawl_schedule import SLOTS, TEHRAN


def job_crawl_and_process(tracking_ids=None):
    """وظیفه 1: کرال کردن و سپس پردازش آنی (ساعات 9,20، 15 و 00)"""
    from core.database import get_db
    from core.config import BATCH_SIZE, TARGET_PAGE
    from core.models import RawListing
    from pipeline import DivarEnterpriseCrawler
    from tasks.process_batch import run_processing_cycle

    print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] 🕷️ Starting Crawler Job...")
    
    db_gen = get_db()
    db = next(db_gen)
    
    context = None
    completion = None
    gate = None
    metrics = None
    processing_started = False
    try:
        if processing_completion_enabled():
            if tracking_ids is None or not processing_configuration_ready():
                raise SystemExit("Phase 1B requires enabled Run Tracking and single-processor confirmation")
            from tasks import processing_completion as completion
            pending_gate = completion.processor_gate(db)
            held_gate = pending_gate.__enter__()
            gate = pending_gate
            held_gate.check()
            completion.require_completion_schema(db)
            metrics = completion.ProcessingMetrics()
        # 1. اجرای کرالر
        print("start to crawl")
        if tracking_ids is not None:
            from tasks.cycle_tracking import (start_crawl, mark_crawl_complete, mark_crawl_failed,
                                              verify_processing_owner, TrackingAbort, OwnershipLost)
            context = start_crawl(db, *tracking_ids)
            crawler = None
            try:
                crawler = DivarEnterpriseCrawler(db=db, target_pages=TARGET_PAGE, run_context=context)
                result = crawler.run(force_new_cycle=True)
            except Exception as exc:
                if not isinstance(exc, OwnershipLost):
                    try:
                        # Tracking errors are sanitized codes; never persist external exception text.
                        code = str(exc) if isinstance(exc, TrackingAbort) else "CRAWL_NOT_COMPLETED"
                        observation = getattr(crawler, "observation", None)
                        mark_crawl_failed(db, context, observation.result() if observation else {}, error_code=code)
                    except Exception:
                        print("TRACKING: crawl failure marker unavailable", flush=True)
                raise
            # A failed/ambiguous completion marker cannot authorize processing.
            # Do not retry the crawl or overwrite a possibly committed marker.
            mark_crawl_complete(db, context, result)
            verify_processing_owner(db, context)
        else:
            crawler = DivarEnterpriseCrawler(db=db, target_pages=TARGET_PAGE)
            crawler.run(force_new_cycle=True)
        
        print("🧠 Crawler finished. Starting AI Processor immediately...")

        processing_started = True
        total_processed = 0
        consecutive_no_progress = 0 # Batches without finalized listings
        
        while True:
            pending_count = db.query(RawListing).filter(RawListing.is_processed == 0).count()
            if pending_count == 0:
                print("🏁 No more raw listings left. Processing queue is completely empty!")
                break
                
            print(f"⏳ Remaining raw listings to process: {pending_count}")
            
            if context is not None:
                verify_processing_owner(db, context)
            if completion is not None:
                held_gate.check()
                processed_in_batch = run_processing_cycle(db, batch_size=BATCH_SIZE, metrics=metrics)
            else:
                processed_in_batch = run_processing_cycle(db, batch_size=BATCH_SIZE)
            
            if processed_in_batch == 0:
                # No progress may mean preparation, API, or database failure.
                consecutive_no_progress += 1
                print(f"⚠️ No processing progress (Attempt {consecutive_no_progress}/5). Retrying in 15s...")
                time.sleep(15)
                
                # Stop after five consecutive batches without progress.
                if consecutive_no_progress >= 5:
                    print("🚨 Too many batches without progress. Aborting processing shift.")
                    break
                continue # رفتن به ابتدای حلقه (تلاش مجدد)
                
            consecutive_no_progress = 0
            total_processed += processed_in_batch
            print(f"📦 Batch done. Total finalized this shift: {total_processed}")
            
            time.sleep(5) # استراحت طبیعی برای جلوگیری از Rate Limit
        if completion is not None:
            # Release the queue read transaction before finalization.
            db.rollback()
            held_gate.check()
            processing_started = False  # no second finalization on unknown commit
            outcome = completion.finalize_run(db, context, metrics, queue_pending=pending_count,
                                              gate=held_gate)
            print(f"TRACKING: processing outcome={outcome['run_status']}", flush=True)
    except Exception as e:
        if completion is not None and processing_started:
            try:
                db.rollback()
                held_gate.check()
                completion.finalize_run(db, context, metrics, processing_error=True, gate=held_gate)
            except Exception:
                print("TRACKING: processing failure marker unavailable", flush=True)
        if completion is not None:
            print(f"TRACKING: child stopped ({type(e).__name__})", flush=True)
        else:
            print(f"🔥 Error in Crawl/Process Job: {e}")
        raise
    finally:
        try:
            db.close()
        finally:
            if gate is not None:
                gate.__exit__(None, None, None)


def enabled(name):
    return os.getenv(name, "true").strip().lower() in ("1", "true", "yes")


def run_child_job(name, tracking_ids=None, without_tracking=False):
    # Imports happen only inside the child, never in the long-lived scheduler.
    if not enabled("WORKER_SCHEDULER_ENABLED"):
        raise SystemExit("Worker scheduler disabled; job execution refused.")
    if name == "crawl_and_process":
        if not processing_configuration_ready():
            raise SystemExit("Phase 1B configuration not confirmed")
        if without_tracking and run_tracking_enabled():
            raise SystemExit("TRACKING: untracked override refused while tracking enabled")
        if tracking_ids is None and run_tracking_enabled():
            from tasks.cycle_tracking import prepare_run, TrackingAbort
            try:
                context = prepare_run()
                tracking_ids = (context.run_id, context.attempt_id)
            except TrackingAbort as exc:
                raise SystemExit(f"TRACKING: manual registration refused: {exc}") from None
            except Exception:
                raise SystemExit("TRACKING: manual registration could not be verified") from None
        if tracking_ids is None:
            job_crawl_and_process()
        else:
            if not run_tracking_enabled():
                raise SystemExit("Tracking context supplied while tracking disabled")
            job_crawl_and_process(tracking_ids)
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


def run_tracking_enabled():
    # New flags default OFF. Do not use enabled(), whose default is true.
    return os.getenv("WORKER_RUN_TRACKING_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def processing_completion_enabled():
    return os.getenv("WORKER_PROCESSING_COMPLETION_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def processing_configuration_ready():
    if not processing_completion_enabled():
        return True
    return (run_tracking_enabled()
            and os.getenv("WORKER_SINGLE_PROCESSOR_CONFIRMED", "").strip().lower() == "true")


def run_scheduled_job(name, scheduled_slot=None):
    if not enabled("WORKER_SCHEDULER_ENABLED"):
        return
    if name == "crawl_and_process" and not processing_configuration_ready():
        print("TRACKING: Phase 1B configuration not confirmed; not spawning", flush=True)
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
    context = None
    if name == "crawl_and_process" and run_tracking_enabled():
        from tasks.cycle_tracking import prepare_run, DuplicateSlot, TrackingAbort
        if scheduled_slot is None or scheduled_slot is False:
            print("TRACKING: scheduled slot missing; not spawning", flush=True)
            return
        try:
            context = prepare_run(scheduled_slot)
        except DuplicateSlot:
            print("TRACKING: duplicate scheduled slot; skipped", flush=True)
            return
        except TrackingAbort as exc:
            print(f"TRACKING: registration refused; not spawning: {exc}", flush=True)
            return
        except Exception:
            print("TRACKING: registration could not be verified; not spawning", flush=True)
            return
        if context is not None:
            command.extend(["--tracking-run", str(context.run_id),
                            "--tracking-attempt", str(context.attempt_id)])
    print(f"Starting isolated Worker job: {name}", flush=True)
    try:
        # Keep the original blocking/serial scheduling semantics.
        subprocess.run(command, check=True, env=env)
        print(f"Worker job exited successfully: {name}", flush=True)
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f"Worker job process failed: {name}: {exc}", flush=True)
        if context is not None:
            from tasks.cycle_tracking import mark_spawn_failed
            try:
                mark_spawn_failed(context, "SPAWN_FAILED" if isinstance(exc, OSError)
                                  else "CHILD_EXIT_BEFORE_CRAWL")
            except Exception:
                # The child may already have started. Never overwrite its outcome.
                print("TRACKING: spawn failure marker not applicable or unavailable", flush=True)


def job_train_and_transfer():
    run_scheduled_job("estimator")


def register_crawl_job(at):
    job = schedule.every().day.at(at)

    def callback():
        if not run_tracking_enabled():
            return run_scheduled_job("crawl_and_process")
        from zoneinfo import ZoneInfo
        # schedule 1.2.2 stores next_run as naive *system-local* time.
        # It is still the due slot when Job.run invokes the callback.
        try:
            due = job.next_run.astimezone(ZoneInfo(TEHRAN))
        except (ValueError, KeyError, AttributeError):
            print("TRACKING: due slot unavailable; not spawning", flush=True)
            return
        if due.strftime("%H:%M") != at:
            # No invented timestamp if the runtime timezone disagrees.
            print("TRACKING: scheduler timezone mismatch; not spawning", flush=True)
            return
        return run_scheduled_job("crawl_and_process", scheduled_slot=due)

    job.do(callback)
    return job


def register_jobs():
    for at in SLOTS:
        if run_tracking_enabled():
            register_crawl_job(at)
        else:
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

    if len(sys.argv) == 5 and sys.argv[1] == "--recover-run" and sys.argv[4] == "--confirm-stopped":
        # Explicit operator-only reconciliation. No automatic startup recovery.
        if not processing_completion_enabled() or not processing_configuration_ready():
            raise SystemExit("Recovery refused: Phase 1B not enabled and confirmed")
        # A stopped/disabled scheduler is compatible with reconcile-only recovery.
        from tasks.processing_completion import recover_run
        from core.database import SessionLocal
        try:
            with SessionLocal() as db:
                result = recover_run(db, sys.argv[2], sys.argv[3], stopped_owner_confirmed=True)
            print(result, flush=True)
        except Exception as exc:
            from tasks.cycle_tracking import TrackingAbort
            raise SystemExit(str(exc) if isinstance(exc, TrackingAbort) else "RECOVERY_UNCONFIRMED") from None
        sys.exit(0)

    if len(sys.argv) >= 3 and sys.argv[1] == "--run-job":
        name = sys.argv[2]
        args = sys.argv[3:]
        if not args:
            run_child_job(name)
        elif name == "crawl_and_process" and args == ["--without-tracking"]:
            run_child_job(name, without_tracking=True)
        elif (name == "crawl_and_process" and len(args) == 4 and
              args[0] == "--tracking-run" and args[2] == "--tracking-attempt"):
            run_child_job(name, tracking_ids=(args[1], args[3]))
        else:
            raise SystemExit("Invalid Worker job arguments")
        sys.exit(0)
    if len(sys.argv) != 1:
        raise SystemExit("Usage: main.py [--run-job NAME | --recover-run RUN_ID ATTEMPT_ID --confirm-stopped]")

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
