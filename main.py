"""Lightweight, serial scheduler; each job gets a fresh Python process."""
import os
import signal
import subprocess
import sys
import time

import schedule
from core.crawl_schedule import SLOTS, TEHRAN, active_slots, active_version, EIGHT_SCHEDULE_VERSION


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
    processing = None
    processing_active = False
    monitor = None
    post_stats = None
    opportunity_enabled = os.getenv("OPPORTUNITY_ENABLED", "false").strip().lower() in ("1", "true", "yes")
    opportunity_unavailable = False
    try:
        if opportunity_enabled and tracking_ids is None:
            opportunity_enabled = False
            opportunity_unavailable = True
            print("CONTINUATION: tracking unavailable; crawl continues", flush=True)
        # 1. اجرای کرالر
        print("start to crawl")
        if tracking_ids is not None:
            from tasks.cycle_tracking import (start_crawl, mark_crawl_complete, mark_crawl_failed,
                                              verify_processing_owner, TrackingAbort, OwnershipLost)
            context = start_crawl(db, *tracking_ids)
            if opportunity_enabled:
                try:
                    from opportunities.continuation_recovery import preflight
                    preflight(db)
                except Exception:
                    # Optional configuration/schema failure, before any Raw
                    # writes. A failed rollback is still a hard DB failure.
                    from tasks.cycle_tracking import _rollback_or_abort
                    _rollback_or_abort(db, "CONTINUATION_PREFLIGHT_ROLLBACK_UNKNOWN")
                    opportunity_enabled = False
                    opportunity_unavailable = True
                    print("CONTINUATION: preflight unavailable; crawl continues", flush=True)
            context.continuation_enabled = opportunity_enabled
            if health_monitoring_enabled():
                if processing_tracking_enabled():
                    from tasks.extraction_health import HealthMonitor, observe
                    monitor = HealthMonitor()
                    if os.getenv('DIVAR_HEALTH_ALERT_ENABLED', 'false').strip().lower() in ('1', 'true', 'yes'):
                        try:
                            from opportunities.notification_shadow import critical_preview_callback
                            monitor.notification_preview_callback = critical_preview_callback(context)
                            if health_alert_delivery_enabled():
                                from opportunities.notification_live import send_enabled, critical
                                if send_enabled('EXTRACTION_CRITICAL'):
                                    monitor.notification_critical_callback = lambda assessment: critical(context, assessment, checkpoint=True)
                        except Exception:
                            print('CRITICAL NOTIFICATION SHADOW: unavailable', flush=True)
                    observe(monitor, "start_stage", "crawl")
                else:
                    print("HEALTH: monitoring requires processing tracking; disabled", flush=True)
            crawler = None
            try:
                crawler = DivarEnterpriseCrawler(db=db, target_pages=TARGET_PAGE, run_context=context)
                if monitor is not None:
                    crawler.health_monitor = monitor
                result = crawler.run(force_new_cycle=True)
            except Exception as exc:
                if monitor is not None:
                    observe(monitor, "end_stage", "crawl")
                if not isinstance(exc, OwnershipLost):
                    try:
                        # Tracking errors are sanitized codes; never persist external exception text.
                        code = str(exc) if isinstance(exc, TrackingAbort) else "CRAWL_NOT_COMPLETED"
                        observation = getattr(crawler, "observation", None)
                        failure_result = observation.result() if observation else {}
                        if monitor is not None:
                            failure_result["health"] = observe(monitor, "crawl_report")
                        mark_crawl_failed(db, context, failure_result, error_code=code)
                    except Exception:
                        print("TRACKING: crawl failure marker unavailable", flush=True)
                raise
            # A failed/ambiguous completion marker cannot authorize processing.
            # Do not retry the crawl or overwrite a possibly committed marker.
            if monitor is not None:
                observe(monitor, "end_stage", "crawl")
                result["health"] = observe(monitor, "crawl_report")
            mark_crawl_complete(db, context, result)
            verify_processing_owner(db, context)
            if processing_tracking_enabled():
                from tasks.processing_tracking import ProcessingMetrics, start_processing, verify_processing_attempt, finalize_run
                processing = ProcessingMetrics()
                processing.health_monitor = monitor
                start_processing(db, context)
                processing_active = True
                if monitor is not None:
                    observe(monitor, "start_stage", "processing")
        else:
            if health_monitoring_enabled():
                print("HEALTH: monitoring requires run and processing tracking; disabled", flush=True)
            crawler = DivarEnterpriseCrawler(db=db, target_pages=TARGET_PAGE)
            crawler.run(force_new_cycle=True)
        
        print("🧠 Crawler finished. Starting AI Processor immediately...")

        fresh_first = processing is not None and os.getenv(
            "WORKER_FRESH_FIRST_ENABLED", "false").strip().lower() in ("1", "true", "yes")
        if fresh_first:
            # Canonical membership, not the global backlog, defines this pass.
            from tasks.processing_selection import process_selected
            limit = int(os.getenv('WORKER_CURRENT_MAX_BATCHES', '1000'))
            finalized, attempted = process_selected(
                db, run_processing_cycle, run_id=context.run_id,
                batch_size=BATCH_SIZE, max_batches=limit, metrics=processing,
                verify=lambda: verify_processing_attempt(db, context),
                pause=lambda: time.sleep(5))
            processing.returned_finalized += finalized
            from tasks.processing_selection import pending_tokens
            stop_reason = "NO_PROGRESS" if pending_tokens(db, run_id=context.run_id, limit=1) else "MEMBERS_COMPLETE"
        else:
            total_processed = 0
            consecutive_no_progress = 0 # Batches without finalized listings
        
            stop_reason = "QUEUE_EMPTY"
            while True:
                pending_count = db.query(RawListing).filter(RawListing.is_processed == 0).count()
                if pending_count == 0:
                    print("🏁 No more raw listings left. Processing queue is completely empty!")
                    break
                
                print(f"⏳ Remaining raw listings to process: {pending_count}")
            
                if processing is not None:
                    verify_processing_attempt(db, context)
                    processed_in_batch = run_processing_cycle(db, batch_size=BATCH_SIZE, metrics=processing)
                    processing.returned_finalized += processed_in_batch
                else:
                    if context is not None:
                        verify_processing_owner(db, context)
                    processed_in_batch = run_processing_cycle(db, batch_size=BATCH_SIZE)
            
                if processed_in_batch == 0:
                    # No progress may mean preparation, API, or database failure.
                    consecutive_no_progress += 1
                    print(f"⚠️ No processing progress (Attempt {consecutive_no_progress}/5). Retrying in 15s...")
                    time.sleep(15)
                
                    # Stop after five consecutive batches without progress.
                    if consecutive_no_progress >= 5:
                        print("🚨 Too many batches without progress. Aborting processing shift.")
                        stop_reason = "NO_PROGRESS"
                        break
                    continue # رفتن به ابتدای حلقه (تلاش مجدد)
                
                consecutive_no_progress = 0
                total_processed += processed_in_batch
                print(f"📦 Batch done. Total finalized this shift: {total_processed}")
            
                time.sleep(5) # استراحت طبیعی برای جلوگیری از Rate Limit
        if monitor is not None:
            observe(monitor, "end_stage", "processing")
        if processing_active:
            processing_active = False  # never blindly replay an uncertain finalization
            outcome = finalize_run(db, context, processing, stop_reason)
            print(f"TRACKING: processing finalized run_status={outcome['run_status']}", flush=True)
            # The health decision is durable now; do not defer critical alerts
            # until after Recovery, ranking or backlog. Final fallback dedups.
            if monitor is not None and health_alert_delivery_enabled() and not db.in_transaction():
                try:
                    from opportunities.notification_live import critical_final
                    critical_final(context)
                except Exception:
                    print('BALE: final health alert unavailable',flush=True)
            post_stats = dict(opportunity_status=('UNAVAILABLE' if opportunity_unavailable else
                              'NOT_RUN' if opportunity_enabled else 'DISABLED'),
                              backlog_status='NOT_RUN')
            post_start = (time.perf_counter(),time.process_time())
            if opportunity_enabled:
                # Continuation is the only automatically scheduled opportunity path.
                if (context.valid and outcome['run_status'] in ('SUCCESS', 'PARTIAL')
                        and outcome['member_scope_verified'] and outcome['member_count_verified']):
                    from opportunities.continuation_cohort import prepare_cycle
                    report, recovered_tokens = prepare_cycle(
                        db, context, run_processing_cycle, batch_size=BATCH_SIZE,
                        pause=lambda: time.sleep(5), stats=post_stats)
                    post_stats['opportunity_status'] = report['status']
                    attempted.update(recovered_tokens)
                    print(f"CONTINUATION PREPARATION: status={report['status']}", flush=True)
                    # Summary uses already recorded decisions; no extra DB or HTTP reads.
                    try:
                        from collections import Counter
                        from tasks.extraction_health import log_summary
                        decisions = Counter(d.get('status') or d.get('reason') or 'UNKNOWN'
                                            for d in report.get('members', {}).values())
                        log_summary(f"OPPORTUNITY SUMMARY: status={report['status']} reason={report.get('reason')} "
                              f"members={report.get('cohort_count', 0)} "
                              f"scientific_input={report.get('scientific_input_count', 0)} "
                              f"hard_filter_pass={report.get('hard_filter_pass_count', 0)} "
                              f"qualified={report.get('counts', {}).get('QUALIFIED', 0)} "
                              f"shortlist={len(report.get('shortlist', []))} "
                              f"decisions={dict(sorted(decisions.items()))}")
                    except Exception:
                        pass  # diagnostic logging cannot stop the cycle
                    if report['status'] == 'COMPLETE' and os.getenv(
                            'OPPORTUNITY_LLM_ENABLED', 'false').strip().lower() in ('1','true','yes'):
                        from opportunities.continuation_dispatch import run_configured_shadow
                        ranked = run_configured_shadow(db, context)
                        post_stats['ranking_status'] = ranked['status']
                        try:
                            from tasks.extraction_health import log_summary
                            log_summary(f"CONTINUATION LLM SHADOW: status={ranked['status']} "
                                  f"reason={ranked.get('reason')} "
                                  f"reserved_candidates={len(ranked.get('candidate_ids') or {})} "
                                  f"reserved_attempts={len(ranked.get('attempts') or [])} "
                                  f"ranked={len((ranked.get('decision') or {}).get('ranked_candidates') or [])}")
                        except Exception:
                            pass
                else:
                    post_stats['opportunity_status'] = 'SOURCE_UNVERIFIED'
                    print("CONTINUATION PREPARATION: source run unverified", flush=True)
        if fresh_first and opportunity_unavailable:
            # Migration may be missing, so do not query continuation columns
            # or consume potentially protected historical members blindly.
            post_stats['backlog_status'] = 'UNAVAILABLE'
            print("BACKLOG: skipped optional pass after preflight failure", flush=True)
        if fresh_first and not opportunity_unavailable:
            # Failure here cannot re-finalize or alter the completed source Run.
            try:
                from tasks.processing_selection import process_selected, verify_backlog_owner
                backlog_finalized, backlog_seen = process_selected(
                    db, run_processing_cycle, run_id=None, batch_size=BATCH_SIZE,
                    max_batches=int(os.getenv('WORKER_BACKLOG_MAX_BATCHES', '2')),
                    exclude=attempted, exclude_open_opportunities=opportunity_enabled,
                    verify=lambda: verify_backlog_owner(db, context),
                    pause=lambda: time.sleep(5))
                post_stats.update(backlog_status='COMPLETE',backlog_attempted=len(backlog_seen-attempted),
                                  backlog_finalized=backlog_finalized)
            except Exception:
                db.rollback()
                if post_stats is not None:
                    post_stats['backlog_status'] = 'UNAVAILABLE'
                print('BACKLOG: bounded pass unavailable; source outcome unchanged', flush=True)
    except Exception as e:
        if monitor is not None:
            observe(monitor, "end_stage", "processing")
        if processing_active:
            from tasks.cycle_tracking import TrackingAbort
            if not isinstance(e, TrackingAbort):
                try:
                    finalize_run(db, context, processing, "PROCESSOR_EXCEPTION")
                except TrackingAbort:
                    print("TRACKING: failure finalization unavailable", flush=True)
        print(f"🔥 Error in Crawl/Process Job: {e}")
        raise
    finally:
        db.close()
        if context is not None:
            # No additional notification/metric writes after an unsafe pass.
            if sys.exc_info()[0] is None and post_stats is not None and os.getenv(
                    'DAILY_REPORT_ENABLED','false').strip().lower() in ('true','1','yes'):
                try:
                    from opportunities.notification_live import record_post_processing
                    from tasks.extraction_health import _peak_rss_bytes
                    post_stats.update(wall_seconds=round(time.perf_counter()-post_start[0],6),
                        cpu_seconds=round(time.process_time()-post_start[1],6),peak_rss_bytes=_peak_rss_bytes())
                    record_post_processing(context,post_stats)
                except Exception:
                    print('DAILY REPORT: post-processing metrics unavailable',flush=True)
            if (health_alert_delivery_enabled() and
                    (sys.exc_info()[0] is None or
                     (post_stats is None and not isinstance(sys.exc_info()[1], TrackingAbort)))):
                try:
                    from opportunities.notification_live import critical_final
                    critical_final(context)
                except Exception:
                    print('BALE: final health alert unavailable',flush=True)
        if context is not None and os.getenv('DAILY_REPORT_ENABLED', 'false').strip().lower() in ('1', 'true', 'yes'):
            # Shadow report only, separate short operational session; no delivery.
            try:
                from opportunities.notification_shadow import record_closing_preview
                record_closing_preview(context)
            except Exception:
                print('DAILY REPORT SHADOW: unavailable', flush=True)


def enabled(name):
    return os.getenv(name, "true").strip().lower() in ("1", "true", "yes")


def run_child_job(name, tracking_ids=None, without_tracking=False):
    # Imports happen only inside the child, never in the long-lived scheduler.
    if not enabled("WORKER_SCHEDULER_ENABLED"):
        raise SystemExit("Worker scheduler disabled; job execution refused.")
    if name == "crawl_and_process":
        if processing_tracking_enabled() and not run_tracking_enabled():
            raise SystemExit("Processing tracking requires run tracking")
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
    elif name == "notifications":
        from opportunities.notification_live import run_tick
        run_tick()
    else:
        raise SystemExit(f"Unknown Worker job: {name}")


def health_monitoring_enabled():
    return os.getenv("DIVAR_HEALTH_MONITORING_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def processing_tracking_enabled():
    return os.getenv("WORKER_PROCESSING_TRACKING_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def run_tracking_enabled():
    # New flags default OFF. Do not use enabled(), whose default is true.
    return os.getenv("WORKER_RUN_TRACKING_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def run_scheduled_job(name, scheduled_slot=None):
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
    context = None
    if name == "crawl_and_process" and processing_tracking_enabled() and not run_tracking_enabled():
        print("TRACKING: processing tracking requires run tracking; not spawning", flush=True)
        return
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


def health_alert_delivery_enabled():
    # Keep optional delivery imports off the default Shadow hot path.
    return all(os.getenv(name,'false').strip().lower() in ('true','1','yes')
               for name in ('BALE_ENABLED','DIVAR_HEALTH_MONITORING_ENABLED',
                            'DIVAR_HEALTH_ALERT_ENABLED','DIVAR_HEALTH_ALERT_SEND_ENABLED'))


def notification_jobs_requested():
    # Keep the parent lightweight and every notification send flag default off.
    flag = lambda name: os.getenv(name,'false').strip().lower() in ('true','1','yes')
    return (flag('OPPORTUNITY_ENABLED') and flag('OPPORTUNITY_SEND_ENABLED')
            or flag('DAILY_REPORT_ENABLED') and flag('DAILY_REPORT_SEND_ENABLED')
            or flag('DIVAR_HEALTH_ALERT_ENABLED') and flag('DIVAR_HEALTH_ALERT_SEND_ENABLED'))


def register_jobs():
    if active_version() == EIGHT_SCHEDULE_VERSION:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        if not run_tracking_enabled() or datetime.now().astimezone().utcoffset() != datetime.now(ZoneInfo(TEHRAN)).utcoffset():
            raise SystemExit("Eight-slot scheduler requires run tracking and Tehran runtime timezone")
    # At shared due times, maintenance/reference jobs run first; scheduler
    # remains serial and the crawl keeps its original due-slot identity.
    schedule.every().day.at("22:30").do(run_scheduled_job, "zero_prices")
    schedule.every().day.at("23:00").do(run_scheduled_job, "factory_prices")
    schedule.every().day.at("23:30").do(run_scheduled_job, "dollar_price")
    if enabled("ESTIMATOR_ENABLED"):
        schedule.every().day.at("03:00").do(job_train_and_transfer)
    schedule.every().day.at("06:00").do(run_scheduled_job, "update_main")
    for at in active_slots():
        if run_tracking_enabled():
            register_crawl_job(at)
        else:
            schedule.every().day.at(at).do(run_scheduled_job, "crawl_and_process")
    # Same blocking serial scheduler, no second service or parallel dispatcher.
    # This job is not registered at all for a normal Shadow deployment.
    if notification_jobs_requested():
        schedule.every(1).minutes.do(run_scheduled_job, "notifications")


def stop_scheduler(signum, frame):
    raise SystemExit(0)


if __name__ == "__main__":
    # Preserve the old .env loading behavior without importing core.config.
    from dotenv import load_dotenv
    load_dotenv()

    if len(sys.argv) == 5 and sys.argv[1] == "--reconcile-stopped-run" and sys.argv[4] == "--all-writers-stopped":
        # Explicit operator-only reconciliation; never automatically invoked.
        if not (run_tracking_enabled() and processing_tracking_enabled()):
            raise SystemExit("Both tracking flags must be enabled for reconciliation")
        from core.database import SessionLocal
        from tasks.processing_tracking import recover_stopped_run
        from tasks.cycle_tracking import TrackingAbort
        try:
            with SessionLocal() as db:
                outcome = recover_stopped_run(db, sys.argv[2], sys.argv[3], stopped_owner_confirmed=True)
            print(f"TRACKING: reconciliation run_status={outcome['run_status']}", flush=True)
        except (TrackingAbort, ValueError):
            raise SystemExit("Reconciliation refused or unconfirmed; inspect durable state") from None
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
        raise SystemExit("Usage: main.py [--run-job NAME | --reconcile-stopped-run RUN_ID ATTEMPT_ID --all-writers-stopped]")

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
