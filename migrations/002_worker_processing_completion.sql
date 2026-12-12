-- DRAFT ONLY. Phase 1B, requires applied 001 and independent approval.
-- Only the operational run constraint changes. Never auto-applied.
BEGIN;
SET LOCAL lock_timeout = '2s';
SET LOCAL statement_timeout = '15s';
ALTER TABLE public.worker_cycle_runs DROP CONSTRAINT ck_worker_cycle_run_status;
ALTER TABLE public.worker_cycle_runs ADD CONSTRAINT ck_worker_cycle_run_status CHECK (
    run_status IN ('RUNNING', 'PARTIAL', 'FAILED') OR
    (run_status = 'SUCCESS' AND crawl_status = 'COMPLETE'
     AND tracking_integrity = 'VALID' AND processing_status = 'COMPLETE'
     AND crawl_finished_at IS NOT NULL AND finished_at IS NOT NULL)
);
COMMIT;
