-- DRAFT ONLY. Apply after approved 001, only with separate operational approval.
-- Additive operational schema only; no canonical changes.
BEGIN;
SET LOCAL lock_timeout = '2s';
SET LOCAL statement_timeout = '15s';
ALTER TABLE public.worker_cycle_runs ADD COLUMN process_finished_at timestamptz;
ALTER TABLE public.worker_cycle_runs DROP CONSTRAINT ck_worker_cycle_run_status;
ALTER TABLE public.worker_cycle_runs ADD CONSTRAINT ck_worker_cycle_run_status
    CHECK (run_status IN ('RUNNING', 'SUCCESS', 'PARTIAL', 'FAILED'));
ALTER TABLE public.worker_cycle_runs ADD CONSTRAINT ck_worker_cycle_processing_status
    CHECK (processing_status IN ('NOT_VERIFIED', 'RUNNING', 'COMPLETE', 'PARTIAL', 'FAILED', 'UNVERIFIED'));
ALTER TABLE public.worker_cycle_runs ADD CONSTRAINT ck_worker_cycle_success_evidence
    CHECK (run_status <> 'SUCCESS' OR (tracking_integrity = 'VALID' AND crawl_status = 'COMPLETE'
        AND processing_status = 'COMPLETE' AND crawl_finished_at IS NOT NULL
        AND process_finished_at IS NOT NULL AND finished_at IS NOT NULL));
ALTER TABLE public.worker_cycle_members ADD CONSTRAINT ck_worker_cycle_member_processing_status
    CHECK (processing_status IN ('NOT_VERIFIED', 'LOCAL_REJECTED', 'INVALID_AD', 'QUARANTINE',
        'PROCESSED_OK', 'PENDING', 'DB_FAILED', 'INCONSISTENT'));
COMMIT;
