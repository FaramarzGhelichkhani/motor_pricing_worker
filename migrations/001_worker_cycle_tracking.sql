-- DRAFT ONLY. Apply to an explicitly approved Worker database after review.
-- No existing table is altered. No automatic application from Python.
BEGIN;
SET LOCAL lock_timeout = '2s';
SET LOCAL statement_timeout = '15s';
CREATE TABLE public.worker_cycle_runs (
    run_id uuid PRIMARY KEY,
    job_name varchar NOT NULL,
    scheduled_slot timestamptz,
    trigger_type varchar NOT NULL,
    schedule_version varchar NOT NULL,
    operational_day date NOT NULL,
    attempt_id uuid NOT NULL,
    tracking_integrity varchar NOT NULL,
    run_status varchar NOT NULL,
    crawl_status varchar NOT NULL,
    processing_status varchar NOT NULL,
    evaluation_status varchar NOT NULL,
    started_at timestamptz NOT NULL DEFAULT now(),
    crawl_finished_at timestamptz,
    finished_at timestamptz,
    completion_reason varchar,
    failure_stage varchar,
    error_code varchar,
    metrics jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_worker_cycle_slot UNIQUE(job_name, scheduled_slot),
    CONSTRAINT ck_worker_cycle_trigger CHECK (
        (trigger_type = 'SCHEDULED' AND scheduled_slot IS NOT NULL) OR
        (trigger_type = 'MANUAL' AND scheduled_slot IS NULL)
    ),
    CONSTRAINT ck_worker_cycle_integrity CHECK (tracking_integrity IN ('VALID', 'INVALID')),
    CONSTRAINT ck_worker_cycle_run_status CHECK (run_status IN ('RUNNING', 'PARTIAL', 'FAILED')),
    CONSTRAINT ck_worker_cycle_crawl_status CHECK (
        crawl_status IN ('NOT_STARTED', 'RUNNING', 'COMPLETE', 'PARTIAL', 'FAILED')
    ),
    CONSTRAINT ck_worker_cycle_times CHECK (finished_at IS NULL OR finished_at >= started_at)
);
CREATE INDEX idx_worker_cycle_day_job ON public.worker_cycle_runs(operational_day, job_name);
CREATE TABLE public.worker_cycle_members (
    run_id uuid NOT NULL REFERENCES public.worker_cycle_runs(run_id),
    token varchar NOT NULL,
    first_seen_at timestamptz NOT NULL,
    registered_at timestamptz NOT NULL DEFAULT now(),
    processing_status varchar NOT NULL DEFAULT 'NOT_VERIFIED',
    PRIMARY KEY(run_id, token),
    CONSTRAINT uq_worker_cycle_member_token UNIQUE(token)
);
COMMIT;
