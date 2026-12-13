-- DRAFT ONLY. Separate approval required; never run from application startup.
BEGIN;
SET LOCAL lock_timeout = '2s';
SET LOCAL statement_timeout = '15s';
CREATE TABLE public.notification_outbox (
    id uuid PRIMARY KEY,
    event_key varchar UNIQUE NOT NULL,
    event_type varchar NOT NULL CHECK (event_type IN ('OPPORTUNITY','DAILY_REPORT','EXTRACTION_CRITICAL','DAY_CLOSED')),
    run_id uuid NULL REFERENCES public.worker_cycle_runs(run_id),
    operational_day date NOT NULL,
    destination_key varchar NOT NULL,
    part_number integer NOT NULL,
    total_parts integer NOT NULL,
    opportunity_count integer NOT NULL CHECK (opportunity_count BETWEEN 0 AND 15),
    candidate_tokens jsonb NOT NULL,
    selection_metadata jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(selection_metadata) = 'object'),
    payload text NULL,
    payload_hash varchar NOT NULL,
    archived_at timestamptz NULL,
    delivery_attempt_id uuid NULL,
    status varchar NOT NULL CHECK (status IN ('PENDING','SENDING','RETRY_WAIT','SENT','FAILED','UNKNOWN','EXPIRED','CANCELLED')),
    attempt_count integer NOT NULL CHECK (attempt_count >= 0),
    next_attempt_at timestamptz NULL,
    lease_until timestamptz NULL,
    expires_at timestamptz NULL,
    provider_message_id varchar NULL,
    last_error_code varchar NULL,
    created_at timestamptz NOT NULL,
    sent_at timestamptz NULL,
    updated_at timestamptz NOT NULL,
    CHECK (part_number BETWEEN 1 AND total_parts),
    CHECK (jsonb_typeof(candidate_tokens) = 'array' AND jsonb_array_length(candidate_tokens) = opportunity_count),
    CHECK (event_type = 'OPPORTUNITY' OR opportunity_count = 0),
    CHECK (event_type <> 'OPPORTUNITY' OR run_id IS NOT NULL),
    CHECK (event_type <> 'DAY_CLOSED' OR (status = 'CANCELLED' AND part_number = 1 AND total_parts = 1)),
    CHECK (payload IS NOT NULL OR (archived_at IS NOT NULL AND status IN ('SENT','FAILED','UNKNOWN','EXPIRED','CANCELLED'))),
    CHECK (status <> 'SENDING' OR (delivery_attempt_id IS NOT NULL AND lease_until IS NOT NULL)),
    CHECK (status <> 'SENT' OR (provider_message_id IS NOT NULL AND sent_at IS NOT NULL))
);
-- Candidate indexes: confirm EXPLAIN against disposable PostgreSQL first.
CREATE INDEX idx_notification_day ON public.notification_outbox (operational_day, event_type);
CREATE INDEX idx_notification_dispatch ON public.notification_outbox (status, next_attempt_at);
COMMIT;
