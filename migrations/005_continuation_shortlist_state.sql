-- Separate approval required. Ranking-ready members without a provider request
-- can be excluded by a later mathematical shortlist; retain terminal state.
BEGIN;
SET LOCAL lock_timeout = '2s';
SET LOCAL statement_timeout = '15s';
ALTER TABLE public.worker_cycle_members DROP CONSTRAINT ck_worker_member_opportunity_state;
ALTER TABLE public.worker_cycle_members ADD CONSTRAINT ck_worker_member_opportunity_state_v2 CHECK (
    (opportunity_expires_at IS NULL AND opportunity_updated_at IS NULL AND opportunity_stage IS NULL
        AND opportunity_status IS NULL AND opportunity_reason IS NULL AND opportunity_revision IS NULL
        AND opportunity_evaluation_id IS NULL)
    OR (opportunity_expires_at IS NOT NULL AND opportunity_updated_at IS NOT NULL
        AND opportunity_stage IS NOT NULL AND opportunity_status IS NOT NULL
        AND opportunity_reason IS NOT NULL AND opportunity_revision IS NOT NULL
        AND opportunity_expires_at > first_seen_at
        AND opportunity_expires_at <= first_seen_at + interval '10080 minutes'
        AND opportunity_updated_at >= first_seen_at AND opportunity_revision >= 0
        AND opportunity_stage IN ('PROCESSING','ENRICHMENT','DETECTOR','RANKING')
        AND opportunity_status IN ('PENDING','RETRY_WAIT','RESERVED','INELIGIBLE','NOT_SHORTLISTED',
            'DECIDED','NOT_SELECTED','EXPIRED','BLOCKED','OUTCOME_UNKNOWN')
        AND opportunity_reason ~ '^[A-Z][A-Z0-9_]{0,95}$'
        AND (opportunity_evaluation_id IS NULL OR opportunity_stage = 'RANKING')
        AND (opportunity_status NOT IN ('RESERVED','DECIDED','NOT_SELECTED','OUTCOME_UNKNOWN')
            OR opportunity_evaluation_id IS NOT NULL)
        AND (opportunity_status <> 'NOT_SHORTLISTED' OR opportunity_stage IN ('DETECTOR','RANKING')))
);
COMMIT;
