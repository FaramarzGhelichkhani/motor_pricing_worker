# Processing continuation — implementation status

This commit contains only the fresh-member priority prerequisite. The complete
24-hour cross-run opportunity recovery design is NOT implemented or approved.
Leave WORKER_FRESH_FIRST_ENABLED=false until the remaining recovery work lands.

When enabled with processing tracking, main processes the current membership
before finalization and opportunity analysis. WORKER_CURRENT_MAX_BATCHES bounds
that pass (default 1000, range 0..1000). Each token is attempted once per pass so
poison rows cannot repeatedly occupy the first batch. Existing scientific code
and the processor integer return contract are unchanged. Existing pacing remains.
After opportunity analysis, WORKER_BACKLOG_MAX_BATCHES (default 2, range 0..1000)
limits the general backlog pass by batch count only. Tokens already attempted
in the fresh pass are excluded. Background failure cannot re-finalize the run.
The existing single active scheduler/processor requirement still applies.

Pending work: member-level opportunity state, stable 24-hour expiry, mixed-source
evaluation ledger, reference renewal, durable bounded recovery across scheduled
cycles, quota integration, partial-member scientific parity, unknown-outcome
handling and recovery delivery deduplication. No new schedules or live delivery
permission are introduced by this prerequisite.
