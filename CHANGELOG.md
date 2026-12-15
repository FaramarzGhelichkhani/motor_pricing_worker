# Changelog

## Separate crawl coverage from opportunity member evidence

- A naturally closed partial crawl (including unresolved HTTP details or an early normal list/pagination end) retains its PARTIAL status and complete failure metrics, but can evaluate its durably registered, individually verified members. No old partial replay or interrupted-owner authorization.
- Use the same member-scope check in preparation/recovery, the LLM ledger and sealed Bale delivery. Preserve canonical per-member outcome, health, TTL, quota, ownership and commit safeguards.
- Use actual observed member extraction counts from natural verified SUCCESS/PARTIAL runs for the health baseline, including failed extraction attempts with their correct denominator, even if other members remain pending. Keep incomplete telemetry, schema-suspect samples and unverified ownership out. No new ENV, migration or price/history transaction change (accepted risk).
- Add per-page and cycle crawl counts (existing, saved, detail failure codes, insert conflicts and schema-suspect stored records), per-batch processor outcomes, verified cycle rejection counts, health severity and opportunity decision summaries. No extra HTTP or reporting query.
- On an ordinary Recovery failure with confirmed rollback and ownership, prepare only current members. Exclude the old selected scope from same-cycle backlog; do not replay uncertain commits or missing proof. Record Recovery unavailable independently of successful fresh preparation.

## Live Bale notification wiring (default off)

- Wire sealed mixed-result authorization, verified admin-group delivery, independent daily report and critical alerts through durable Outbox and an opt-in serial maintenance job. Retain all scientific and no-replay guards.
- Include confirmed post-processing Recovery/Backlog and fresh/recovered shortlist/ranking counts. No production activation; existing migrations only.


## Single opportunity master switch

- Use `OPPORTUNITY_ENABLED` for tracked membership, recovery, mixed preparation and dispatch. Remove the separate Preparation flag and automatic legacy branch; preserve other preflight and provider gates, TTL and backlog behavior.
- Keep legacy direct fixtures isolated; add switch, preflight, registration and backlog regression cases. No migration or new ENV.


Notable changes are recorded here. This entry describes the code merged from
`feature/phase-7-bale-reporting` at `17f4a89e11b049e6cfcee827676a7a19966a357e`.
It does not indicate that migrations have been applied or live notifications
have been enabled.

## [Unreleased] - 2026-12-15 — Opportunity simplification

- Publish the latest successful scientific reference atomically to
  `current_reference.json`; consume it without manually configured receipts,
  signing keys, commit SHA, cutoff or age limits.
- Trust the published Worker price surfaces directly, including older cells.
  Keep exact-key, ambiguity, reliable/non-factory and mathematical price checks.
- Reuse the recorded mathematical shortlist across LLM attempts; a price update
  alone does not invalidate a recommendation. Scientific/ownership evidence,
  member TTL, quota, no-replay and Shadow-only controls remain.
- No new ENV, database migration, scheduler change, provider call or delivery.
  See [the operating contract](opportunities/OPPORTUNITY_SIMPLIFICATION.md).

## [Unreleased] - 2026-12-14

### Phase 1A — Crawl run identity

- Added durable Run and attempt identities, atomic registration of newly
  inserted Raw listings with their Run membership, and ownership checks.
- Kept registration uncertainty fail closed; an unverified tracked run cannot
  silently fall back to the legacy path.

### Phase 1B — Processing completion and recovery

- Recorded verified per-member processing outcomes and separated current Run
  completion from the older global processing backlog.
- Added conservative reconciliation of stopped Runs without treating a zero
  pending count or an uncertain commit as proof of success.

### Phase 2 — Extraction health

- Added bounded crawler and processor diagnostics, member extraction evidence,
  historical baselines, and Shadow severity assessments.
- Isolated optional health reporting failures from canonical processing while
  preserving fail-closed behavior for broken database transactions.

### Phase 3 — Reference cache

- Captured the existing Update Main price reference and variant registry for
  reuse without an additional scientific fit or Django query.
- Added serialized, checksummed reference bundles and signed publication
  receipts. The file backend remains subject to deployment storage decisions.

### Phase 4 — Incremental enrichment

- Applied the existing copy, variant, condition, and mileage logic to verified
  Run members in memory using a pinned reference, without canonical writes.
- Stored Shadow evidence and rechecked the canonical cohort before recording
  results. Scientific labeling functions were not redesigned.

### Phase 5 — Market and opportunity detection

- Added exact Watchlist and price-surface matching, mathematical eligibility
  and ranking, and bounded Worker DB market context in Shadow mode.
- Preserved exact reference and release provenance; no approximate price
  fallback or independent estimator was introduced.

### Phase 6 — Gemini opportunity reranking

- Added rank-all structured Gemini requests, strict response validation,
  durable attempt accounting, shared provider budgets, and bounded primary
  plus reserve-model retries.
- Introduced commercial pursuit Prompt V5.1. Gemini does not change scientific
  labels, price estimates, or detector eligibility.

### Phase 7 — Bale reporting and notification controls

- Added message rendering, daily and critical report flows, an operational
  Outbox, delivery ownership, idempotency, expiry, multipart ordering, and
  per-Run and daily opportunity limits.
- Added Shadow previews and explicit live-send gates. Mixed-source
  continuation opportunities remain **Shadow only**; they cannot reserve a
  live Outbox event or send a Bale message.

### Post-Phase 7 — Fresh-first processing and opportunity continuation

- Prioritized current Run members before a bounded general backlog pass.
- Added a 24-hour review window from first observation, same-cycle recovery
  across verified Runs, explicit member states, and a mixed-cohort evaluation
  ledger without a separate recovery job.
- Kept cumulative Gemini attempts at five base attempts plus at most two
  successor-only recovery attempts; unknown outcomes are not replayed.
- Added an opt-in eight-slot Tehran crawl schedule. The serial 03:00 Estimator
  and 06:00 Update Main jobs can delay those crawl slots and require runtime
  observation before schedule activation.

### Deployment notes

- SQL migrations `001`–`005` are manual and have not been applied by this
  merge. `scripts/apply_worker_migrations.py` inspects catalog markers by
  default and requires explicit endpoint, starting version, stopped writers,
  and `--apply` to run pending migrations. It must not run at application start.
- Feature flags remain off until the separate deployment, environment,
  migration, and Integrated Forward Shadow gates are completed.
