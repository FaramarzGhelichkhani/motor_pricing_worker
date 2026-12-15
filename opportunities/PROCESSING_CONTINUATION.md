> **Current switch contract:** The historical `WORKER_OPPORTUNITY_PREPARATION_ENABLED` activation instructions below are superseded by `OPPORTUNITY_SIMPLIFICATION.md`. Only `OPPORTUNITY_ENABLED` now controls automatic continuation; no legacy automatic path remains.

# Processing continuation — implementation status (stages 2–4 draft)

> Historical phase record: the owner-approved simplification in [OPPORTUNITY_SIMPLIFICATION.md](OPPORTUNITY_SIMPLIFICATION.md) supersedes manual Release Pin, signed Receipt, source-commit and reference age requirements. Other accepted scientific, tracking, quota and Shadow constraints remain.

Base: `9d932a6a56a4458776d6d90fca9ba635d8859edc`. This patch prepares the
member-state, mixed-source ledger and Reference renewal contracts. The full
24-hour cross-run pipeline is NOT enabled or integrated. Keep
`WORKER_FRESH_FIRST_ENABLED=false` until the later integration gates pass.
The patch fixes the missing-variable default to false.

## Existing fresh-first prerequisite

When enabled with processing tracking, main processes current membership
before finalization and opportunity analysis. WORKER_CURRENT_MAX_BATCHES bounds
that pass (default 1000, range 0..1000). Each token is attempted once per pass so
poison rows cannot repeatedly occupy the first batch. Existing scientific code
and the processor integer return contract are unchanged. Existing pacing remains.
After opportunity analysis, WORKER_BACKLOG_MAX_BATCHES (default 2, range 0..1000)
limits the general backlog pass by batch count only. Tokens already attempted
in the fresh pass are excluded. Background failure cannot re-finalize the run.
No separate recovery job/process, new schedule or processing time budget.

## Stage 2 — member state and review deadline

- `continuation_state.py`: independent state, fixed expiry from original
  first observation, explicit stage/reason, irreversible final and unknown
  outcomes. `OPPORTUNITY_REVIEW_TTL_MINUTES` defaults to 1440 for new state;
  accepted range 1..10080 (proposed seven-day bound). Changes do not reset expiry.
- `continuation_members.py`: `registration_values()` for atomic NEW membership
  insertion in the future caller; `eligible_members()` for bounded metadata;
  `advance()` for non-provider CAS transitions. Ranking reservation/result
  transitions are private to the atomic ledger. No automatic legacy backfill.
- Draft migration 004 adds nullable fields/index to `worker_cycle_members`.
  Existing rows remain NULL. The legacy ORM is unchanged. Do NOT apply this
  migration before separate approval and PostgreSQL migration/lock tests.
- Reassessment after a known failure can give a new detector decision while
  retaining the predecessor evaluation ID and original expiry. Missing price
  reference can wait; final rejection, Top-30 exclusion, valid/unknown decisions
  do not reopen. Expired opportunities may still enter normal processing.
- **No caller currently initializes these fields in production.** New-member
  registration and verified reconciliation of historical rows are integration
  tasks; never enable a new writer alongside the legacy pipeline blindly.
- Review TTL is not delivery TTL. Legacy 180-minute preview/outbox rules and
  existing Run freshness are unchanged. Explicitly approve their coordination
  before attaching the new delivery path; do not silently extend notifications.

## Stage 3 — mixed-source evaluation ledger and shared quota

`continuation_ledger.py` stores one immutable evaluation per current host Run
in `worker_cycle_runs.metrics.llm_reranking`, with the existing version and
reservation format. No extra Queue, Batch or Evaluation table. A member's
`opportunity_evaluation_id` points to that host Run UUID; `request_id` is the
separate provider-attempt reservation identity. The member's original `run_id`
never changes. Origins record original times, source Run, evidence hash,
revision and predecessor. The actual request is not persisted; its canonical
hash and candidate mapping are persisted. A new host must not already have a
legacy or continuation LLM record. A future dispatcher must choose one path,
not evaluate both paths in the same Run.

- `begin_write()` shares advisory lock 730046; `reserve()` uses the existing
  V5.1 request contract and reserves all members plus the first attempt in one
  transaction. `complete_reply()` calls the unchanged `reranker.assess` and
  atomically completes the attempt/result or reserves the next attempt.
  These primitives never commit or dispatch. The caller must commit once and
  confirm ownership, immutable scientific evidence, TTL and provider day
  before external dispatch. No transaction across HTTP/sleep. A rediscovered
  reservation is not a dispatch ticket. `mark_unknown()` is explicit stopped-
  owner reconciliation, never an automatic retry.
- Previous attempts are derived from predecessor records and cross-checked
  against saved counts. Each attempted batch charges every member. A prior
  valid or unknown result cannot authorize a successor. `remaining_models()`
  is a preselection hint to avoid including an exhausted member; actual
  reservation repeats the checks. The integration must filter ineligible
  members before the shared Top-30 and ensure a common available model.
- Each evaluation keeps the 3+2 policy. Default cumulative budget per member
  is three primary and two reserve attempts across evaluations. An explicit
  **draft** `extra_attempts=0..2` can be set only at a member's first reservation;
  default zero; no automatic recovery quota increase or reset. Nonzero allowance
  requires separate owner approval. With zero, a fully exhausted member
  cannot make a new request. An early known failure may use remaining capacity
  next cycle. Timeout does not guarantee external non-execution; all attempts
  are charged. Unknown crash/commit outcome never grants a successor.
- `provider_budget.py` is the common RPD/RPM/input-TPM reader; the legacy
  `llm_tracking._quota()` delegates to it. Same local caps, Pacific day, legacy
  ledger compatibility and conservative byte bound. It also scans recently
  updated host rows so long cycles are counted; keeps the 128-row fail-closed
  limit. A pending completion must match exactly one existing reservation.
  No provider quota API. External account usage remains unknown.
- No valid-result replay, live permission, notification reservation or delivery.
  Final results are terminal. Raw ad descriptions, raw responses and API keys
  are not persisted by these new primitives. The future driver must preserve
  fixed provider diagnostics, elapsed time, and all existing pre-dispatch guards.

## Stage 4 — new Reference versus retry

`continuation_reference.load_current()` uses the existing signed Reference
loader, explicitly pinned Release parser and fingerprint-checked Worker market
SQL reader. A NEW evaluation uses the **current host operational day**, not the
source Run day; the evaluation cutoff must not precede the host start. No
latest-file discovery, automatic price publication or stale fallback. Reference
creation and Release publication must be no later than the new evaluation
cutoff; age, year, receipt, source commit, quality flags, exact-key fingerprints
and global release date retain the existing checks. `00:00` retains the current
operational-day rule; schedule version changes are a later stage.

The immutable stamp stores Reference version/checksum/source/cutoff, Release
identity/pin hash/date, scope hashes, price/history evidence hash and deadlines.
`reload_frozen()` must reproduce the same stamp for an already reserved request;
any changed Reference, Release or price evidence blocks that request's retry or
acceptance. A known failed evaluation may have a NEW successor on a later Run
with a different valid stamp and rebuilt scientific evidence; original expiry
and attempt history stay unchanged. No refresh of an old accepted decision.
The read-only market transaction is closed before the caller's write phase.

## Acceptance and remaining integration

The isolated state/ledger/reference metadata tests use synthetic SQLite with
an additive-column projection and synthetic assessed results. Integration tests
also exercise the actual request builder/Validator, legacy quota entry point
and market SQL reader; the signed bundle loader is mocked in the latter test,
with existing signed-reference tests still required. Run full isolated suite
and separately approved disposable PostgreSQL tests before activation.

Remaining: verified historical member reconciliation; bounded recovery in the
same crawl cycle; durable health evidence for partial members; canonical SQL,
null, dtype, order and actual scientific function parity on mixed cohorts;
locked recheck of all inputs before dispatch and result acceptance; one shared
Top-30, Top-15 and daily Outbox budget; notification expiry coordination;
crash/commit-ambiguity and PG migration/concurrency gates; eight-slot schedule
and reporting. Preserve all prior Run outcomes, no fake SUCCESS or health.

Rollback before integration: do not apply 004; the existing flow stays in place.
If 004 is later applied, disable future continuation without dropping populated
columns or rewriting historical evidence. After any new mixed-source ledger is
used, reverting to the old start-time-only quota reader needs a separate review:
it can miss reservations in long host cycles. No production migration/deploy.

## Stages 5/6 — preparation path (not activation)

The next commit adds `continuation_recovery.py` and `continuation_cohort.py`.
The explicit `WORKER_OPPORTUNITY_PREPARATION_ENABLED` flag defaults to false.
Keep it false outside isolated acceptance. Its preflight requires tracked runs,
processing tracking, fresh-first, extraction health, enrichment, opportunity,
Shadow, migration 004, and LLM/send/fallback disabled. It cannot be used to
activate Stage 7. It initializes only genuinely new members in the atomic Raw
insert; no historical NULL backfill. Unknown membership commit stops the child.

Within the existing child: fresh processor -> canonical finalization -> bounded
old-member selection -> recover eligible pending Raw rows -> one mixed-cohort
preparation -> normal bounded backlog. `WORKER_RECOVERY_MAX_BATCHES` defaults to
2 (0..1000, product with batch size <= 20000), count only. Old selection and
processing use the same fixed set, ordered by expiry then token. One token is
attempted at most once in that pass. No timer, additional job/process, or new
schedule. Ordinary backlog excludes unexpired open continuation members and
reserved members so that it cannot lose extraction evidence. Expired and final
members still use canonical backlog processing if needed.

A durable host `continuation_recovery` marker precedes recovery; same-host replay
is refused. Source Runs must have verified complete crawl/count, compatible
trigger and schedule, naturally finalized processing evidence, and acceptable
health. Partial source Runs are allowed; a broken member is excluded, not a
reason to invent SUCCESS. The original source status, processing summary and
historical member processing_status are unchanged. Only supplemental per-token
`continuation_member_health` is appended after a positively acknowledged terminal
processor outcome, with recovery host, original source, observed timestamps and
health. Missing/critical health or ambiguous canonical outcome is blocked; raw
flag -1 is never reset. A crash after canonical commit but before health proof
is conservative: no opportunity authorization from the flag alone. No automatic
reconstruction of lost evidence, no baseline sample from recovery.

The mixed snapshot reads the actual shared canonical SQL projection once (no
per-source dataframe concatenation), checks source ownership, Raw/Processed
provenance, member health, dtype/null/order, and locks and rereads the snapshot
before committing member decisions plus `continuation_preparation` atomically.
The existing `enrich_listings`, Detector candidate projection and `shortlist`
are reused. One shared Top-30, no new scientific rule/fit. An old pending ranking
member is re-evaluated with the current host's valid Reference; cumulative
remaining-model budgets are checked before the shortlist. Local/comparable
market queries can exclude the full mixed cohort to avoid self-comparisons.
A reference failure leaves unfinished ready members retryable. The result is
preparation evidence, not an LLM reservation or a notification. A corrupted
schema/whole-cohort contract or critical source health can still block work;
this is deliberate fail-closed behavior.

Acceptance pending: the full-checkout tests in
`test_opportunity_continuation_science.py` compare the real scientific functions
on a union and source slices and exercise the real SQL projection, processor
recovery and backlog exclusion. The isolated state/ledger/reference and new
SQLite preparation contract tests ran in a partial checkout; full scientific
and PostgreSQL integration are NOT established. No production migration,
external API, or activation. Stage 7 still needs a dispatch driver, common
available model selection, locked input/Reference recheck before reservation and
response acceptance, comparable-market exclusion at dispatch, Outbox linkage,
expiry policy and shared notification caps. Do not enable preparation on a live
worker merely because the code is committed. A historical legacy member requires
separately approved reconciliation; disabling the flag does not backfill or reset
any member state. Keep prior operational evidence for rollback.

## Stages 7/8 — opt-in mixed Shadow and versioned schedule

The new continuation_dispatch driver runs only inside the same existing child,
after committed preparation, with WORKER_OPPORTUNITY_PREPARATION_ENABLED,
OPPORTUNITY_LLM_ENABLED and OPPORTUNITY_LLM_PROVIDER_APPROVED explicitly true
and Shadow true, send/fallback false. The flag is still off by default. Previous
Stage 5/6 preparation records lacking the new full-science hash are deliberately
not dispatchable. No historical NULL state backfill or automatic reservation replay.
Apply migrations 004 and 005 only after separate approval and disposable PG tests;
005 is additive to the already committed 004, not a rewrite. Preflight checks both.

One mathematical top-N over the mixed cohort. If cumulative remaining-model
sets have no intersection, retain the model covering most of top-N (primary on
tie), defer incompatible members without promoting lower ranks or resetting
attempts. Budget exhausted members fail closed. No grant beyond existing 3+2.
Rebuild all originally ready science rows, exact dtype/order/evidence hash,
watchlist, candidate inputs, prices, pin and group context before reservation
and after each response; compare the canonical snapshot and reread market
evidence under locks before the corresponding ledger commit. Comparative market
is read once, excluding the full preparation cohort. Every dispatched attempt
requires its own confirmed durable reservation, no transaction across HTTP,
backoff or automatic rediscovery. Unknown transport outcome is terminal across
evaluations and is not retried by the mixed driver. Provider errors, quotas,
timeouts, cumulative model budget, original member expiry and frozen Reference
remain bounded. A changed input after response cannot be accepted as VALID.

The existing Outbox selector is shared by the mixed and legacy Shadow previews
and live legacy reserve. Shadow simulates the 15/30 cap across the operational
day from exact prior selected token evidence. It does NOT insert into
notification_outbox, reserve live quota, send, or authorize delivery. Historical
previews lacking exact token evidence fail closed, not zero. Mixed cards use
the stored review expiry (normally 24h); legacy cards retain 180m. Result and
preview are stored atomically with the member states. Mixed LIVE reserve remains
explicitly prohibited pending separately approved live evidence verification,
availability and delivery tests. Manual runs do not generate notification previews.

WORKER_CRAWL_EIGHT_SLOTS_ENABLED defaults false. When true, use Tehran
03/06/09/12/15/18/21/00 (next midnight closes previous operational day).
The scheduler remains serial, no additional recovery job. At shared due times,
03 Estimator and 06 Update Main register before crawl. Maintenance times are
unchanged. Long jobs may delay or miss a due slot; no parallelism/catch-up is
added. The existing scheduler requires runtime local time Tehran; eight-slot
registration additionally refuses untracked or offset-mismatched runtime.
Turn on at a clean operational-day boundary, after previous closing Run.
Each Run records its schedule version; historical v1 rows remain readable,
v2 can recover verified v1 members, mixed-version daily reporting is refused.
Rollback: disable the new flags and stop/restart the scheduler only after
operator approval; never delete existing ledgers, member states or outbox rows.
The real scientific equality, full regression, PostgreSQL, network-free
integration, and forward Shadow acceptance are still required before activation.

## Recovery hardening after stages 7/8

Owner-approved allowance: first reservations now freeze two extra attempts.
Only a verified successor after five previously charged base attempts may
spend this allowance; same-evaluation retries cannot borrow it. Existing
zero-allowance records are not silently upgraded. No reset, no extra grant
on successor, no cross-request replay of unknown outcomes. Model, global
quota, original expiry, Reference and response gates are unchanged.

Recovery Processor now writes supplemental member-health proof inside the
same per-token transaction as ProcessedListing and RawListing.is_processed.
The optional before_terminal_commit callback is used by both local rejection
and AI success paths. Callback failures roll back the entire token, and a
failed/unknown terminal commit stops the pass rather than setting Raw=-1 or
replaying. Source Run status and historical processing_status stay unchanged.
A subsequent Run can reuse proof even if the previous child stopped just after
commit. Previously lost evidence and stopped fresh-source Run reconciliation
are not silently reconstructed. Source metrics are updated once per recovered
terminal token; measure JSON write overhead in acceptance.

Run the existing isolated runner with --postgres against only the dedicated
loopback phase1a_test DB and limited role. New tests apply the actual 004/005
DDL in a disposable UUID schema and exercise reservation/completion races,
disconnect before commit, lost ACK, and atomic health rollback/commit. Real
scientific preparation under concurrency and PostgreSQL end-to-end acceptance
remain separate evidence gates. Do not claim PG PASS until executed.

The continuation projection uses a separate SQLAlchemy Table so schema
translation applies to PostgreSQL acceptance tests. Preflight checks the
mapped relation's validated 005 constraint, not hardcoded public in tests.

## Remote PostgreSQL acceptance (AsiaTech)

The dedicated test runner can now read PHASE1A_TEST_DATABASE_URL from the
project .env (an explicitly exported value takes precedence). It never loads
DATABASE_URL as a test fallback. For the existing remote-asiatech.runflare.com
endpoint run python -X utf8 tests/run_phase1a_tests.py --postgres
--allow-remote-postgres (one command). Loopback remains supported without the
extra flag. The database must be phase1a_test, with an explicit port and a
dedicated non-admin role. Only optional sslmode=require/verify-full is accepted.
Default libpq TLS negotiation is unchanged when sslmode is omitted; it does
not guarantee encryption. No other remote host, connection option, or database
is permitted. Python network blocking and exact libpq connection fencing remain.
The remote proxy can report a different internal server IP and port; actual
database/user and privilege checks remain mandatory before DDL.

The existing test database must have empty public schema. Grant the test role
CONNECT and CREATE on phase1a_test, plus USAGE and CREATE on its public schema
(needed for the existing literal migration test). No superuser, database/role
creation, replication or bypass-RLS attributes; no grants on operational DBs.
No automatic removal of pre-existing tables. No production migration/deploy.
