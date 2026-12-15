# Phase 7 — Bale & daily reporting (development / Shadow)

> Historical phase record: the owner-approved simplification in [OPPORTUNITY_SIMPLIFICATION.md](OPPORTUNITY_SIMPLIFICATION.md) supersedes manual Release Pin, signed Receipt, source-commit and reference age requirements. Other accepted scientific, tracking, quota and Shadow constraints remain.

Base: accepted Phase 6 0a39e644994bea00d548cfa18ca8cc09a5ef638b.
Owner approved the native text-card format, title "لیست فرصت‌های خرید در آگهی‌های دیوار",
and removal of mechanical-defect vetoes. No images, Mini App, Django change,
new dependencies, real Bale calls or real Gemini calls.

## Scope and policy changes

- detector v2: native severity 3 (engine/accident), explicit engine repair,
  and missing documents are review evidence rather than a veto. Exact
  "غیرقابل انتقال" still blocks; so do prior input, watchlist, price,
  installment, swap-only and scientific evidence gates. Missing severity is
  still unverified evidence. Economics and exact keys unchanged.
- Prompt v3 tells LLM to evaluate the repair opportunity and uncertainty, not
  add a fixed defect penalty. Existing full-list schema, quota and no-fallback
  behavior unchanged. Older Phase 5 evidence cannot be silently re-evaluated
  with the new eligibility policy. Historical Phase 6 ledgers retained.
- Master OPPORTUNITY_ENABLED now also gates automatic in-memory enrichment in
  main (previously independent there); reference export and health/report
  flags stay independent. Direct Phase 4 function remains independently testable.
- Render from immutable Phase 5/6 evidence, not new model output. Name as
  validated direct Divar link; missing/invalid links labeled unknown.
  All prices in million Toman, exact gap and mid/low discount, MAPE explicitly
  error (not confidence), rank/score, area, identity, year, km, reliability tier
  (not scientific condition tier), reason, risk and short native severe warning.
  The owner's native card does not display condition tier. No emoji. Calendar day shown as
  Gregorian ISO for now, slot Tehran. Card-boundary parts under conservative
  raw UTF-16 4096 limit; no truncation of whole selected candidates.
  Short reason and first warning only; full LLM evidence remains in metrics.
- Shadow previews: opportunity payloads inside metrics.llm_reranking.notification_preview
  for natural valid ranked Runs, no live quota; daily_report_preview only in
  terminal closing Run's metrics when DAILY_REPORT_ENABLED; optional critical
  previews from existing persistent-list checkpoint and final verified health.
  No real API traffic from these paths. No outbox writes in Shadow.
- Separate draft migration 003; no schema auto-create. Added selection_metadata
  JSONB on first part to retain exclusion counts even for zero-selection Runs.
  No automatic retention or data removal.
- Outbox primitives use a transaction-scoped day lock 730047, stable event key,
  all-part commit, global 15/30 caps, all committed statuses count through day,
  zero-decision terminal marker, token dedup, observed-age 180m limit.
  Claim and finalize with attempt CAS, network outside transaction. Explicit
  provider rejection with retry_after only; max 3 attempts and 90s lease are
  conservative development defaults, not accepted production settings.
  UNKNOWN never retried. Expired or disabled pre-network attempt terminal.
  Single serial Dispatcher required. No claim of external exactly-once.
  Daily capacity is 128 rows, including every part and terminal marker.
  Before DAY_CLOSED, admission leaves 31 rows for closure (one marker plus
  up to 30 report parts); reservation exceeding capacity raises
  DAY_LEDGER_CAPACITY without inserting any part. Closure checks the combined
  allocation atomically. After closure, independently authorized critical
  reservations may use remaining capacity, never exceeding 128. Existing
  over-capacity ledgers are not repaired or deleted automatically.
  Multipart events are grouped by their stable event_key without the final
  part-number suffix. Only the first unsent part can be claimed, and only
  if all earlier parts are SENT. RETRY_WAIT blocks successors, not unrelated
  events. FAILED, UNKNOWN, EXPIRED or CANCELLED predecessors cancel any
  still-active successors with PREVIOUS_PART_UNDELIVERED; SENT, SENDING
  and already-terminal rows are not rewritten. No quota refund or replay.
- Closure requires explicit deadline, separate report TTL, authorization and
  bounded Run reader. Creates DAY_CLOSED and immutable report parts (CANCELLED
  if disabled) together; no future reservation; all-missed day supported by
  the primitive. Report is a snapshot, unknown values are not invented as zero.
  Critical reserve accepts explicit incident identity, TTL and authorization;
  dedup within day, cross-day cooldown/recovery policy still open.

## Historical activation barrier (superseded for code development)

The later Live wiring in OPPORTUNITY_SIMPLIFICATION.md implements the dispatcher,
separate delivery authorization, group verification, closure and independent
send gates. Production acceptance and actual delivery remain separately gated.

## Deliberate activation barrier / remaining work

The current evaluation_status is BLOCKED and Phase 5/6 are SHADOW. No
production caller can manufacture a live authorization. Outbox reserve and
claim require explicit live verifier callbacks; closure and critical require
explicit authorization. These primitives are intentionally not connected
to a live scheduler or transport. The AUTHORIZED/LIVE values are a draft
interface only, not a change to the existing evaluation authority.
A concrete live ownership/release/reference/raw-age verifier and an approved
single dispatcher runbook must be supplied before activation. In particular:
- No catch-up job or dispatch hook has been added; missing-day closure is
  supported by the primitive, not automatically scheduled. Deadline, report
  and critical TTL, cooldown/recovery, daily quota no-refund policy and
  retry/lease policy need owner approval; current early critical previews do
  not send, and batch-level live critical checks are not wired.
- Approved admin group (not channel), destination binding and getChat
  verification, environment/secret mapping (BALE_BOT_TOKEN, BALE_CHAT_ID)
  and all send gates must be tested separately. The user tested the text
  format in Django earlier; no live test performed here.
- Daily report uses available Run metrics: processor token/cost and exact API
  request counts are not collected; late-day audit/next-day note, all-day
  automatic closure, definitive quota reporting after live activation,
  actual CPU/RSS and review with real forward data are open. Critical alerts
  are provisional health evidence, not proof Divar changed schema.
- Review actual PG migration, EXPLAIN, multi-session lock/claim/closure races,
  crash/commit acknowledgement ambiguity, configuration changes and rollback.
  No schema or scheduling changes in production. No fallback or canonical
  scientific writes authorized.

## Tests

Run the existing isolated suite (scrubbed environment, denied network):
    python tests/run_phase1a_tests.py --baseline
    python tests/run_phase1a_tests.py
For reviewer-owned disposable loopback PostgreSQL, as documented in the runner:
    python tests/run_phase1a_tests.py --postgres
Phase 7 fixtures use fake transport and synthetic live authorization; PostgreSQL
fixture uses the actual migration in an isolated schema. Test presence is not
evidence of execution. Report actual results separately.

Rollback: leave all delivery gates off, stop any future active dispatcher
before switching configuration, keep outbox/UNKNOWN and reservation history.
No merge/deploy/migration authorized by this branch.
