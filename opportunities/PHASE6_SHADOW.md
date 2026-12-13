# Phase 6 — approved reranking redesign (Shadow only)

This owner-approved redesign supersedes Phase 6 v1's selected/rejected and
micro-USD prototype, and the corresponding Phase 6 clauses of Master Plan
v1.1.1. Phase 7 delivery and day closure are unchanged and not implemented here.

## Configuration (defaults; no production environment changes)

- OPPORTUNITY_LLM_ENABLED=false
- OPPORTUNITY_LLM_PROVIDER_APPROVED=false (explicit activation on a verified
  non-billed Gemini Developer API project, not inferred from an API key)
- OPPORTUNITY_LLM_MODEL=gemini-4-hydrogen
- OPPORTUNITY_LLM_FALLBACK_MODEL=gemini-3.8-flash
- OPPORTUNITY_MAX_CANDIDATES=30 (1..30, subset of Phase 5's math shortlist)
- OPPORTUNITY_MAX_PER_RUN=15 (0..15, Shadow preview only)
- OPPORTUNITY_MATH_FALLBACK_ENABLED=false, OPPORTUNITY_SEND_ENABLED=false

Processor's MODEL_NAME and credentials behavior are unchanged. The new
adapter uses the existing GEMINI_API_KEY on the same Developer API project;
no key rotation, paid model, Decision API, Vertex, tool or extra token-count
request. The provider-approval flag is an operator assertion; the API cannot
prove billing is disabled. No live call is authorized by this development.
The two approved models have RPD=20, RPM=5, TPM=250000 each per user's dashboard.
They use one bounded batch per Run; a second attempt is permitted only on
explicit model-specific Free Tier request-count quota rejection. If local RPD
or RPM is already exhausted, use reserve directly. Generic 429, TPM, unknown
transport result, Timeout, refusal, truncation or bad rank never trigger
failover. No sleeps, Redis, new tables or SDK upgrades. SDK 2.4.0 options:
attempts=1, redirects disabled, request timeout 60s, max_output_tokens=16000.
Local UTF-8 byte limit 120000 including schema/margin is an approximation,
not exact tokenizer or provider usage. The local minute counter uses the
reserved bound or greater known prompt usage. Google's quota is authoritative;
external consumers are not measured. SDK timeout is per request, not a
guaranteed process-wide wall deadline; elapsed over-limit results are rejected.

## Input and output

Exactly the owner-approved identity/text, four structured condition fields,
seven flags, six economic fields and seven market fields, plus opaque
candidate/group/year/exact IDs. No math rank, structured city/district, URL,
canonical token, diagnostics or Estimator quality metrics in the request.
Candidate order is deterministic token hash, not the original math order.
Known literal city/district names are removed from bounded title/description
(best effort; no guarantee of all location variants in free text). Text limits
300/2200 UTF-8 bytes, preserve head/tail. No raw payload.
Group market from the pinned history statistics: total_samples,
samples_last_month, price_p50 as group_median_toman (all years/mileage/condition).
No group time trend, quantile endpoints or MAPE in the prompt.
Same-year/exact 30-day observation from current canonical processed labels,
same city, valid real price, non-installment, valid scientific labels, prior
raw first seen and processed creation strictly before Run start, exclude all
current Run members. One extra bounded SELECT for the submitted candidates;
max 10000 rows transferred; group once in Python, median by year and exact
cell. Zero and unknown distinct; query failure/overflow => nulls. Market
context is historical and not independent price validation, liquidity or
sales evidence. No re-fit, no query per ad; the optional old Phase 5 market
experiment remains separate (default off). Recheck of price/cohort does not
repeat the new market query; stored context is bound to the request hash.

Pydantic schema (Gemini response_json_schema) and strict local JSON validation:
every submitted ID exactly once, ranks 1..N, integer score 0..100 descending
with ties allowed, risk LOW/MEDIUM/HIGH/UNKNOWN, short Persian opportunity
and ranking reasons and at most five bounded warnings. No price/spec edits.
Reasons are model narratives, not mechanically verified facts or a delivery
authorization. Retain all rankings, not an LLM veto or forced selection.
Report preview takes first min(N,max_per_run). Score is batch-relative, not
calibrated or comparable across models/runs. Phase 7 must use authoritative
evidence for prices and link, escape narrative strings, apply all delivery
gates and max 30 per operational day. District, URL, discount to floor,
estimated_mape_pct (error, not confidence), reliability_tier are stored outside
LLM input; score and rank are in decision. No Bale calls in Phase 6.

## Durable evidence and failure behavior

Existing worker_cycle_runs.metrics.llm_reranking v2 only. One global short
advisory lock (namespace 730046, key 0) for our reservations/updates, SQLite
BEGIN IMMEDIATE in tests. Read at most 128 recent Run ledger rows, accounting
for the 180-minute Run TTL around Pacific midnight; malformed/legacy ledgers
fail closed. Count every reservation including UNKNOWN, no refund. Pacific
day and rolling minute differ from Tehran operational day. Persist per-model
attempt, timestamp, input byte bound and unknown usage BEFORE dispatch; second
reservation includes the confirmed first quota error. No DB transaction spans
the API. Commit ambiguity or crash after reservation => no replay; final
result reused as historical record. Recheck exact Phase 5 inputs, pin,
Reference, Watchlist, canonical snapshot and deadlines before reservation,
failover and accepting valid output; no price locks held across transport.
Previous Phase 5 results without a v2 marker can be evaluated normally; old
v1 LLM markers are not replayed or silently converted. All authorization
fields remain false. Descriptive paired comparisons only (math, math+local,
hypothetical HIGH-risk veto, full rank and top preview); no math fallback.

## Review gates

Run the isolated tests/run_phase1a_tests.py baseline, full SQLite and
explicit disposable PostgreSQL suite. Mock the pinned SDK at the HTTP layer
to verify provider serialization, no retries/redirects, finish status and
structured quota error shape before any separately approved live API test.
Benchmark the single added market SELECT (including actual database plan)
and peak memory. Exact production quota, billing, schema acceptance, semantic
quality in Persian, report retention, forward Shadow and independent review
remain activation gates. No production writes, migrations or deployments
are part of this phase.
