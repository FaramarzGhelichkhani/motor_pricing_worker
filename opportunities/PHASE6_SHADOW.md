# Phase 6 — structured LLM Shadow prototype

No provider has been selected or approved. No external API or credentials are
used by this phase. `OPPORTUNITY_LLM_ENABLED=false` and
`OPPORTUNITY_MATH_FALLBACK_ENABLED=false` by default. Even if LLM is enabled,
the existing main entry point supplies no transport/config, so it blocks
with PROVIDER_NOT_APPROVED. This is intentional, not a deployed LLM client.
The injectable interface is exercised with local fake transports; later
provider/model/pricing and activation need separate approval.

## Transport interface

`run_shadow_reranking(db, context, config=Config(...), transport=adapter)`
requires Shadow mode, sends/fallback disabled, and a complete Phase 5 report.
`Config` requires explicit model, input/output token ceilings, reservation
and day budget in integer micro-USD, timeout, and optional max_selected 0–15.
There are no defaults for model, rates, cost or provider. The byte ceiling
(including the response schema and 256-byte margin) is only a conservative
prototype input gate, not a proven provider tokenizer or billing bound.
The adapter must enforce its own approved worst-case billed input/output
(including hidden/reasoning tokens), total cost and hard deadline, use one
attempt, no tools, no redirect/retry/model fallback, and return `Reply` with
status, structured body and actual usage/cost if known. The elapsed-time
check after return is not a hard timeout and cannot stop a blocked adapter.
Do not connect a paid provider without verifying these contracts. A usage
or cost overrun discards the decision and blocks subsequent reservations
for that operational day. Unknown usage consumes the whole reservation.

## Evidence and privacy

Rebuild Phase 5 shortlist from current cohort, frozen Reference, Watchlist
and independently pinned Price/History snapshot before reservation and after
valid response. Check cohort under final row locks and release/reference/run
deadlines (180 minutes max); no fitting, Django reads, or canonical writes.
Market snapshots are historical and can change immediately after read. A
future consumer must revalidate freshness; cached results carry no authority.
Group context appears once per group. Provider gets opaque cNN/gNN IDs,
structured numeric identity, exact variant tokens, year, mileage, existing
condition/risk evidence and descriptive local/group metrics. All raw ad
text (including title/description), city strings, URLs, token/sample IDs,
arbitrary catalog text and free-form diagnostics are omitted intentionally.
This minimizes PII/prompt injection but limits qualitative risk review; a
reviewed sanitization policy is an open gate if text is later required.
No free-form LLM output is accepted or stored. Closed reason codes refer to
present evidence; selected/rejected partition the entire input exactly,
rank 1..n, max 15, with no price/label edits. Valid all-rejected is zero, not
failure. Invalid/partial replies have no veto or selection authority.

## Durable state and budget

`worker_cycle_runs.metrics.llm_reranking` (no migration). One request per Run,
logical ID, attempt=1, candidate mapping and hash, opportunity/input hash,
model/prompt/schema versions, ceilings and full reservation are committed
before adapter invocation. PostgreSQL uses a separate day advisory lock
(namespace 730046) and Run row lock; SQLite uses BEGIN IMMEDIATE in tests.
The ledger charges every prior reservation on the operational day, including
UNKNOWN, with no refund. It rejects malformed records, budget changes or
overruns, and more than 128 day rows. No transaction spans the adapter.
Reservation commit uncertainty means no dispatch. Crash after dispatch or
before result persistence leaves REQUEST_RESERVED with unknown usage; no
blind retry. Final commit uncertainty never triggers another call. Stored
VALID/FAILED/zero results are historical records; no automatic recovery.
All `evaluation_authorized`, `delivery_authorized`, `fallback_authorized`
remain false. Empty shortlist or zero selection limit makes no request.
Math, math+local, risk-veto and full rerank comparison sets are descriptive.
Independent Local Market confirmation and calibrated fallback are absent,
so fallback eligibility is empty even for classified provider failures.
No quota reservations for actual delivery (Phase 7), no notification.

Tests use fake providers only. The PostgreSQL advisory lock and ledger query
need real PostgreSQL integration review, as do exact model billing, hard
transport timeout, provider schema compatibility and production retention.
