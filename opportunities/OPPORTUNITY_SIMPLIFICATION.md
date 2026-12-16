# Opportunity simplification — 2026-12-15

Owner-approved contract: this is an administrator-reviewed recommendation system,
not a trade execution system. Published Worker prices are trusted. This document
supersedes the manual pin/receipt/age and old preparation-flag clauses in the earlier phase documents.

## Reference lifecycle

- Enable the existing `WORKER_REFERENCE_EXPORT_ENABLED` and configure the existing
  `WORKER_REFERENCE_CACHE_DIR` to an absolute, writable, persistent directory.
- Update Main keeps its original scientific fit, database commits and verification.
  Only after success does it serialize and verify the existing reference, fsync a
  temporary file, and atomically replace `current_reference.json` in that directory.
- Failed fit, verification, serialization or replacement leaves the previous current
  file untouched. A directory fsync failure after replacement is logged as durability
  uncertainty; the complete, checksummed file remains readable while visible.
- Enrichment automatically reads that file, without another fit or Django query.
  Missing/corrupt, incompatible schema/runtime/year or future files block only
  opportunity evaluation. No reference age deadline or required commit SHA.
  Do not auto-discover older orphan/versioned files. Existing versioned files are
  not deleted; the first successful Update Main after rollout creates the current file.
- Keep one Update Main writer. At the shared 06:00 slot, the existing serial
  Scheduler registers Update Main first and waits for its subprocess before Crawl.
  Separate schedulers or manual overlapping invocations are not covered by that guarantee.

## Market and ranking

- Read the exact Worker `estimator_pricesurface` cell directly. No release pin, no
  audit re-approval, no same-day requirement, no maximum surface age, no prior
  fingerprints. A still-published older cell is valid. The existing detector
  retains exact-key, ambiguity, reliable/non-factory, sane prices and economic rules.
- Read group history only after final shortlist selection, for the selected
  groups and matched snapshot dates. A missing, oversized or failed history query
  leaves descriptive context unavailable without vetoing an otherwise usable cell.
  The daily report lists recorded shortlist snapshot dates, not a Release pin.
  A real release timestamp is no longer asserted for local-market overlap diagnostics.
- The observed cell and economics are recorded with the original shortlist. A
  change to the surface during ranking does not block the valid LLM response or
  known-error retry. A later evaluation reads current prices again.
- Retain canonical/health/scientific reference consistency, watchlist, member
  TTL, provider quota, request identity, ownership, no replay and Shadow-only gates.
  Old prepared v1 reports are not replayed with the new v2 contract.
- No changes to Estimator, model algorithms, Writer or existing crawl/maintenance schedule times.

## Single opportunity switch

- `OPPORTUNITY_ENABLED` (default false) is the only master switch for automatic
  opportunity work. True requires the existing tracked/fresh-first/health/enrichment
  prerequisites and migrations 004/005; invalid configuration still fails preflight.
- True initializes opportunity membership atomically with new Raw rows and runs
  bounded Recovery and mixed preparation after canonical finalization. Gemini
  dispatch still requires the existing LLM enable/approval flags. If it cannot
  start, or ends without a valid result after permitted retries (up to 3 primary
  and 2 reserve attempts), use the economically qualified, unexpired members of the recorded
  mathematical shortlist in its existing order. No lower-ranked promotion.
  Scientific/health changes, uncertain database ownership/commit or expiry do
  not authorize delivery. Invalid LLM settings preserve the mathematical
  shortlist; an invalid delivery cap disables delivery. A zero cap remains zero.
  The provider ledger retains actual attempts and FAILED or SKIPPED_PROVIDER;
  fallback_ids identifies mathematical decisions. The same Outbox and Shadow
  preview apply to both results; mathematical members become terminal DECIDED.
  A verified member with exhausted provider attempts still participates in
  the mathematical top-N; an unverified predecessor remains excluded.
  The existing ledger is the sole authority for the provider budget. If the
  full shortlist cannot share a permitted provider model, use the mathematical shortlist for fallback without promoting lower ranks.
  Backlog excludes unexpired open and reserved opportunity members as before.
- False does not create opportunity membership, run Recovery or evaluate opportunities.
  Canonical crawl/processing and configured backlog/reporting continue normally.
  Old pending Raw rows may be processed by generic backlog while off, without
  Recovery-specific evidence. Re-enabling is not a pause/resume guarantee: existing
  TTL, provenance and ownership rules apply, with no reset or backfill.
- No automatic legacy same-run evaluation path. Legacy functions remain
  for isolated tests and historical compatibility; the Prompt smoke fixture still
  exercises those direct functions, not the scheduled mixed path.
- `WORKER_OPPORTUNITY_PREPARATION_ENABLED` is removed and ignored by runtime.
  On rollout check the master switch explicitly: a previous true/false combination
  will now select the mixed path, not the legacy path. Remove the obsolete setting
  only in a separately reviewed deployment.

## Execution cost and integrity

- Before Enrichment, match stored brand/model pairs against the configured watchlist (including names resolved from existing ID-only rules). Rules with unresolved or inconsistent catalog identity are skipped individually with a warning containing the 1-based rule index; valid rules still run. Malformed JSON or invalid rule fields remain configuration errors. Excluded members receive WATCHLIST_NO_MATCH. Copy, variant, year, mileage and city restrictions are still checked after Enrichment. Scientific uncertainty (condition/variant conflicts, copy review, mileage diagnostics, missing severity) is a warning, not a separate veto. Use the existing valid enriched labels for the exact Surface cell; missing key fields still block pricing. Invalid raw copy values still block because enrichment may default them to original. Cleaner price/age limits are not repeated by the detector; its cash-sale and explicit business exclusions remain.
- Enrichment and Detector run once for the matching subset of each prepared cohort. Preparation records
  a streaming fingerprint of ordered canonical values, display/health evidence,
  original membership and the configured watchlist. Initial dispatch rechecks
  that fingerprint and the original member state; retries/replies compare the
  same exact input snapshot. The preparation's digest is recorded with its
  completion marker so changed stored results also block authorization.
- Decode and validate the Reference once at preparation. Dispatch and retries
  verify the exact bytes of the already validated current file with a bounded
  streaming checksum. A replaced, corrupted or missing file blocks authorization,
  including when only its serialization changed. No age or release pin is added.
- Preparation calculates intermediate member transitions in memory and persists
  the same final state and revision with one exact CAS UPDATE per changed member.
  Recovery post-commit proof reads are grouped by batch and source, not per token.
  The original per-token atomic canonical/health witness is retained: batching
  those writes would break the existing crash-recovery contract.
- Legacy direct fixtures remain isolated from scheduled execution. Preserve
  historical report readers and Prompt smoke tools rather than remove their
  dependencies as part of this operational refactor. No new schema or ENV.

## Failure isolation after canonical finalization

- Ordinary Recovery selection/read or mixed preparation failures roll back the
  remaining opportunity transaction and recheck canonical backlog ownership.
  The child skips LLM for that pass and may proceed to the existing bounded
  generic backlog. Already committed canonical results remain unchanged.
- Preserve the full selected recovery scope in the backlog exclusion set,
  including when a later preparation fails or an old member expires mid-pass.
  Open/reserved members remain protected by the existing selector.
- Lost/unverified host ownership, replay attempts, missing atomic terminal proof,
  unconfirmed rollback/commit, or an exception escaping the recovery processor
  still stop the child. No second recovery/dispatch, automatic reconciliation,
  state reset or fabricated preparation result is persisted. A confirmed STARTED
  marker remains as evidence; later eligible members follow the existing rules.

## Live Bale and daily reporting (development, default off)

Live authorization is a separate, newly sealed result, not a rewrite of the
scientific Shadow evaluation or canonical Run. At LLM reservation capture the
explicit current delivery intent bound to the approved numeric destination and
attempt. On VALID completion or a newly verified mathematical fallback, seal the immutable result and per-token
canonical evidence in that same commit. Historical Shadow results without that
seal are never reserved. At reserve/claim verify the original owner, exact
preparation, DECIDED member revision, first-seen/expiry and current canonical
inputs/health. No reread of prices, Reference or new LLM call just to deliver.
A changed candidate is withheld; no reranking or fabricated live approval.

Configuration (values below are safe defaults; do not activate without review):

    BALE_ENABLED=false
    BALE_BOT_TOKEN=<secret>
    BALE_CHAT_ID=<approved numeric admin group>
    OPPORTUNITY_SHADOW_MODE=true
    OPPORTUNITY_SEND_ENABLED=false
    DAILY_REPORT_ENABLED=false
    DAILY_REPORT_SEND_ENABLED=false
    DIVAR_HEALTH_ALERT_ENABLED=false
    DIVAR_HEALTH_ALERT_SEND_ENABLED=false

For report-only use both DAILY_REPORT flags and BALE_ENABLED; leave opportunity
Shadow on. For critical pilot use both health-alert flags and health monitoring
and BALE_ENABLED. For live opportunities explicitly set SHADOW_MODE=false,
OPPORTUNITY_SEND_ENABLED=true and BALE_ENABLED=true, in addition to the existing
master switch. LLM enable/approval controls only provider access. Shadow or
invalid delivery settings cannot turn a past result into a live one. The
automatic fallback uses the same delivery gates, 15/30 caps and deduplication.
Bale identifies fallback as علمی و ریاضی, without model name, AI score or
invented reasoning. No schema change beyond existing migrations 003–005.

Serial notification maintenance child every minute only when at least one
delivery capability is requested. Existing crawl/estimator/Update Main slots
are unchanged; a long serial job can delay notifications and a notification tick can delay a due job. At most six dispatch attempts per tick across all days, plus bounded getChat checks. At most bounded recent
days per pass; no older catch-up opportunity creation. The closing Run is part
of the previous Tehran operational day; close once after terminal midnight Run
and eligible opportunity dispatch, or after a 90-minute grace deadline even
if all slots were missed. Reports remain pending for 24 hours; critical alerts
for 3 hours. Distinct existing CRITICAL causes deduplicate per day with a 6-hour
cross-midnight cooldown. No recovery/normal alert; normal/warning status is in
the daily report. These time/cooldown defaults require owner review. Existing
15/30 reservation caps, immutable member TTL, 90s lease and explicit retry-only
policy remain. Expired/unknown messages never replay; no refund. Only verified
admin-group getChat responses permit transport. No credentials or payloads in logs.

Report adds actual confirmed post-canonical Recovery and generic Backlog counts,
fresh/recovered shortlist and validated ranking counts, and late previous-day
completion count when closure evidence exists. Unknown counts stay unknown.
Processor token/cost and exact underlying HTTP attempt counts are not collected.
Report records delivery counts at closure, not future final delivery status.
A configuration change requires restarting the old child/scheduler; disable all
send flags before rollback and retain Outbox and historical reservations.
No direct live API test, production migration or deployment authorized here.

## ENV changes

Remove the following obsolete settings from the next reviewed deployment
(the branch itself makes no changes to deployment configuration):

- `OPPORTUNITY_RELEASE_PIN`
- `WORKER_ENRICHMENT_RECEIPT`
- `WORKER_REFERENCE_RECEIPT_KEY`
- `WORKER_REFERENCE_SOURCE_COMMIT`
- `WORKER_ENRICHMENT_SOURCE_COMMIT`
- `WORKER_ENRICHMENT_MIN_CUTOFF`
- `WORKER_ENRICHMENT_MAX_AGE_MINUTES`
- `WORKER_OPPORTUNITY_PREPARATION_ENABLED`
- `OPPORTUNITY_MATH_FALLBACK_ENABLED` (removed; fallback is automatic)

Two new independent default-off send flags (DAILY_REPORT_SEND_ENABLED and DIVAR_HEALTH_ALERT_SEND_ENABLED); existing BALE credentials/gates are activated by code only. No new DB schema. All other feature flags remain unchanged. Keep delivery
disabled until a separate reviewed activation. Rollback uses the prior code and
its prior configuration; the new current file does not replace old versioned files.

## Acceptance

Run the isolated existing suite:
```bash
python tests/run_phase1a_tests.py
# Optional, only with the approved disposable PostgreSQL test database:
python tests/run_phase1a_tests.py --postgres
```

Check automatic reference replacement/restart, failure retention, corruption and
schema guards; direct reads of older/changed prices, no-surface and ambiguous-cell
decisions; valid LLM response when a surface changes during transport; canonical
input changes still refused; quota and ownership/recovery regression.
Also check the single master switch with the removed flag unset or contradictory,
preflight prerequisites, atomic member registration, disabled-mode backlog and
independent LLM approval. No production crawler, estimator, Gemini or Bale call
is needed for these tests.

## Integration review guards

Delivery intent/seal or preview failures cannot prevent committing a valid
scientific evaluation. Missing or partial delivery metadata is never sendable.
Default Shadow does not load the live delivery path from LLM or health hooks.
Recheck the terminal host contract after an ordinary preparation/recovery
failure before generic backlog; mismatched canonical/member state and CAS
failures remain unsafe, not ordinary read errors.
