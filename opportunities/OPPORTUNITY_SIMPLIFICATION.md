# Opportunity simplification — 2026-12-15

Owner-approved contract: this is an administrator-reviewed recommendation system,
not a trade execution system. Published Worker prices are trusted. This document
supersedes the manual pin/receipt/age clauses in the earlier phase documents.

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
- No changes to Estimator, model algorithms, Writer, scheduling or live Bale.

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

No new ENV or DB schema. Existing feature flags remain unchanged. Keep delivery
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
No production crawler, estimator, Gemini or Bale call is needed for these tests.
