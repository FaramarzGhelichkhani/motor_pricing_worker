# Phase 5: manual Shadow contract

> Historical phase record: the owner-approved simplification in [OPPORTUNITY_SIMPLIFICATION.md](OPPORTUNITY_SIMPLIFICATION.md) supersedes manual Release Pin, signed Receipt, source-commit and reference age requirements. Other accepted scientific, tracking, quota and Shadow constraints remain.

This version adds no live activation, automatic release discovery, network,
canonical writes, model fit or migration. The existing single writer gate
applies. `OPPORTUNITY_ENABLED` and `OPPORTUNITY_LOCAL_MARKET_ENABLED` default
to false; `OPPORTUNITY_SHADOW_MODE` defaults to true. A send-enabled or
non-Shadow configuration is refused. Run Tracking, Processing Tracking,
Extraction Health and Enrichment must produce the required durable evidence.
The report stays in `worker_cycle_runs.metrics.opportunity` and evaluation
status stays BLOCKED. The v3 Enrichment evidence adds only the existing
Condition Builder's engine/accident severity columns; v2 is not replayed.

## Watchlist

`OPPORTUNITY_WATCHLIST`: JSON list, empty means no candidates. Example of
syntax only (not a real selection):

```json
[{"motorcycle_model_id":7,"model_variant":"DEFAULT","is_copy":0,"year_min":1402,"mileage_max":20000,"cities":["تهران"]}]
```

Identity is resolved using the pinned Reference. Within a rule, constraints
are AND; between rules, OR. Optional null means unrestricted; DEFAULT is a
real variant. No early scientific filtering or approximate match is used.

## Release pin (experimental, operator-supplied)

`OPPORTUNITY_RELEASE_PIN` is a JSON object with the following fields:

- `release_id`, `audit_run_id`, `writer_run_id`, `audit_sha256`, `audit_status`
  (`published`), `quality_approved`, `publication_attempted`,
  `publication_success` (all three true).
- `date` (ISO operational day), `algorithm` (exact History algorithm),
  `price_unit` (`TOMAN`), `published_at`, `expires_at` (aware ISO times).
- `key_fingerprints`: mapping from `market.key_id(exact_key)` to
  `market.fingerprint(cells, current_history)`, SHA-256 hex strings, max 2000.
  The exact key order is `detector.KEY`; is_copy in the key is Boolean.
  Cells use all columns in `market.S`, plus `snapshot_date` and
  `snapshot_algorithm` from the linked History. Current History rows use all
  columns in `market.H`. Serialize dates with `market.json_row`; the helper
  sorts rows by id and hashes canonical JSON. Empty cell lists may be pinned.

Expected fingerprints must come from an independently trusted, reviewed
inventory. Do NOT generate a pin from the same untrusted snapshot just read
by the evaluator, accept a discovered file as a pin, or automatically roll a
pin forward. The asserted audit/writer IDs are distinct fields, not proof
of linkage. The evaluator checks the global date, exact scoped fingerprints,
snapshot identity and unit assertion, but cannot verify the audit artifact,
automatic publication linkage or DB unit independently. Those are open gates.
A mismatched scoped fingerprint blocks the Run; unpinned keys abstain.

## Ranking and Local Market

Provisional Relative and Absolute paths follow Master Plan 9.2, with P<L
required in the shortlist; without-floor and Strict subset counts are
recorded for experiments. Rank by one exact relative discount ratio (same
ordering as log M/P), then gap and token, max 30. Statistical selection and
live thresholds are not calibrated or enabled. Existing scientific labels
are retained; clear severity 3 comes from the existing Condition Builder.
Broad review flags do not automatically redefine the labels. Document and
swap-only risk rules are intentionally limited to explicit evidence and
require a broader reviewed rubric before live decisions.

Local validation is disabled by default. It queries same-city exact current
canonical comparable labels, 7 days then 30 days for insufficient groups,
with at most two bounded queries. It excludes the current membership and
requires local raw observation and created time before Run start. Earlier
durable processing availability is counted separately; legacy availability
is unknown. Neither proves historical canonical values or independence from
training. All local results remain OBSERVATIONAL_ONLY, never authorization
for confirmation, fallback or sending. A provisional descriptive assessment
requires n>=10 and nonzero MAD. Store deduplicated minimal sample snapshots,
not full ad text. Timeouts and row cap do not grant confirmation.

Price and group history use one bounded repeatable-read read-only snapshot;
Local Market uses a separate read-only snapshot. Results are historical, not
an assertion that the mutable market still matches after Commit. Future
consumers must revalidate. Resource limits (2000 keys, 6000 price rows,
12000 history rows, 10000 local rows per query, 16 MiB report) are prototype
ceilings, not measured production resource budgets. No automatic replay.
