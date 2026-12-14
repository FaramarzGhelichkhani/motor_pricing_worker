# Provider access policy: primary-three-reserve-two-v2

Owner-approved: up to three primary attempts in one Run, then up to two reserve
attempts for provider-access failures; direct reserve for confirmed daily quota.
A local daily count includes every durable reservation, including unknown
usage. Primary success ends the batch. Refusal, MAX_TOKENS, invalid schema,
rank or coverage do not constitute an inaccessible model and are not retried.
A reserve access failure can retry once, unless daily quota is exhausted.
No math fallback or live delivery authorization. Same API key, same approved
models and scientific inputs. Active prompt V5.1. Per-request timeout is 150
seconds. No explicit output-token cap in the request or local usage rejection;
provider finish status, JSON size/schema/text limits and usage monitoring remain.

Structured HTTP status, quota dimensions, explicit high-demand phrases and
network exception classes distinguish failures. Unknown 503 is not labeled
HIGH_DEMAND. Only known generic message text is retained; arbitrary error text,
credentials, raw exception and response headers are not dumped. The attempt
ledger stores fixed diagnostic code and HTTP status when present.
No change to the response schema. No database migration.

Minute request/token caps and freshness override retry count: initially blocked
RPM/TPM => no call; during retry, bounded wait and recheck, no bypass.
An exhausted local RPD or verified provider daily request quota immediately
selects reserve if its own quota allows (a quota reached during a retry is
discovered at its next reservation check). Backoff: 2 then 4 seconds on primary, 2 seconds on reserve; 61 seconds
for generic/request-minute/token quota failures. At most one extra 61-second
wait per next reservation if local rolling limit is blocked. No DB transaction
spans waits or network calls. Every next request repeats scientific and ownership
checks, and is durably reserved before transport. Process interruption,
ambiguous reservation commit or changed evidence never restarts the batch.
Unknown transport outcome with the process still running may consume real
provider quota; each retry is separately counted and never produces two results.

Test suite uses separate disposable ledgers and waits 61 seconds between live
children. Two-case final suite: max 10 provider attempts. All six: max 30
across both models, at most 18 primary and 12 reserve (external usage unknown).
Never replay a prior batch automatically. A final failed access attempt stops
the suite. A successful recovery from non-daily access failure can continue;
daily rejection stops the suite even when reserve succeeds, to avoid losing
daily-block information between disposable ledgers.

Old v2 ledger records (unversioned 1+1 and primary-three-v1 3+1) remain readable.
New records persist model roles, policy and up to five reservations. A rollback
to the previous code with recent five-attempt records fails closed in its quota
reader; do not delete or rewrite
ledger records. Wait for the old reader's scan horizon to pass or use a
separately reviewed compatibility rollback. Full isolated regression and
explicit disposable PostgreSQL remain acceptance gates.
