# Opportunity prompt v4 — local review

This release changes only the qualitative full-reranking prompt and the response
contract (same fields). The durable ledger version remains
`reranking-shadow-v2`; its historical reservations are not reset. No estimator,
detector, canonical science, candidate limit, model, quota, scheduling or live
delivery policy changes. The existing renderer remains unchanged pending a
separate owner decision about full warnings/notification layout.

## Commands (from the repository root, virtual environment active)

```bash
python tests/run_phase1a_tests.py
python -X utf8 scripts/check_opportunity_prompt.py --case single
python -X utf8 scripts/check_opportunity_prompt.py --case mixed
```

The smoke harness is offline by default. It runs the existing SQLite integration
fixtures through synthetic processing finalization, enrichment, exact synthetic price
surface, mathematical shortlist, reranking and text rendering. Mixed cases cover
healthy ads with different economic advantages, incomplete documents, repair and
an instruction embedded in ad text. All data and references are synthetic.

Only after offline preparation succeeds, with the approved non-billed Gemini
project, verified local HTTP proxy and owner permission, run **one** chosen case:

```bash
python -X utf8 scripts/check_opportunity_prompt.py --case mixed --live --confirm-free-tier
```

For the previous single-candidate regression, choose `--case single` instead.
The script reads only the Gemini key and processor model from the environment or
local .env before isolating settings; it does not persist or print credentials.
The actual adapter/ledger is used on disposable SQLite. At most two provider
attempts are possible under the existing quota-only failover policy. The temporary
ledger cannot account for external or production calls: the provider's quota is
real. Do not loop or rerun blindly after an ambiguous response. No Bale delivery,
Divar requests or real database connections. The default local proxy is
`http://127.0.0.1:10808`; override with `--proxy` only for a verified local HTTP
proxy. The harness is not a production entry point.

## Acceptance and review

- The isolated regression must have no failures, errors or network attempts.
  PostgreSQL and POSIX-only tests require their existing separate prerequisites.
- Offline smoke must reach VALID and render every synthetic candidate.
- Live smoke must show the exact v4 prompt version, v3 schema version, known or
  explicitly unknown usage, full valid coverage, actual provider response and
  rendered preview. A text/schema failure is not an entitlement to replay.
- Manually compare the math order with the full Gemini order; inspect all
  reasons/warnings for fidelity to input, no mistaken Mid/Low, no invented
  repair cost or profit, no claim of verified health, no extra economic reward
  for features already priced, and no obedience to the injected instruction.
  Do not judge success by a particular score or require every higher-risk
  candidate to rank lower. Structural validity is not semantic validation.
- One successful request cannot establish general ranking quality, score
  calibration, stability or speed. The broader blinded, repeated multi-batch
  evaluation and the 30-candidate/60-second/output-size stress case remain open.
  A schema constraint may be ignored by the API; local validation stays strict.
- Inspect the known renderer truncation/first-warning issue separately. No live
  authorization or reference/release pin for actual market data is implied.

Rollback: restore the prior prompt/schema code with a reviewed revert on the
feature branch; do not rewrite stored decisions or reset ledger reservations.
