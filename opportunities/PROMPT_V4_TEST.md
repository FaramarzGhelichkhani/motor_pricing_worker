# Opportunity prompt v4 — local review

This release changes only the qualitative full-reranking prompt and the response
contract (same fields). The durable ledger version remains
`reranking-shadow-v2`; its historical reservations are not reset. No estimator,
detector, canonical science, candidate limit, model, quota, scheduling or live
delivery policy changes. The renderer now preserves all validated narratives and warnings without
additional length truncation; the owner approved this change. Existing safe
text sanitation, whole-card multipart, 4096 UTF-16 units and delivery caps remain.

## Commands (from the repository root, virtual environment active)

```bash
python tests/run_phase1a_tests.py
python -X utf8 scripts/check_opportunity_prompt.py --case single
python -X utf8 scripts/check_opportunity_prompt.py --case mixed
python -X utf8 scripts/check_opportunity_prompt.py --case mixed --order reverse
python -X utf8 scripts/check_opportunity_prompt.py --case tradeoff
python -X utf8 scripts/check_opportunity_prompt.py --case tradeoff-strong
python -X utf8 scripts/check_opportunity_prompt.py --case stress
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
The paired tradeoff cases hold the healthy ad at 180M, its mid at 200M, and
repair mid at 180M; only repair asking price changes (145M to 130M). Compare
relative rank and rationale, not score calibration across requests. For position
bias compare two separate mixed runs, normal and `--order reverse`. Their
order-independent request SHA-256 must match; their ordered hashes must differ.
The harness reverses only the array consistently in initial build and recheck.
The stress case submits 30 synthetic candidates (six price points per scenario),
but previews at most the existing 15. Run offline first; choose real calls one
at a time within available project quota. No automatic multi-call batch or replay.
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
- Offline smoke must reach VALID, rank every synthetic candidate and render
  the selected top 15 (or all when fewer). The selected tokens must appear once,
  in rank order, with all parts within MAX_TEXT.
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
  evaluation and live 30-candidate/60-second/output-size stress test remain open.
  A schema constraint may be ignored by the API; local validation stays strict.
- Inspect complete opportunity and ranking reasons, all LLM warnings and separate
  system warnings across parts; no truncation beyond existing safety sanitation.
  No live authorization or reference/release pin for actual market data is implied.

Rollback: restore the prior prompt/schema code with a reviewed revert on the
feature branch; do not rewrite stored decisions or reset ledger reservations.

The mixed document fixture uses `مدارک مفقود شده` to avoid an observed cross-field
negation false positive in the existing copy classifier. That scientific defect
is explicitly not fixed or bypassed here; labels and filters run normally.
