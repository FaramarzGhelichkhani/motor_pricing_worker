# Experimental V5 comparison — owner-approved local suite

Historical comparison: V5.1 is now the runtime default. V4 source is unchanged. V5 is selected
only by the isolated smoke-test CLI; it records its own prompt version before
building or reserving any request. Schema V3 and ledger V2 are unchanged.
The owner clarified that Hamrah Motor is the recipient, primarily trading bikes
rather than buying for personal use. V5 ranks commercial investigation priority
without inventing resale prices, repair costs, profit or a buyer's capabilities.
Color is not an active price feature; the black cell key is a structural default,
not evidence of an actual bike's color. No estimator, detector or input changes.
The renderer labels scores as relative pursuit scores and still preserves all
validated narratives subject to existing safety sanitation and multipart rules.

## One command, six cases, one report

From repository root, active local venv, approved non-billed Gemini key and
verified local proxy (default http://127.0.0.1:10808):

```bash
python -X utf8 scripts/run_opportunity_prompt_suite.py --live --confirm-free-tier
```

Offline optional: omit both flags. The default suite now uses V5.1; select V5 explicitly for historical comparison. A single case can
still be run with check_opportunity_prompt.py --case mixed --prompt-version v5.
The single-case script defaults to V5.1.

The six fixtures (single, tradeoff, tradeoff-strong, mixed normal, mixed reverse,
stress) are exactly the existing synthetic scenarios. The suite uses separate
child processes and disposable SQLite ledgers. It streams raw logs into a new
UTF-8 file in logs/prompt_v5_live_<UTC timestamp>.log (ignored by Git). The
terminal prints the path and progress; send the entire file for review.
No overwrite, no real data, no actual Bale delivery. All attempted cases retain
their response, validation, math/rerank, usage, ID diagnostics and preview in the
same file, including failures. At the end it appends a machine-readable summary.
There are six planned primary calls; up to 30 attempts under the current
primary-three-reserve-two-v2 access policy (18 primary and 12 reserve). See
PROVIDER_ACCESS_POLICY.md. The suite stops after a terminal access failure,
a daily quota rejection even if reserve succeeds, or a missing final report.
Successful recovery from other access failures and non-access validation
failures can continue to the remaining independent cases. A 61-second gap
between live children protects the rolling local budgets. Neither the suite
nor the isolated ledger can see processor, production or other project usage.

## Comparison

The request log includes data-only hashes and reconstructed V4 request hashes.
Four prior owner-supplied V4 hashes are available for the tradeoff pair and
mixed normal/reverse. A matching reconstructed hash means identical request
data/order under the original instruction, not identical model behavior.
The earlier single live success used a temporary revision before V4 and the
historical stress log did not contain its request hash; those comparisons are
not hash-verified. The mixed normal/reverse order-independent data hash should
match. Compare rank, risk, score within each batch, warnings, economic fidelity,
Top-15 composition and reasoning. No requirement to promote HIGH candidates.
One run per case is a practical comparison, not statistically conclusive.

No production default promotion, live Bale/Outbox, changed quota, model, input,
schema or scientific code. No hard rejection for internal IDs in human text;
diagnostic only. No new cases beyond the prior scenarios at owner's request.
