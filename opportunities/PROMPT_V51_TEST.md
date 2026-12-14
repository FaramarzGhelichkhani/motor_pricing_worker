# V5.1 final local gate (owner-approved)
V5.1 is now the runtime Shadow default. V5 and V4 remain unchanged for historical comparisons. V5.1 differs
from V5 by two evidence-grounding additions: documents are not an independent
active price feature (indirect training effects are unknown), and no known
obstacle does not establish easy/fast/cheap investigation or transfer.
Schema V3, Ledger V2, models and request quota limits are intact. The approved follow-up uses 150-second timeout and provider-default output token limit; actual usage is still recorded.

From the repository root in the active local venv:

```bash
python -X utf8 scripts/run_opportunity_prompt_suite.py --suite final
python -X utf8 scripts/run_opportunity_prompt_suite.py --suite final --live --confirm-free-tier
```

The first command is offline, the second explicitly requests real Gemini from
an approved non-billed project using the existing loopback proxy. Both select
V5.1 by default in final mode. Two independent cases: Mixed (5), Stress (30).
One exclusive UTF-8 log per invocation in logs/prompt_v5.1_<mode>_<timestamp>.log.
The old all-six suite and V4/V5 CLI selections are retained. Up to three primary
attempts plus two reserve attempts per case under the new access policy; no
automatic replay of a crashed/ambiguous batch. The suite stops after a terminal
access failure or a daily quota rejection (even if reserve succeeds).
It waits one rolling minute between independent live children.

The notification renders each candidate's previously recorded market_context
by token, with same-year/exact 30-day count and median (million toman);
zero count is not unknown. Older reports without evidence show unknown.
No additional market query. Both shadow preview and outbox pass the recorded
prompt_version, never the active code constant. All LLM narratives and system
warnings remain intact; existing UTF-16 whole-card packing and gates remain.

Test diagnostics include model, SDK version, proxy, request hash and size,
settings, time, duration, HTTP status, known structured status/reason, known
generic message, and allowlisted response request ID if exposed by the SDK.
Arbitrary provider messages/metadata, raw exceptions, credentials and headers
are not dumped. Unknown usage remains null. Full report contains all attempt
sections. The adapter now classifies distinct access failures, and the ledger
stores fixed diagnostic categories and numeric HTTP status where available.
See PROVIDER_ACCESS_POLICY.md for the bounded retry/failover rules.

Acceptance: valid full rank coverage, no unsupported exclusive claim about
document effects or speed of inspection, preserve the important engine and
document warnings, faithful market display, correct recorded version, all 30
stress candidates ranked, at most 15 selected, whole-card parts <=4096 UTF-16.
No prescribed ranking or required HIGH share. Offline does not establish
semantic quality or real provider capacity. Integrated Shadow selection and
any live Bale delivery are separate approvals.
