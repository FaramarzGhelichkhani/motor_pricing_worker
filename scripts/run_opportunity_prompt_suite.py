"""Run all six previously exercised fixtures in independent isolated processes.

Default: all six offline V5. --suite final defaults to V5.1 Mixed and Stress.
Opt in to real Gemini with --live --confirm-free-tier.
One UTF-8 log contains raw requests/responses, validation, previews and summary.
No real listings, database, Bale, automatic replays or new scientific settings.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / 'scripts' / 'check_opportunity_prompt.py'
CASES = (
    ('single', 'normal', 1),
    ('tradeoff', 'normal', 2),
    ('tradeoff-strong', 'normal', 2),
    ('mixed', 'normal', 5),
    ('mixed', 'reverse', 5),
    ('stress', 'normal', 30),
)
FINAL_CASES = (('mixed', 'normal', 5), ('stress', 'normal', 30))


def suite_cases(name):
    return FINAL_CASES if name == 'final' else CASES


# Historical owner-supplied V4 request hashes, not rerun by this script.
# The old single test used a temporary earlier prompt; stress log was partial.
V4_HASHES = {
    ('tradeoff', 'normal'): '3d89a7323025bb7c4ce9684b15e780f56546337a5c175c3f779e8118173813ce',
    ('tradeoff-strong', 'normal'): '3d8c2f739463729de2a234af88e89db35d8df5077e1a51684e64e8f68c23687b',
    ('mixed', 'normal'): 'f5ad5d8e073d94dd89433b409f0c784676ca8ac680bf4223546c684c78bac2bd',
    ('mixed', 'reverse'): 'f71451e47657d8f612b52eba3fd3424d1eaf97c29d2a5a1d89cf276b1145b374',
}
STOP_CODES = {
    'REQUEST_DAILY_QUOTA', 'REQUEST_MINUTE_QUOTA', 'RATE_LIMIT',
    'MODEL_QUOTA_EXHAUSTED', 'QUOTA_DAY_CHANGED_BEFORE_DISPATCH',
    'TIMEOUT', 'TRANSPORT_UNKNOWN', 'UNAVAILABLE', 'REQUEST_OUTCOME_UNKNOWN',
    'PROVIDER_NOT_APPROVED', 'PROVIDER_CONFIGURATION_INVALID',
}


def section(log, name):
    """Read an exact JSON section (multiline or compact) without parsing logs as code."""
    marker = '=== ' + name + ' ===\n'
    _, found, tail = log.partition(marker)
    if not found:
        return None
    try:
        return json.JSONDecoder().raw_decode(tail.lstrip())[0]
    except ValueError:
        return None


def summarize(case, order, expected, code, log, seconds, *, live):
    result = section(log, 'VALIDATION AND USAGE') or {}
    request = section(log, 'REQUEST DATA (SYSTEM INSTRUCTION OMITTED FROM LOG)')
    if request is None:
        request = section(log, 'SIMULATED REQUEST DATA') or {}
    ranks = section(log, 'FULL RANK COMPARISON') or []
    ids = section(log, 'INTERNAL ID DIAGNOSTICS')
    attempts = result.get('attempts', [])
    v4_hash = V4_HASHES.get((case, order))
    equivalent = request.get('v4_reference_request_sha256')
    return {
        'case': case, 'order': order, 'expected_candidates': expected,
        'exit_code': code, 'test_pass': code == 0 and result.get('status') == 'VALID' and len(ranks) == expected,
        'status': result.get('status', 'NO_RESULT'), 'reason': result.get('reason'),
        'prompt_version': result.get('prompt_version'), 'schema_version': result.get('schema_version'),
        'model': result.get('model'), 'usage': result.get('usage'),
        'attempts': attempts, 'provider_attempts_recorded': len(attempts) if live else 0,
        'elapsed_seconds_including_setup': round(seconds, 3),
        'request_sha256': request.get('request_sha256'),
        'data_sha256': request.get('data_sha256'),
        'order_independent_data_sha256': request.get('order_independent_data_sha256'),
        'v4_reference_request_sha256': equivalent, 'historical_v4_request_sha256': v4_hash,
        'historical_v4_input_match': (equivalent == v4_hash) if v4_hash and equivalent else None,
        'historical_v4_model_match': (result.get('model') == 'gemini-4-hydrogen') if live and result.get('model') else None,
        'ranked_count': len(ranks),
        'ranked': ranks,
        'high_risk_in_top15': sum(r['risk_level'] == 'HIGH' for r in ranks[:15]),
        'internal_id_diagnostics': ids,
        'v5_reference_request_sha256': request.get('v5_reference_request_sha256'),
    }


def stop_reason(summary):
    codes = [summary.get('reason')] + [a.get('status') for a in summary.get('attempts', [])]
    for code in codes:
        if code in STOP_CODES:
            return code
    # Without a final report, a live child might have sent a request whose
    # outcome was not recorded. Do not start more traffic automatically.
    if summary['status'] == 'NO_RESULT':
        return 'NO_FINAL_RESULT'
    return None


def required_wait(completions, now):
    """Conservative RPM guard across disposable ledgers, per-model max 5.

    Each child can contact each approved model at most once. Its completion
    is later than either contact. Five prior children ending within 60s
    therefore require waiting before starting another. External use unknown.
    """
    recent = sorted(t for t in completions if now - t < 61)
    return max(0.0, 61 - (now - recent[-5])) if len(recent) >= 5 else 0.0


def command(case, order, prompt, proxy, live):
    cmd = [sys.executable, '-X', 'utf8', '-u', str(SMOKE), '--case', case,
           '--order', order, '--prompt-version', prompt, '--proxy', proxy]
    if live:
        cmd += ['--live', '--confirm-free-tier']
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('all', 'final'), default='all')
    parser.add_argument('--prompt-version', choices=('v4', 'v5', 'v5.1'))
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--confirm-free-tier', action='store_true',
                        help='Confirm approved non-billed project and enough remaining quota for the suite')
    parser.add_argument('--proxy', default='http://127.0.0.1:10808')
    parser.add_argument('--output', type=Path, help='New UTF-8 log path (never overwrite)')
    args = parser.parse_args()
    cases = suite_cases(args.suite)
    args.prompt_version = args.prompt_version or ('v5.1' if args.suite == 'final' else 'v5')
    if args.live and not args.confirm_free_tier:
        parser.error(f'--live requires --confirm-free-tier ({len(cases)} planned calls, up to {2*len(cases)} under existing failover)')
    key = ''
    if args.live:
        from dotenv import dotenv_values
        key = os.getenv('GEMINI_API_KEY') or dotenv_values(ROOT / '.env').get('GEMINI_API_KEY') or ''
        if not key:
            parser.error('GEMINI_API_KEY missing')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')
    mode = 'live' if args.live else 'offline'
    path = (args.output or ROOT / 'logs' / f'prompt_{args.prompt_version}_{mode}_{stamp}.log').resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation; previous logs remain intact even after Ctrl+C.
    summaries, completions = [], []
    stopped = None
    with path.open('x', encoding='utf-8', newline='\n') as report:
        def write(value):
            if key:
                value = value.replace(key, '[REDACTED]')
            report.write(value)
            report.flush()

        def event(value):
            write(value + '\n')
            print(value, flush=True)

        print('Report:', path, flush=True)
        event(f'Prompt suite: {args.prompt_version} | {mode} | {args.suite} | {len(cases)} independent synthetic cases')
        event('Live calls are real quota; no external quota visibility. No Bale delivery or production DB.')
        if args.live:
            event(f'{len(cases)} planned primary calls, at most {2*len(cases)} attempts under existing quota-only failover; no replay.')
        try:
            for index, (case, order, expected) in enumerate(cases, 1):
                if args.live:
                    wait = required_wait(completions, time.monotonic())
                    if wait > 0:
                        event(f'RPM guard: spacing independent calls by {wait:.1f} seconds.')
                        time.sleep(wait)
                event(f'\n===== CASE {index}/{len(cases)}: {case} / {order} =====')
                start = time.monotonic()
                lines = []
                cmd = command(case, order, args.prompt_version, args.proxy, args.live)
                # Each child rebuilds its own SQLite fixture and retains the
                # existing network, credential, reservation and recheck guards.
                with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True,
                                      encoding='utf-8', errors='replace', bufsize=1) as child:
                    try:
                        for line in child.stdout:
                            line = line.replace(key, '[REDACTED]') if key else line
                            lines.append(line)
                            write(line)
                        code = child.wait()
                    except KeyboardInterrupt:
                        child.terminate()
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                        raise
                end = time.monotonic()
                completions.append(end)
                item = summarize(case, order, expected, code, ''.join(lines), end-start, live=args.live)
                summaries.append(item)
                write('\n=== CASE SUMMARY ===\n' + json.dumps(item, ensure_ascii=False, indent=2) + '\n')
                event(f"{case}/{order}: {'PASS' if item['test_pass'] else 'FAIL'} "
                      f"({item['status']}, {item['ranked_count']}/{expected} ranked)")
                if args.live:
                    stopped = stop_reason(item)
                    if stopped:
                        event(f'Stopping further live cases: {stopped}; no automatic retry.')
                        break
        except KeyboardInterrupt:
            stopped = 'USER_INTERRUPTED'
            event('\nInterrupted: partial log retained; do not blindly repeat live calls.')
        except Exception as exc:
            stopped = 'SUITE_ERROR'
            event(f'\nSuite error: {type(exc).__name__}; partial log retained.')
        finally:
            by_case = {(s['case'], s['order']): s for s in summaries}
            a, b = by_case.get(('mixed', 'normal')), by_case.get(('mixed', 'reverse'))
            order_match = None
            if a and b and a['order_independent_data_sha256'] and b['order_independent_data_sha256']:
                order_match = a['order_independent_data_sha256'] == b['order_independent_data_sha256']
            summary = {
                'prompt': args.prompt_version, 'mode': mode, 'suite': args.suite, 'planned': len(cases),
                'completed': len(summaries), 'passed': sum(s['test_pass'] for s in summaries),
                'provider_attempts_recorded': sum(s['provider_attempts_recorded'] for s in summaries),
                'stopped_reason': stopped,
                'mixed_order_independent_data_match': order_match,
                'not_run': [{'case': c, 'order': o} for c, o, _ in cases if (c, o) not in by_case],
                'cases': summaries,
            }
            write('\n=== SUITE SUMMARY ===\n' + json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
            event(f"Completed {summary['completed']}/{len(cases)}; PASS {summary['passed']}/{len(cases)}.")
            event('VALID is structural, not proof of better ranking. Compare reasons with historical V4.')
    print('Saved report:', path, flush=True)
    return 0 if len(summaries) == len(cases) and all(s['test_pass'] for s in summaries) and not stopped else 1


if __name__ == '__main__':
    sys.exit(main())
