"""Pure tests for the six-case local runner; no subprocess or network."""
import json
import unittest
from scripts import run_opportunity_prompt_suite as suite


class PromptSuiteTests(unittest.TestCase):
    def test_six_cases_and_explicit_live_flag(self):
        self.assertEqual([x[2] for x in suite.CASES], [1, 2, 2, 5, 5, 30])
        self.assertEqual(len(set((c, o) for c, o, _ in suite.CASES)), 6)
        for c, o, _ in suite.CASES:
            offline = suite.command(c, o, 'v5', 'http://127.0.0.1:10808', False)
            live = suite.command(c, o, 'v5', 'http://127.0.0.1:10808', True)
            self.assertNotIn('--live', offline)
            self.assertEqual(live, offline + ['--live', '--confirm-free-tier'])

    def test_final_suite_two_cases(self):
        self.assertEqual(suite.suite_cases('final'), (('mixed', 'normal', 5), ('stress', 'normal', 30)))
        self.assertEqual(suite.suite_cases('all'), suite.CASES)
        for case, order, _ in suite.FINAL_CASES:
            cmd = suite.command(case, order, 'v5.1', 'http://127.0.0.1:10808', False)
            self.assertEqual(cmd[cmd.index('--prompt-version')+1], 'v5.1')
            self.assertNotIn('--live', cmd)

    def test_safe_provider_diagnostics_do_not_dump_secrets(self):
        from types import SimpleNamespace
        from scripts.opportunity_prompt_diagnostics import safe_error
        secret = 'fixture-private-key'
        err = RuntimeError(secret)
        err.code = 503
        err.details = {'error': {'status': 'UNAVAILABLE', 'message': 'The model is overloaded. Please try again later.',
                                 'details': [{'@type': 'type.googleapis.com/google.rpc.ErrorInfo',
                                              'reason': 'SERVICE_UNAVAILABLE',
                                              'metadata': {'apiKey': secret}}]}}
        err.response = SimpleNamespace(headers={'x-request-id': 'req-abc123',
                                                 'authorization': secret})
        value = safe_error(err, secret=secret)
        self.assertEqual(value['diagnostic_code'], 'HIGH_DEMAND')
        self.assertEqual(value['http_status'], 503)
        self.assertEqual(value['provider_status'], 'UNAVAILABLE')
        self.assertEqual(value['provider_request_id'], 'req-abc123')
        self.assertEqual(value['provider_message'], 'The model is overloaded. Please try again later.')
        self.assertNotIn(secret, json.dumps(value))
        err.details['error']['message'] = 'Unexpected private text: ' + secret
        err.response.headers['x-request-id'] = secret
        value = safe_error(err, secret=secret)
        self.assertIsNone(value['provider_message'])
        self.assertTrue(value['provider_message_omitted'])
        self.assertIsNone(value['provider_request_id'])
        self.assertNotIn(secret, json.dumps(value))

    def test_summary_uses_historical_hash_and_preserves_attempts(self):
        key = suite.V4_HASHES[('tradeoff', 'normal')]
        request = dict(v4_reference_request_sha256=key, data_sha256='different-prompt-same-data')
        result = dict(status='VALID', model='gemini-4-hydrogen', prompt_version='fa-opportunity-ranking-v5',
                      attempts=[dict(status='OK', latency_seconds=3)], usage={'input_tokens': 10, 'output_tokens': 5})
        ranks = [dict(risk_level='HIGH'), dict(risk_level='LOW')]
        log = '\n'.join('=== ' + name + ' ===\n' + json.dumps(body) for name, body in (
            ('REQUEST DATA (SYSTEM INSTRUCTION OMITTED FROM LOG)', request),
            ('VALIDATION AND USAGE', result), ('FULL RANK COMPARISON', ranks),
            ('INTERNAL ID DIAGNOSTICS', [])))
        summary = suite.summarize('tradeoff', 'normal', 2, 0, log, 6, live=True)
        self.assertTrue(summary['test_pass'])
        self.assertTrue(summary['historical_v4_input_match'])
        self.assertEqual(summary['high_risk_in_top15'], 1)
        self.assertEqual(summary['provider_attempts_recorded'], 1)
        self.assertEqual(summary['internal_id_diagnostics'], [])
        self.assertIsNone(suite.stop_reason(summary))
        self.assertEqual(suite.summarize('tradeoff', 'normal', 2, 0, log, 6, live=False)['provider_attempts_recorded'], 0)
        self.assertFalse(suite.summarize('tradeoff', 'normal', 2, 1, log, 6, live=True)['test_pass'])

    def test_abort_ambiguous_or_quota_no_replay(self):
        item = suite.summarize('single', 'normal', 1, 1, 'incomplete', 2, live=True)
        self.assertEqual(suite.stop_reason(item), 'NO_FINAL_RESULT')
        self.assertEqual(suite.stop_reason(dict(status='FAILED', reason='TIMEOUT')), 'TIMEOUT')
        self.assertEqual(suite.stop_reason(dict(status='VALID', attempts=[
            dict(status='REQUEST_DAILY_QUOTA'), dict(status='OK')])), 'REQUEST_DAILY_QUOTA')
        self.assertIsNone(suite.stop_reason(dict(status='FAILED', reason='RESPONSE_TEXT_LIMIT')))
        self.assertIsNone(suite.stop_reason(dict(status='VALID', attempts=[dict(status='HIGH_DEMAND'),dict(status='OK')])))

    def test_rpm_spacing_and_missing_sections(self):
        self.assertEqual(suite.required_wait([], 10), 0)
        self.assertEqual(suite.required_wait([0, 1, 2, 3], 10), 54)
        self.assertEqual(suite.required_wait([0, 1, 2, 3, 4], 10), 55)
        self.assertEqual(suite.required_wait([0, 1, 2, 3, 4], 65), 0)
        self.assertIsNone(suite.section('=== X ===\n{bad', 'X'))
        self.assertIsNone(suite.section('no marker', 'X'))
