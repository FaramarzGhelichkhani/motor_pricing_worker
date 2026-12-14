"""No real Gemini calls: verify structured quota errors and adapter options."""
from types import SimpleNamespace, ModuleType
import sys
import unittest
from unittest.mock import Mock, patch, MagicMock

from opportunities import gemini_adapter as adapter, reranker as llm
from test_llm_reranker import CONFIG, fixture, response


def error(qid, *, model=llm.PRIMARY, code=429, metric='generate_content_free_tier_requests'):
    return SimpleNamespace(code=code, details={'error': {'status':'RESOURCE_EXHAUSTED', 'details': [
        {'@type':'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [
            {'quotaId':qid, 'quotaMetric':metric, 'quotaDimensions':{'model':model}}]}]}})


class AdapterTests(unittest.TestCase):
    def test_request_quota_only(self):
        daily = 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'
        minute = 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'
        self.assertEqual(adapter.quota_error(error(daily), llm.PRIMARY), 'REQUEST_DAILY_QUOTA')
        self.assertEqual(adapter.quota_error(error(minute), llm.PRIMARY), 'REQUEST_MINUTE_QUOTA')
        for exc in (error(daily, model=llm.RESERVE), error(daily, metric='input_token_count'),
                    error('GenerateContentInputTokensPerModelPerMinute-FreeTier'),
                    SimpleNamespace(code=429, details='unknown')):
            self.assertEqual(adapter.quota_error(exc, llm.PRIMARY), 'RATE_LIMIT')
        self.assertEqual(adapter.quota_error(error(daily, code=503), llm.PRIMARY), 'UNAVAILABLE')

    def test_distinct_provider_errors(self):
        from opportunities.provider_diagnostics import safe_error
        for code, message, expected in (
                (503, 'This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.', 'HIGH_DEMAND'),
                (503, 'unrecognized failure', 'UNAVAILABLE'),
                (403, 'The caller does not have permission.', 'FORBIDDEN'),
                (400, 'API key not valid. Please pass a valid API key.', 'INVALID_API_KEY'),
                (500, 'Internal error encountered.', 'INTERNAL_SERVER_ERROR'),
                (502, '', 'BAD_GATEWAY'), (504, '', 'GATEWAY_TIMEOUT')):
            exc = SimpleNamespace(code=code, details={'error': {'message':message}})
            self.assertEqual(adapter.quota_error(exc, llm.PRIMARY), expected)
            info = safe_error(exc, model=llm.PRIMARY)
            self.assertEqual(info['http_status'], code)
            self.assertEqual(info['diagnostic_code'], 'SERVICE_UNAVAILABLE' if expected == 'UNAVAILABLE' else expected)
        token = error('GenerateContentInputTokensPerModelPerMinute-FreeTier',
                      metric='generate_content_free_tier_input_token_count')
        self.assertEqual(adapter.quota_error(token, llm.PRIMARY), 'TOKEN_QUOTA_EXCEEDED')
        self.assertEqual(adapter.quota_error(error('GenerateContentInputTokensPerModelPerMinute-FreeTier',
            model=llm.RESERVE, metric='generate_content_free_tier_input_token_count'), llm.PRIMARY), 'RATE_LIMIT')

    def test_single_generate_with_schema_and_no_retry_or_tools(self):
        req, _ = llm.build_request(*fixture(), CONFIG)
        google, genai = ModuleType('google'), ModuleType('google.genai')
        google.genai = genai
        genai.types = SimpleNamespace(
            HttpOptions=lambda **kw: kw, HttpRetryOptions=lambda **kw: kw,
            GenerateContentConfig=lambda **kw: kw, AutomaticFunctionCallingConfig=lambda **kw: kw)
        genai.errors = SimpleNamespace(APIError=type('APIError', (Exception,), {}))
        manager = MagicMock()
        client = manager.__enter__.return_value
        client.models.generate_content.return_value = SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason='STOP')], text=response(req),
            usage_metadata=SimpleNamespace(prompt_token_count=100, total_token_count=170))
        genai.Client = Mock(return_value=manager)
        with patch.dict(sys.modules, {'google':google, 'google.genai':genai}):
            reply = adapter.make_transport('dummy-isolated-key')(req, llm.PRIMARY, CONFIG)
        self.assertEqual(reply.status, 'OK')
        self.assertEqual(reply.output_tokens, 70)
        client.models.generate_content.assert_called_once()
        opts = genai.Client.call_args.kwargs
        self.assertFalse(opts['vertexai'])
        self.assertEqual(opts['http_options']['timeout'], 150000)
        self.assertEqual(opts['http_options']['retry_options'], {'attempts':1})
        self.assertFalse(opts['http_options']['client_args']['follow_redirects'])
        cfg = client.models.generate_content.call_args.kwargs['config']
        self.assertEqual(cfg['response_mime_type'], 'application/json')
        self.assertEqual(cfg['response_json_schema'], llm.RankingResult.model_json_schema())
        self.assertEqual(cfg['automatic_function_calling'], {'disable':True})
        self.assertNotIn('tools', cfg)
        self.assertNotIn('max_output_tokens', cfg)
