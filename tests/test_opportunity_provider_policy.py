"""Pure access policy and safe diagnostic tests; no API or database."""
import json
from types import SimpleNamespace
import unittest
from opportunities import provider_policy as p, provider_diagnostics as d


class ProviderPolicyTests(unittest.TestCase):
    def test_all_access_failures_have_three_attempt_limit(self):
        for status in p.ACCESS_FAILURES - {'REQUEST_DAILY_QUOTA'}:
            with self.subTest(status=status):
                self.assertEqual(p.next_model('a','a','b',status,1), 'a')
                self.assertEqual(p.next_model('a','a','b',status,2), 'a')
                self.assertEqual(p.next_model('a','a','b',status,3), 'b')
                self.assertEqual(p.next_model('b','a','b',status,1), 'b')
                self.assertIsNone(p.next_model('b','a','b',status,2))

    def test_daily_direct_and_no_retry_of_invalid_analysis(self):
        for n in (1,2,3):
            self.assertEqual(p.next_model('a','a','b','REQUEST_DAILY_QUOTA',n), 'b')
        for status in (None, 'OK','TRUNCATED','REFUSED','RESPONSE_SCHEMA_INVALID','RESPONSE_COVERAGE_INVALID'):
            self.assertIsNone(p.next_model('a','a','b',status,1))
        self.assertIsNone(p.next_model('b','a','b','REQUEST_DAILY_QUOTA',2))

    def test_old_and_new_ledger_orders(self):
        for models in (['a'],['b'],['a','b'],['a','a'],['a','a','a'],['a','a','a','b'],
                       ['a','b','b'], ['b','b'], ['a']*3+['b']*2):
            self.assertTrue(p.valid_attempt_order(models, 'a', 'b'))
        for models in ([],['c'],['a','b','a'],['a']*4,['a']*3+['b']*3,['b']*3):
            self.assertFalse(p.valid_attempt_order(models, 'a', 'b'))
        self.assertTrue(p.valid_attempt_order(['a']*3+['b'], 'a', 'b', policy=p.LEGACY_POLICY_VERSION))
        self.assertFalse(p.valid_attempt_order(['a']*3+['b']*2, 'a', 'b', policy=p.LEGACY_POLICY_VERSION))
        self.assertFalse(p.valid_attempt_order(['a','b'], 'a', 'b', policy='unknown'))
        self.assertIsNone(p.next_model('b','a','b','REQUEST_DAILY_QUOTA',1))

    def test_delays_are_bounded(self):
        self.assertEqual(p.retry_delay('HIGH_DEMAND',1),2)
        self.assertEqual(p.retry_delay('TIMEOUT',2),4)
        for status in ('RATE_LIMIT','REQUEST_MINUTE_QUOTA','TOKEN_QUOTA_EXCEEDED'):
            self.assertEqual(p.retry_delay(status,1),61)

    def test_high_demand_only_when_supported(self):
        for message, code in (
                ('This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.', 'HIGH_DEMAND'),
                ('private unknown diagnostic','SERVICE_UNAVAILABLE')):
            e = SimpleNamespace(code=503, details={'error': {'status':'UNAVAILABLE','message':message}})
            self.assertEqual(d.safe_error(e, model='a')['diagnostic_code'], code)
        secret = 'fixture-secret-key'
        e = SimpleNamespace(code=503, details={'error': {'status':'UNAVAILABLE',
            'message':'This model is currently experiencing high demand. '+secret}})
        info = d.safe_error(e, model='a', secret=secret)
        self.assertEqual(info['diagnostic_code'],'HIGH_DEMAND')
        self.assertEqual(info['provider_message'],'This model is currently experiencing high demand.')
        self.assertTrue(info['provider_message_omitted'])
        self.assertNotIn(secret,json.dumps(info))
