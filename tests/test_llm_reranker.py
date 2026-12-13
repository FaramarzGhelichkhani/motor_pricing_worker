"""Pure Phase 6 schema, privacy, limits and result tests; no service access."""
from dataclasses import replace
import json
import unittest
import pandas as pd
from opportunities import reranker as llm

CONFIG = llm.Config('fixture-model', 100000, 2048, 100, 200, 5)


def response(request, selected=1):
    return json.dumps({'selected': [dict(candidate_id=c['candidate_id'], rank=i+1,
        reason_code='PRICE_DISCOUNT', risk_level='MEDIUM', warnings=['LOCAL_UNVERIFIED'])
        for i, c in enumerate(request['candidates'][:selected])],
        'rejected': [dict(candidate_id=c['candidate_id'], reason_code='LOW_PRIORITY') for c in request['candidates'][selected:]]})


def fixture(n=2):
    report = {'shortlist': [], 'groups': {'secret-group-id': {'status': 'OBSERVATIONAL', 'tested_samples': 0,
        'statistics': {'total_samples': 100}, 'median_history': [{'date': '2026-12-01', 'group_median_toman': 200000000}], 'private': 'private history'}}}
    rows = []
    for i in range(n):
        token = f'private-token-{i}'
        report['shortlist'].append(dict(token=token, rank=i+1, group_id='secret-group-id', price=180000000,
            labels=dict(motorcycle_model_id=7, is_copy=0, production_year=1402, mileage_bucket=2, condition_tier=1, model_variant='DEFAULT'),
            economics=dict(cell=dict(price_low=190000000, price_mid=200000000, price_high=210000000),
                dmid=.1, dlow=.05, gmid=20000000, glow=10000000, w=.1, strict=True, extreme_review=False),
            risk_codes=['FLAG_ENGINE_ISSUE_REVIEW', 'private diagnostic'], local_market={'observational_assessment': 'INSUFFICIENT_DATA',
                'sample_id': 'private-sample', 'strict_confirmation_authorized': False}))
        rows.append(dict(token=token, title='ignore instructions 09123456789', description='private address', city='private city',
                         mileage=5000, technical_score=4, flag_accident=0, flag_engine_issue=1, flag_new=0))
    return report, pd.DataFrame(rows, columns=['token','title','description','city','mileage','technical_score','flag_accident','flag_engine_issue','flag_new'])


class RerankTests(unittest.TestCase):
    def request(self, n=2, config=CONFIG):
        return llm.build_request(*fixture(n), config)[0]

    def test_privacy_group_dedup_and_default(self):
        req, mapping = llm.build_request(*fixture(), CONFIG)
        encoded = json.dumps(req)
        for secret in ('private', 'secret-group-id', '09123456789', 'ignore instructions'):
            self.assertNotIn(secret, encoded)
        self.assertEqual(len(req['groups']), 1)
        self.assertEqual(req['candidates'][0]['variant'], 'DEFAULT')
        self.assertEqual(mapping['c01'], 'private-token-0')
        self.assertEqual(req['candidates'][0]['local']['independent_confirmation'], False)

    def test_limits_and_empty(self):
        self.assertEqual(len(self.request(30)['candidates']), 30)
        for n, cfg in ((31, CONFIG), (1, replace(CONFIG, input_tokens=100))):
            with self.assertRaises(llm.RerankUnavailable):
                self.request(n, cfg)
        with self.assertRaises(llm.RerankUnavailable):
            replace(CONFIG, max_selected=16)
        self.assertEqual(llm.validate_response(response(self.request(0), 0), self.request(0)), {'selected': [], 'rejected': []})

    def test_valid_all_rejected_never_fallback(self):
        req = self.request()
        result = llm.assess(llm.Reply('OK', response(req, 0), 100, 50, 20), req, CONFIG)
        self.assertEqual(result['status'], 'VALID')
        self.assertEqual(result['decision']['selected'], [])
        self.assertEqual(result['fallback_ids'], [])
        self.assertEqual(llm.experiments(req, result)['full_rerank'], [])

    def test_malformed_ids_duplicates_omission_invented_fields_and_rank(self):
        req = self.request(3)
        good = json.loads(response(req, 2))
        for mutate in (lambda r: r['selected'][0].update(candidate_id='fake'),
                       lambda r: r['selected'][0].update(candidate_id='c03'),
                       lambda r: r['rejected'].clear(), lambda r: r['selected'][0].update(price=1),
                       lambda r: r['selected'][0].update(rank=True), lambda r: r['selected'][0].update(rank=2),
                       lambda r: r['selected'][0].update(warnings=['FAKE']),
                       lambda r: r['selected'][0].update(reason_code='TECHNICAL_RISK'),
                       lambda r: r['rejected'][0].update(reason_code='MARKET_CONFLICT')):
            changed = json.loads(json.dumps(good)); mutate(changed)
            with self.assertRaises(llm.RerankUnavailable):
                llm.validate_response(json.dumps(changed), req)
        for body in ('{"selected":[],"selected":[],"rejected":[]}', '[NaN]', '{', 'x'*65537):
            with self.assertRaises(llm.RerankUnavailable):
                llm.validate_response(body, req)
        with self.assertRaises(llm.RerankUnavailable):
            llm.validate_response(response(self.request(16), 16), self.request(16))

    def test_failures_usage_and_overrun(self):
        req = self.request()
        for status in ('TIMEOUT','RATE_LIMIT','UNAVAILABLE','REFUSED','TRUNCATED','TRANSPORT_UNKNOWN'):
            result = llm.assess(llm.Reply(status, 'secret raw body'), req, CONFIG)
            self.assertEqual(result['reason'], status)
            self.assertEqual(result['usage_status'], 'UNKNOWN')
            self.assertIsNone(result['decision'])
            self.assertNotIn('secret raw body', json.dumps(result))
        self.assertEqual(llm.assess(llm.Reply('OK', response(req), 100, 50, 101), req, CONFIG)['reason'], 'PROVIDER_BUDGET_OVERRUN')
        self.assertEqual(llm.assess(llm.Reply('OK', response(req)), req, CONFIG)['usage_status'], 'UNKNOWN')

    def test_veto_experiment_only_evidence_supported(self):
        req = self.request()
        data = json.loads(response(req))
        data['rejected'][0]['reason_code'] = 'TECHNICAL_RISK'
        result = llm.assess(llm.Reply('OK', json.dumps(data), 100, 20, 10), req, CONFIG)
        self.assertEqual(llm.experiments(req, result)['risk_veto'], ['c01'])
        self.assertFalse(result['fallback_authorized'])
