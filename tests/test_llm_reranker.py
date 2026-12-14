"""Phase 6 v2: pure contract, scoring and compact evidence; no API."""
from dataclasses import replace
import json
import unittest
import pandas as pd
from opportunities import reranker as llm

CONFIG = llm.Config()


def response(request):
    return json.dumps({'ranked_candidates': [
        dict(candidate_id=c['candidate_id'], rank=i+1, score=100-i, risk_level='MEDIUM',
             opportunity_reason='اختلاف قیمت', ranking_reason='مزیت اقتصادی و شرایط خرید', warnings=[])
        for i, c in enumerate(request['candidates'])]}, ensure_ascii=False)


def fixture(n=2):
    report = {'shortlist': [], 'groups': {'secret-group-id': {
        'statistics': {'total_samples': 100, 'samples_last_month': 24, 'price_p50': 210000000}}}}
    rows, extras, markets = [], {}, {}
    for i in range(n):
        token = f'internal-token-{i}'
        report['shortlist'].append(dict(token=token, rank=i+1, group_id='secret-group-id', price=180000000,
            key=[7, 'Honda', 'Click 150', False, 'DEFAULT', 1402, 2, 1, 'مشکی'], city='تهران',
            economics=dict(cell=dict(price_low=190000000, price_mid=200000000, price_high=210000000,
                                     estimated_mape_pct=8.5, reliability_tier='A'),
                dmid=.1, dlow=10000000/190000000, gmid=20000000),
            local_market={'observational_assessment': 'INSUFFICIENT_DATA'}))
        rows.append(dict(token=token, title='کلیک تهران', description='سرویس شده در ستارخان',
                         mileage=5000, engine_condition='سالم', body_condition='خط و خش',
                         technical_score=4, flag_accident=0, flag_engine_issue=1, flag_new=1))
        extras[token] = dict(city='تهران', district='ستارخان', url='https://invalid.example/internal',
                             document_status='کامل', flag_service=1, flag_new_consumables=1,
                             flag_incomplete_docs=0, flag_swap=0, flag_urgent=None)
        markets[token] = dict(same_year_samples_30d=10, same_year_median_toman=205000000,
                              exact_samples_30d=0, exact_median_toman=None)
    return report, pd.DataFrame(rows, columns=['token','title','description','mileage','engine_condition',
        'body_condition','technical_score','flag_accident','flag_engine_issue','flag_new']), extras, markets


class RerankTests(unittest.TestCase):
    def request(self, n=2, config=CONFIG):
        return llm.build_request(*fixture(n), config)[0]

    def test_exact_projection_dedup_location_and_display(self):
        report, frame, extras, market = fixture()
        req, mapping = llm.build_request(report, frame, extras, market, CONFIG)
        encoded = json.dumps(req, ensure_ascii=False)
        for excluded in ('internal-token', 'secret-group-id', 'ستارخان', 'تهران',
                         'invalid.example', 'math_rank', 'estimated_mape_pct', 'reliability_tier', 'flag_new"'):
            self.assertNotIn(excluded, encoded)
        self.assertEqual(len(req['groups']), 1)
        self.assertEqual(len(req['same_year_market']), 1)
        self.assertEqual(len(req['exact_market']), 1)
        self.assertEqual(req['groups']['g01']['group_median_toman'], 210000000)
        self.assertEqual(req['exact_market']['s01'], {'exact_samples_30d': 0, 'exact_median_toman': None})
        c = req['candidates'][0]
        self.assertEqual(set(c['flags']), set(llm.FLAGS))
        self.assertIsNone(c['flags']['flag_urgent'])
        self.assertEqual(c['model_variant'], 'DEFAULT')
        self.assertEqual(c['discount_percent'], 10)
        self.assertEqual(c['price_gap_toman'], 20000000)
        evidence = llm.report_evidence(report, extras, mapping)['c01']
        self.assertEqual(evidence['district'], 'ستارخان')
        self.assertEqual(evidence['estimated_mape_pct'], 8.5)
        self.assertEqual(evidence['discount_low_percent'], 5.2632)

    def test_redact_links_and_known_ids_before_truncation(self):
        report, frame, extras, market = fixture()
        token = 'internal-token-0'
        frame.loc[0, 'title'] = 'Honda Click 150 ' + token + ' تهران'
        frame.loc[0, 'description'] = (
            'انجین سالم ۸۰۰۰ کیلومتر https://example.invalid/ad/internal-token-0 '
            'www.example.org/a divar.ir/v/unknown //example.net/a '
            'prefixinternal-token-1suffix ' + 'سرویس ' * 500 + ' ABS سالم')
        frame.loc[0, 'engine_condition'] = 'سالم https://example.invalid/engine'
        frame.loc[0, 'body_condition'] = 'سالم internal-token-1'
        extras[token]['document_status'] = 'کامل ' + extras[token]['url']
        req, mapping = llm.build_request(report, frame, extras, market, CONFIG)
        encoded = json.dumps(req, ensure_ascii=False)
        for forbidden in ('internal-token', 'example.invalid', 'example.org',
                          'divar.ir', 'example.net', 'invalid.example', 'تهران'):
            self.assertNotIn(forbidden, encoded)
        cid = next(k for k, v in mapping.items() if v == token)
        row = next(c for c in req['candidates'] if c['candidate_id'] == cid)
        self.assertIn('Honda Click 150', row['title'])
        self.assertIn('انجین سالم ۸۰۰۰ کیلومتر', row['description'])
        self.assertIn('ABS سالم', row['description'])
        self.assertLessEqual(len(row['description'].encode('utf-8')), 2200)
        self.assertEqual(row['engine_condition'], 'سالم')
        self.assertEqual(row['body_condition'], 'سالم')
        self.assertEqual(row['document_status'], 'کامل')
        self.assertEqual(llm.report_evidence(report, extras, mapping)[cid]['url'], extras[token]['url'])

    def test_persian_narratives_allow_mixed_terms_reject_english(self):
        req = self.request(1)
        good = json.loads(response(req))
        row = good['ranked_candidates'][0]
        row.update(opportunity_reason='اختلاف قیمت Honda Click 150',
                   ranking_reason='مزیت ۲۰٪ و ABS', warnings=['بررسی ABS لازم است'])
        self.assertEqual(llm.validate_response(json.dumps(good), req), good)
        for field, value in (('opportunity_reason', 'good price ۲۰٪'),
                             ('ranking_reason', 'better value'),
                             ('warnings', ['check ABS']),
                             ('warnings', ['بررسی انجین', 'check ABS'])):
            changed = json.loads(json.dumps(good))
            changed['ranked_candidates'][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(
                    llm.RerankUnavailable, 'RESPONSE_LANGUAGE_INVALID'):
                llm.validate_response(json.dumps(changed), req)

    def test_limits_and_empty(self):
        self.assertEqual(len(self.request(30)['candidates']), 30)
        self.assertEqual(len(self.request(30, replace(CONFIG, max_candidates=7))['candidates']), 7)
        for n, cfg in ((31, CONFIG), (1, replace(CONFIG, input_byte_limit=100))):
            with self.assertRaises(llm.RerankUnavailable):
                self.request(n, cfg)
        for kwargs in ({'max_per_run':16}, {'max_candidates':31}, {'model':'other'}):
            with self.assertRaises(llm.RerankUnavailable):
                replace(CONFIG, **kwargs)
        self.assertEqual(llm.validate_response(response(self.request(0)), self.request(0)), {'ranked_candidates': []})

    def test_full_rank_not_selection_and_preview_cap(self):
        report, frame, extras, market = fixture(30)
        req, mapping = llm.build_request(report, frame, extras, market, CONFIG)
        result = llm.assess(llm.Reply('OK', response(req), 100, 50), req, CONFIG)
        self.assertEqual(result['status'], 'VALID')
        self.assertEqual(len(result['decision']['ranked_candidates']), 30)
        exp = llm.experiments(report, mapping, result, 15)
        self.assertEqual(len(exp['full_rerank']), 30)
        self.assertEqual(len(exp['top_preview']), 15)
        self.assertEqual(exp['fallback'], [])

    def test_reject_invalid_coverage_rank_score_and_schema(self):
        req = self.request(3)
        good = json.loads(response(req))
        for mutate in (
                lambda r: r[0].update(candidate_id='fake'), lambda r: r[0].update(candidate_id='c03'),
                lambda r: r.pop(), lambda r: r[0].update(price=1), lambda r: r[0].update(rank=True),
                lambda r: r[0].update(rank=2), lambda r: r[0].update(score=-1),
                lambda r: r[0].update(score=101), lambda r: r[0].update(score=1),
                lambda r: r[0].update(score='100'), lambda r: r[0].update(risk_level='SAFE'),
                lambda r: r[0].update(ranking_reason='x'*321), lambda r: r[0].update(warnings=['x']*6)):
            changed = json.loads(json.dumps(good))
            mutate(changed['ranked_candidates'])
            with self.assertRaises(llm.RerankUnavailable):
                llm.validate_response(json.dumps(changed), req)
        for body in ('{"ranked_candidates":[],"ranked_candidates":[]}', '[NaN]', '{', 'x'*65537):
            with self.assertRaises(llm.RerankUnavailable):
                llm.validate_response(body, req)

    def test_tied_scores_and_unsorted_response(self):
        req = self.request()
        good = json.loads(response(req))
        good['ranked_candidates'][1]['score'] = 100
        good['ranked_candidates'].reverse()
        rows = llm.validate_response(json.dumps(good), req)['ranked_candidates']
        self.assertEqual([r['rank'] for r in rows], [1, 2])

    def test_active_v51_shared_contract_and_schema(self):
        from opportunities import reranking_prompt as rules
        schema = llm.RankingResult.model_json_schema()
        props = schema['$defs']['RankedCandidate']['properties']
        self.assertEqual(llm.PROMPT_VERSION, 'fa-opportunity-ranking-v5.1')
        self.assertEqual(llm.SCHEMA_VERSION, 'rank-all-score-v3')
        self.assertEqual(llm.VERSION, 'reranking-shadow-v2')
        self.assertEqual(props['rank']['minimum'], rules.MIN_RANK)
        self.assertEqual((props['score']['minimum'], props['score']['maximum']), (0, 100))
        for field, limit in (('opportunity_reason', 220), ('ranking_reason', 320)):
            self.assertEqual(props[field]['minLength'], 1)
            self.assertEqual(props[field]['maxLength'], limit)
            self.assertIn(str(limit), props[field]['description'])
            self.assertIn(f'{field} حداکثر {limit} کاراکتر', llm.PROMPT)
        self.assertEqual(props['warnings']['maxItems'], 5)
        self.assertEqual(props['warnings']['items']['minLength'], 1)
        self.assertEqual(props['warnings']['items']['maxLength'], 180)
        self.assertIn('warnings حداکثر 5', llm.PROMPT)
        self.assertIn('حداکثر 180 کاراکتر', llm.PROMPT)
        self.assertFalse(schema['additionalProperties'])
        self.assertFalse(schema['$defs']['RankedCandidate']['additionalProperties'])

    def test_historical_v5_same_input_contract_and_v51_default(self):
        from unittest.mock import patch
        from opportunities import reranking_prompt_v5 as v5
        from opportunities.reranking_prompt import PROMPT as v4
        from opportunities.reranking_prompt_v51 import PROMPT as active
        self.assertEqual(llm.PROMPT, active)
        self.assertEqual(llm.PROMPT_VERSION, 'fa-opportunity-ranking-v5.1')
        self.assertEqual(v5.PROMPT_VERSION, 'fa-opportunity-ranking-v5')
        self.assertNotEqual(v4, v5.PROMPT)
        for text in ('خریدوفروش', 'رنگ در مدل فعلی تخمین قیمت Feature فعال نیست',
                     'opportunity_reason حداکثر 220', 'ranking_reason حداکثر 320',
                     'warnings حداکثر 5', 'حداکثر 180 کاراکتر', '65536',
                     'false یعنی چنین شواهدی تشخیص داده نشده', 'در دلایل و هشدارها از candidate_id'):
            self.assertIn(text, v5.PROMPT)
        before = self.request()
        schema = llm.RankingResult.model_json_schema()
        with patch.object(llm, 'PROMPT', v5.PROMPT), patch.object(llm, 'PROMPT_VERSION', v5.PROMPT_VERSION):
            changed = self.request()
            self.assertEqual(changed.pop('instruction'), v5.PROMPT)
            self.assertEqual(changed, {k: v for k, v in before.items() if k != 'instruction'})
            self.assertEqual(llm.RankingResult.model_json_schema(), schema)
            self.assertEqual(llm.validate_response(response(dict(changed, instruction=v5.PROMPT)),
                                                   dict(changed, instruction=v5.PROMPT))['ranked_candidates'][0]['rank'], 1)
        self.assertEqual(llm.PROMPT, active)
        self.assertEqual(llm.PROMPT_VERSION, 'fa-opportunity-ranking-v5.1')

    def test_v51_only_two_grounding_revisions(self):
        from unittest.mock import patch
        from opportunities import reranking_prompt_v5 as v5, reranking_prompt_v51 as v51
        self.assertEqual(v51.PROMPT_VERSION, 'fa-opportunity-ranking-v5.1')
        self.assertEqual(v5.PROMPT_VERSION, 'fa-opportunity-ranking-v5')
        self.assertEqual(llm.PROMPT_VERSION, 'fa-opportunity-ranking-v5.1')
        additions = (
            ' نبود مانع شناخته‌شده نیز سرعت، آسانی یا کم‌هزینه‌بودن تماس، کارشناسی یا انتقال را ثابت نمی‌کند؛ در نبود شاهد فقط بگو «در اطلاعات موجود مانع مشخصی گزارش نشده است».',
            ' وضعیت مدارک در مدل فعال، Feature یا بُعد مستقل سطح قیمت نیست؛ اما این موضوع نبود اثر غیرمستقیم آن در قیمت‌های آموزشی را ثابت نمی‌کند. اگر این مسئله برای تحلیل آگهی مرتبط است، بگو تعدیل اختصاصی مدارک احراز نشده و امکان احراز مالکیت و انتقال نیازمند بررسی است؛ ادعا نکن مرجع هیچ اثری از وضعیت مدارک ندارد.',
        )
        restored = v51.PROMPT
        for addition in additions:
            self.assertEqual(restored.count(addition), 1)
            restored = restored.replace(addition, '')
        self.assertEqual(restored, v5.PROMPT)
        before = self.request()
        with patch.object(llm, 'PROMPT', v51.PROMPT), patch.object(llm, 'PROMPT_VERSION', v51.PROMPT_VERSION):
            request = self.request()
            self.assertEqual(request['instruction'], v51.PROMPT)
            self.assertEqual({k:v for k,v in request.items() if k != 'instruction'},
                             {k:v for k,v in before.items() if k != 'instruction'})
            self.assertEqual(len(llm.validate_response(response(request), request)['ranked_candidates']),
                             len(request['candidates']))
        self.assertEqual(llm.PROMPT_VERSION, 'fa-opportunity-ranking-v5.1')

    def test_exact_unicode_text_boundaries_and_fail_closed(self):
        req = self.request(1)
        good = json.loads(response(req))
        row = good['ranked_candidates'][0]
        row.update(opportunity_reason='آ'*220, ranking_reason='آ'*320,
                   warnings=['آ'*180]*5, score=0)
        self.assertEqual(llm.validate_response(json.dumps(good), req), good)
        for field, value in (('opportunity_reason', 'آ'*221), ('opportunity_reason', ''),
                             ('ranking_reason', 'آ'*321), ('ranking_reason', '  '),
                             ('warnings', ['آ']*6), ('warnings', ['آ'*181]),
                             ('warnings', ['']), ('warnings', ['  '])):
            changed = json.loads(json.dumps(good))
            changed['ranked_candidates'][0][field] = value
            result = llm.assess(llm.Reply('OK', json.dumps(changed), 50, 20), req, CONFIG)
            with self.subTest(field=field, value_length=len(value)):
                self.assertEqual(result['reason'], 'RESPONSE_TEXT_LIMIT')
                self.assertEqual(result['status'], 'FAILED')
                self.assertIsNone(result['decision'])

    def test_schema_numeric_constraints_preserve_diagnostics(self):
        req = self.request(1)
        for field, value, reason in (('rank', 0, 'RESPONSE_RANK_INVALID'),
                                     ('score', -1, 'RESPONSE_SCORE_INVALID'),
                                     ('score', 101, 'RESPONSE_SCORE_INVALID')):
            good = json.loads(response(req))
            good['ranked_candidates'][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(llm.RerankUnavailable, reason):
                llm.validate_response(json.dumps(good), req)

    def test_failure_usage_and_token_overrun(self):
        req = self.request()
        for status in ('TIMEOUT','RATE_LIMIT','REQUEST_DAILY_QUOTA','REQUEST_MINUTE_QUOTA',
                       'UNAVAILABLE','REFUSED','TRUNCATED','TRANSPORT_UNKNOWN'):
            result = llm.assess(llm.Reply(status, 'secret raw body'), req, CONFIG)
            self.assertEqual(result['reason'], status)
            self.assertEqual(result['usage_status'], 'UNKNOWN')
            self.assertIsNone(result['decision'])
            self.assertNotIn('secret raw body', json.dumps(result))
        # No client-side output-token limit; keep actual usage and schema validation.
        for tokens in (16001, 32000, 65536):
            result = llm.assess(llm.Reply('OK', response(req), 100, tokens), req, CONFIG)
            self.assertEqual(result['status'], 'VALID')
            self.assertEqual(result['usage']['output_tokens'], tokens)
        self.assertEqual(llm.assess(llm.Reply('OK', response(req), CONFIG.tpm+1, 1),
                                    req, CONFIG)['reason'], 'PROVIDER_TOKEN_OVERRUN')
        self.assertEqual(llm.assess(llm.Reply('OK', '{}', 100, 32000), req, CONFIG)['status'], 'FAILED')
        self.assertEqual(CONFIG.timeout_seconds, 150)
        with self.assertRaises(llm.RerankUnavailable):
            replace(CONFIG, timeout_seconds=151)
        self.assertEqual(llm.assess(llm.Reply('OK', response(req)), req, CONFIG)['usage_status'], 'UNKNOWN')
