"""Deterministic economics and Watchlist; no DB or service imports."""
import json
import unittest
from opportunities import detector as d

PAIR = {('honda', 'click 150'): 7, ('kavir', 'click 150'): 8}
IDS = {7: {('honda', 'click 150')}, 8: {('kavir', 'click 150')}}
KEY = (7, 'Honda', 'Click 150', False, 'DEFAULT', 1402, 2, 1, 'مشکی')


def normalize(value):
    return ' '.join(value.split()).casefold()


def rules(value):
    return d.parse_watchlist(json.dumps(value), PAIR, IDS, normalize)[0]


def ad():
    return dict(token='a', real_brand='Honda', real_model='Click 150', production_year=1402,
                mileage=5000, mileage_bucket=2, price=180_000_000, is_real_price=1,
                flag_installment=0, city='تهران', engine_condition='سالم', document_status='کامل',
                flag_accident=0, flag_engine_issue=0, flag_incomplete_docs=0, flag_swap=0)


def evidence():
    return dict(status='SHADOW_LABELS_READY', labels=dict(motorcycle_model_id=7, is_original=True,
                is_copy=0, model_variant='DEFAULT', production_year=1402, mileage_bucket=2, condition_tier=1),
                diagnostics=dict(engine_issue_severity=0, accident_severity=0, copy_label_decision_reason='trusted_price_consistent',
                                 copy_label_evidence_text=None), reason_codes=[], input_sha256='a'*64)


def cell(low=190_000_000, mid=200_000_000, high=210_000_000, **kw):
    return dict(dict(price_low=low, price_mid=mid, price_high=high, is_reliable=True, is_factory=False,
                reliability_tier='A', publish_state='APPROVED'), **kw)


class DetectorTests(unittest.TestCase):
    def test_watchlist_and_or_exact_default_and_boundaries(self):
        r = rules([{'real_brand': ' Honda ', 'real_model': 'CLICK  150', 'motorcycle_model_id': 7,
                    'model_variant': 'DEFAULT', 'is_copy': 0, 'year_min': 1402, 'year_max': 1402,
                    'mileage_min': 5000, 'mileage_max': 5000, 'cities': ['تهران']},
                   {'motorcycle_model_id': 8, 'cities': []}])
        e = evidence()['labels']
        self.assertTrue(d.watch_match(ad(), e, r))
        for change in ({'mileage': 4999}, {'mileage': 5001}, {'production_year': 1403}, {'city': 'کرج'}):
            self.assertFalse(d.watch_match(dict(ad(), **change), e, r))
        self.assertFalse(d.watch_match(ad(), dict(e, model_variant='ABS'), r))
        self.assertTrue(d.watch_match(ad(), dict(e, motorcycle_model_id=8, model_variant='ABS'), r))
        self.assertEqual(d.parse_watchlist(' ', PAIR, IDS, normalize)[0], [])

    def test_invalid_watchlist_fails_closed(self):
        invalid = [None, {}, [{}], [{'motorcycle_model_id': True}],
                   [{'real_brand': 'Honda'}], [{'motorcycle_model_id': -1}],
                   [{'motorcycle_model_id': 99, 'is_copy': True}],
                   [{'motorcycle_model_id': 7, 'is_copy': True}], [{'motorcycle_model_id': 7, 'year_min': 1404, 'year_max': 1401}],
                   [{'motorcycle_model_id': 7, 'mileage_min': -1}], [{'motorcycle_model_id': 7, 'cities': 'تهران'}],
                   [{'motorcycle_model_id': 7, 'model_variant': ''}], [{'motorcycle_model_id': 7, 'typo': 0}]]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(d.OpportunityUnavailable):
                rules(value)
        for raw in ('[', '[{"motorcycle_model_id":7,"motorcycle_model_id":8}]', '[NaN]'):
            with self.assertRaises((ValueError, d.OpportunityUnavailable)):
                d.parse_watchlist(raw, PAIR, IDS, normalize)

    def test_unresolved_watchlist_rules_do_not_block_valid_rules(self):
        valid = [{'real_brand': 'Honda', 'real_model': 'Click 150', 'is_copy': 0},
                 {'motorcycle_model_id': 8}]
        missing = [{'real_brand': 'Kavir', 'real_model': 'Aerox 155', 'is_copy': 1},
                   {'motorcycle_model_id': 99},
                   {'motorcycle_model_id': 7, 'real_brand': 'Kavir', 'real_model': 'Click 150'}]
        expected = d.parse_watchlist(json.dumps(valid), PAIR, IDS, normalize)
        with self.assertLogs('opportunities.detector', level='WARNING') as logs:
            actual = d.parse_watchlist(json.dumps([valid[0], *missing, valid[1]]),
                                       PAIR, IDS, normalize)
        self.assertEqual(actual, expected)
        self.assertEqual(len(logs.output), 3)
        self.assertIn('index=2 reason=IDENTITY_UNRESOLVED', logs.output[0])
        self.assertTrue(d.watch_match(ad(), evidence()['labels'], actual[0]))
        with self.assertLogs('opportunities.detector', level='WARNING'):
            self.assertEqual(d.parse_watchlist(json.dumps(missing), PAIR, IDS, normalize),
                             ([], d.digest([])))

    def test_native_labels_and_risk_not_reclassification(self):
        r = rules([{'motorcycle_model_id': 7, 'model_variant': 'DEFAULT'}])
        e = evidence()
        e['reason_codes'] = ['COPY_REVIEW_REQUIRED']
        e['diagnostics']['engine_issue_severity'] = 2
        result, reason = d.candidate(dict(ad(), flag_swap=1), e, r, PAIR, normalize, 1405)
        self.assertIsNone(reason)
        self.assertEqual(result['key'], KEY)
        self.assertIn('COPY_REVIEW_REQUIRED', result['risk_codes'])
        self.assertIn('REPAIR_OR_MINOR_ACCIDENT_REVIEW', result['risk_codes'])
        self.assertIn('FLAG_SWAP_REVIEW', result['risk_codes'])
        for change, expected in (({'flag_installment': None}, 'INSTALLMENT_OR_UNKNOWN'),
                                 ({'price': 0}, 'INVALID_PRICE'), ({'mileage': None}, 'INVALID_MILEAGE'),
                                 ({'document_status': 'غیرقابل انتقال'}, 'EXPLICIT_NONTRANSFERABLE'),
                                 ({'title': 'فقط معاوضه'}, 'SWAP_ONLY_EXPLICIT')):
            self.assertEqual(d.candidate(dict(ad(), **change), e, r, PAIR, normalize, 1405)[1], expected)
        for name, code in (('engine_issue_severity', 'SEVERE_ENGINE_REPAIR_REVIEW'),
                           ('accident_severity', 'SEVERE_ACCIDENT_REVIEW')):
            bad = evidence()
            bad['diagnostics'][name] = 3
            result, reason = d.candidate(ad(), bad, r, PAIR, normalize, 1405)
            self.assertIsNone(reason)
            self.assertIn(code, result['risk_codes'])
            self.assertEqual(result['key'], KEY)
            self.assertEqual(d.shortlist([result], {KEY: [cell()]})[0][0]['token'], 'a')
        for change, code in (({'engine_condition': 'نیاز به تعمیر'}, 'SEVERE_ENGINE_REPAIR_REVIEW'),
                             ({'document_status': 'بدون مدارک'}, 'MISSING_DOCUMENTS_REVIEW'),
                             ({'document_status': 'فاقد مدارک'}, 'MISSING_DOCUMENTS_REVIEW')):
            result, reason = d.candidate(dict(ad(), **change), evidence(), r, PAIR, normalize, 1405)
            self.assertIsNone(reason)
            self.assertIn(code, result['risk_codes'])
        e = evidence()
        e['diagnostics']['copy_label_decision_reason'] = 'conflict_price_vs_explicit_vehicle_text'
        result, reason = d.candidate(ad(), e, r, PAIR, normalize, 1405)
        self.assertIsNone(reason)
        self.assertIn('COPY_REVIEW_REQUIRED', result['risk_codes'])

    def test_condition_conflict_uses_detected_tier_with_warning(self):
        r = rules([{'motorcycle_model_id': 7}])
        for tier in (1, 2, 3):
            with self.subTest(tier=tier):
                e = evidence()
                e['labels']['condition_tier'] = tier
                e['reason_codes'] = ['CONDITION_CONFLICT']
                result, reason = d.candidate(ad(), e, r, PAIR, normalize, 1405)
                self.assertIsNone(reason)
                key = KEY[:7] + (tier,) + KEY[8:]
                self.assertEqual(result['key'], key)
                self.assertIn('CONDITION_CONFLICT', result['risk_codes'])
                self.assertEqual(d.shortlist([result], {key: [cell()]})[0][0]['token'], 'a')
                e['reason_codes'].append('CONDITION_UNVERIFIED')
                result, reason = d.candidate(ad(), e, r, PAIR, normalize, 1405)
                self.assertIsNone(reason)
                self.assertIn('CONDITION_UNVERIFIED', result['risk_codes'])
        e = evidence()
        e['labels']['condition_tier'] = None
        e['reason_codes'] = ['CONDITION_CONFLICT']
        self.assertEqual(d.candidate(ad(), e, r, PAIR, normalize, 1405)[1], 'MISSING_CONDITION')

    def test_scientific_diagnostics_do_not_veto_exact_surface_key(self):
        r = rules([{'motorcycle_model_id': 7}])
        e = evidence()
        e['labels'].update(is_copy=1, model_variant='ABS', condition_tier=2)
        e['reason_codes'] = ['VARIANT_CONFLICT', 'MILEAGE_BUCKET_UNVERIFIED']
        e['diagnostics'].update(engine_issue_severity=None,
                                copy_label_decision_reason='conflict_price_vs_explicit_vehicle_text')
        result, reason = d.candidate(ad(), e, r, PAIR, normalize, 1405)
        self.assertIsNone(reason)
        key = (7, 'Honda', 'Click 150', True, 'ABS', 1402, 2, 2, 'مشکی')
        self.assertEqual(result['key'], key)
        self.assertTrue(set(e['reason_codes'] + ['COPY_REVIEW_REQUIRED',
            'SEVERITY_EVIDENCE_UNAVAILABLE']).issubset(result['risk_codes']))
        self.assertEqual(d.shortlist([result], {key: [cell()]})[0][0]['token'], 'a')
        self.assertEqual(d.shortlist([result], {KEY: [cell()]})[1]['a']['reason'], 'NO_SURFACE')
        self.assertEqual(d.candidate(ad(), e, rules([{'motorcycle_model_id': 7, 'is_copy': 0}]),
                                     PAIR, normalize, 1405)[1], 'WATCHLIST_NO_MATCH')
        e['reason_codes'].append('COPY_INPUT_INVALID')
        self.assertEqual(d.candidate(ad(), e, r, PAIR, normalize, 1405)[1], 'MISSING_VARIANT_OR_COPY')
        for field, value, reason in (
                ('motorcycle_model_id', None, 'MISSING_IDENTITY'),
                ('is_copy', None, 'MISSING_VARIANT_OR_COPY'),
                ('model_variant', '', 'MISSING_VARIANT_OR_COPY'),
                ('condition_tier', None, 'MISSING_CONDITION'),
                ('mileage_bucket', 9, 'INVALID_MILEAGE')):
            bad = evidence()
            bad['labels'][field] = value
            self.assertEqual(d.candidate(ad(), bad, r, PAIR, normalize, 1405)[1], reason)

    def test_exact_thresholds_and_no_floor_experiment(self):
        for price, expected in ((180_000_001, []), (180_000_000, ['RELATIVE']), (179_999_999, ['RELATIVE'])):
            v, reason = d.price_decision(price, [cell()])
            self.assertIsNone(reason)
            self.assertEqual(v['paths'], expected)
        for price, expected in ((950_000_001, []), (950_000_000, ['ABSOLUTE']), (949_999_999, ['ABSOLUTE'])):
            v, _ = d.price_decision(price, [cell(975_000_000, 1_000_000_000, 1_010_000_000)])
            self.assertEqual(v['paths'], expected)
        v, _ = d.price_decision(180_000_000, [cell(180_000_000)])
        self.assertTrue(v['relative_without_floor'])
        self.assertFalse(v['paths'])
        self.assertTrue(d.price_decision(140_000_000, [cell()])[0]['extreme_review'])
        self.assertFalse(d.price_decision(140_000_001, [cell()])[0]['extreme_review'])

    def test_duplicate_before_reliability_and_invalid_surface(self):
        for rows, reason in (([], 'NO_SURFACE'), ([cell(), cell(is_reliable=False)], 'AMBIGUOUS_SURFACE'),
                ([cell(is_factory=True)], 'UNRELIABLE_OR_FACTORY'), ([cell(is_reliable=None)], 'UNRELIABLE_OR_FACTORY'),
                ([cell(1)], 'INVALID_SURFACE_PRICE'), ([cell(210_000_000)], 'INVALID_SURFACE_PRICE')):
            self.assertEqual(d.price_decision(180_000_000, rows)[1], reason)
        self.assertFalse(d.price_decision(180_000_000, [cell(reliability_tier='D')])[0]['strict'])

    def test_shortlist_exact_order_and_cap(self):
        candidates = [dict(token=f'{i:02}', key=KEY, price=120_000_000, risk_codes=[], input_sha256='a'*64) for i in reversed(range(35))]
        selected, decisions, counts = d.shortlist(candidates, {KEY: [cell()]})
        self.assertEqual(len(selected), 30)
        self.assertEqual([x['token'] for x in selected], [f'{i:02}' for i in range(30)])
        self.assertEqual(counts['QUALIFIED'], 35)
        self.assertEqual(counts['strict_absolute_with_floor'], 35)
        self.assertEqual(decisions['34']['status'], 'SHORTLIST_LIMIT')
        self.assertEqual(d.shortlist(candidates, {})[1]['00']['reason'], 'NO_SURFACE')
