"""Phase 5 shadow economics and exact Watchlist. No fitting or I/O."""
from collections import Counter
from fractions import Fraction
import hashlib
import json
import logging
import math

VERSION = 'opportunity-shadow-v2'
MAX_KEYS = 2000
MAX_SHORTLIST = 30
GROUP = ('motorcycle_model_id', 'real_brand', 'real_model', 'is_copy', 'model_variant')
KEY = GROUP + ('year', 'mileage_bucket', 'condition_tier', 'color')


class OpportunityUnavailable(RuntimeError):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def parse_json(value):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise OpportunityUnavailable('DUPLICATE_JSON_KEY')
            result[k] = v
        return result
    def invalid(_):
        raise OpportunityUnavailable('NONFINITE_JSON')
    return json.loads(value, object_pairs_hook=pairs, parse_constant=invalid)


def integer(value):
    # Labels stored in JSON may be integral float after an unmatched join.
    if type(value) is int or (type(value) is float and math.isfinite(value) and value.is_integer()):
        return int(value)
    return None


def text_value(value):
    return isinstance(value, str) and bool(value.strip())


def identity_maps(snapshot, normalize):
    by_pair, by_id = {}, {}
    for row in snapshot.to_dict('records'):
        pair = (row['__brand_key'], row['__model_key'])
        mid = integer(row['motorcycle_model_id'])
        if mid is None or mid <= 0 or pair in by_pair:
            raise OpportunityUnavailable('IDENTITY_INVALID')
        by_pair[pair] = mid
        by_id.setdefault(mid, set()).add(pair)
    return by_pair, by_id


def parse_watchlist(raw, by_pair, by_id, normalize):
    try:
        rules = parse_json(raw) if raw.strip() else []
    except (ValueError, OpportunityUnavailable):
        raise OpportunityUnavailable('WATCHLIST_INVALID_JSON') from None
    allowed = {'motorcycle_model_id', 'real_brand', 'real_model', 'is_copy', 'model_variant',
               'year_min', 'year_max', 'mileage_min', 'mileage_max', 'cities'}
    if not isinstance(rules, list) or len(rules) > 200:
        raise OpportunityUnavailable('WATCHLIST_INVALID')
    resolved = []
    for index, rule in enumerate(rules, 1):
        if not isinstance(rule, dict) or set(rule) - allowed:
            raise OpportunityUnavailable('WATCHLIST_INVALID')
        mid = rule.get('motorcycle_model_id')
        brand, model = rule.get('real_brand'), rule.get('real_model')
        if mid is not None and (type(mid) is not int or mid <= 0):
            raise OpportunityUnavailable('WATCHLIST_IDENTITY_INVALID')
        if brand is not None or model is not None:
            if not text_value(brand) or not text_value(model):
                raise OpportunityUnavailable('WATCHLIST_IDENTITY_INVALID')
            found = by_pair.get((normalize(brand), normalize(model)))
        elif mid is not None:
            found = mid
        else:
            raise OpportunityUnavailable('WATCHLIST_IDENTITY_INVALID')
        copy, variant = rule.get('is_copy'), rule.get('model_variant')
        if copy is not None and (type(copy) is not int or copy not in (0, 1)):
            raise OpportunityUnavailable('WATCHLIST_INVALID')
        if variant is not None and not text_value(variant):
            raise OpportunityUnavailable('WATCHLIST_INVALID')
        for name, low, high in (('year', 1300, 1600), ('mileage', 0, 2**31-1)):
            lo, hi = rule.get(name+'_min'), rule.get(name+'_max')
            if any(v is not None and (type(v) is not int or not low <= v <= high) for v in (lo, hi)) or (lo is not None and hi is not None and lo > hi):
                raise OpportunityUnavailable('WATCHLIST_RANGE_INVALID')
        cities = rule.get('cities')
        if cities is not None and (not isinstance(cities, list) or not all(text_value(c) for c in cities)):
            raise OpportunityUnavailable('WATCHLIST_INVALID')
        # A missing/ambiguous catalog entry affects this rule only. Never
        # substitute another model, or broaden the rule by dropping a constraint.
        if (found is None or len(by_id.get(found, ())) != 1
                or (mid is not None and mid != found)):
            logging.getLogger(__name__).warning(
                'WATCHLIST_RULE_SKIPPED index=%d reason=IDENTITY_UNRESOLVED', index)
            continue
        resolved.append(dict(rule, motorcycle_model_id=found))
    return resolved, digest(resolved)


def watch_match(ad, labels, rules):
    for rule in rules:
        if labels['motorcycle_model_id'] != rule['motorcycle_model_id']:
            continue
        if any(rule.get(k) is not None and rule[k] != labels[k] for k in ('is_copy', 'model_variant')):
            continue
        if any((rule.get(name+'_min') is not None and ad[field] < rule[name+'_min']) or
               (rule.get(name+'_max') is not None and ad[field] > rule[name+'_max'])
               for name, field in (('year', 'production_year'), ('mileage', 'mileage'))):
            continue
        if rule.get('cities') and ad.get('city') not in rule['cities']:
            continue
        return True
    return False


def candidate(ad, evidence, rules, by_pair, normalize, year):
    """Project processed and enriched labels onto an exact Surface key."""
    labels = evidence.get('labels')
    if evidence.get('status') not in ('SHADOW_LABELS_READY', 'REVIEW_REQUIRED') or not isinstance(labels, dict):
        return None, 'ENRICHMENT_NOT_USABLE'
    mid = integer(labels.get('motorcycle_model_id'))
    if mid is None or mid <= 0 or not all(text_value(ad.get(k)) for k in ('real_brand', 'real_model')) or by_pair.get((normalize(ad['real_brand']), normalize(ad['real_model']))) != mid:
        return None, 'MISSING_IDENTITY'
    copy, variant = integer(labels.get('is_copy')), labels.get('model_variant')
    if copy not in (0, 1) or not text_value(variant):
        return None, 'MISSING_VARIANT_OR_COPY'
    y, km, bucket, condition = (integer(ad.get('production_year')), integer(ad.get('mileage')), integer(labels.get('mileage_bucket')), integer(labels.get('condition_tier')))
    if y is None or not 0 < y <= year:
        return None, 'INVALID_YEAR'
    if km is None or km < 0 or bucket not in range(9):
        return None, 'INVALID_MILEAGE'
    if condition not in (1, 2, 3):
        return None, 'MISSING_CONDITION'
    p = integer(ad.get('price'))
    if p is None or p <= 0 or integer(ad.get('is_real_price')) != 1:
        return None, 'INVALID_PRICE'
    if integer(ad.get('flag_installment')) != 0:
        return None, 'INSTALLMENT_OR_UNKNOWN'
    diagnostics = evidence.get('diagnostics', {})
    reasons = evidence.get('reason_codes', [])
    if not isinstance(diagnostics, dict) or not isinstance(reasons, list):
        return None, 'ENRICHMENT_NOT_USABLE'
    if not all(isinstance(reason, str) for reason in reasons):
        return None, 'ENRICHMENT_NOT_USABLE'
    # The scientific labels are authoritative for pricing. Diagnostics describe
    # their uncertainty; they must not independently veto a valid Surface key.
    # An invalid raw copy value is exceptional: enrichment can fill it with 0,
    # which is not an authoritative original/copy label.
    if 'COPY_INPUT_INVALID' in reasons:
        return None, 'MISSING_VARIANT_OR_COPY'
    severities = [integer(diagnostics.get(k)) for k in ('engine_issue_severity', 'accident_severity')]
    if ad.get('document_status') == 'غیرقابل انتقال':
        return None, 'EXPLICIT_NONTRANSFERABLE'
    if any(isinstance(ad.get(k), str) and ad[k].strip() in ('فقط معاوضه', 'صرفا معاوضه', 'صرفاً معاوضه') for k in ('title', 'description')):
        return None, 'SWAP_ONLY_EXPLICIT'
    if not watch_match(ad, labels, rules):
        return None, 'WATCHLIST_NO_MATCH'
    risk = list(reasons)
    copy_reason = diagnostics.get('copy_label_decision_reason')
    if isinstance(copy_reason, str) and (copy_reason.startswith('conflict_') or copy_reason in ('title_model_mismatch_frozen', 'missing_identity_frozen', 'invalid_copy_label_frozen', 'invalid_price_or_installment_frozen')):
        risk.append('COPY_REVIEW_REQUIRED')
    if any(v not in (0, 2, 3) for v in severities):
        risk.append('SEVERITY_EVIDENCE_UNAVAILABLE')
    if severities[0] == 3 or ad.get('engine_condition') == 'نیاز به تعمیر':
        risk.append('SEVERE_ENGINE_REPAIR_REVIEW')
    if severities[1] == 3:
        risk.append('SEVERE_ACCIDENT_REVIEW')
    if ad.get('document_status') in ('بدون مدارک', 'فاقد مدارک'):
        risk.append('MISSING_DOCUMENTS_REVIEW')
    if 2 in severities:
        risk.append('REPAIR_OR_MINOR_ACCIDENT_REVIEW')
    for flag in ('flag_accident', 'flag_engine_issue', 'flag_incomplete_docs', 'flag_swap'):
        if integer(ad.get(flag)) != 0:
            risk.append(flag.upper()+'_REVIEW')
    if not text_value(ad.get('document_status')):
        risk.append('DOCUMENT_STATUS_UNKNOWN')
    if not text_value(ad.get('city')):
        risk.append('CITY_UNKNOWN')
    key = (mid, ad['real_brand'], ad['real_model'], bool(copy), variant, y, bucket, condition, 'مشکی')
    return {'token': ad['token'], 'key': key, 'price': p, 'city': ad.get('city'), 'mileage': km,
            'risk_codes': sorted(set(risk)), 'input_sha256': evidence['input_sha256'],
            'labels': labels, 'diagnostics': diagnostics}, None


def price_decision(price, rows):
    if not rows:
        return None, 'NO_SURFACE'
    if len(rows) != 1:
        return None, 'AMBIGUOUS_SURFACE'
    cell = rows[0]
    if cell['is_reliable'] is not True or cell['is_factory'] is not False:
        return None, 'UNRELIABLE_OR_FACTORY'
    low, mid, high = (integer(cell.get(k)) for k in ('price_low', 'price_mid', 'price_high'))
    if None in (low, mid, high) or not 1 < low <= mid <= high or type(price) is not int or price <= 0:
        return None, 'INVALID_SURFACE_PRICE'
    gap, glow = mid-price, low-price
    relative = 10*gap >= mid and gap >= 20_000_000
    absolute = 20*gap >= mid and gap >= 50_000_000
    below = price < low
    strict = cell['reliability_tier'] in ('A', 'B', 'C') and cell['publish_state'] in ('APPROVED', 'APPROVED_OOF_MODERATE')
    return {'cell': dict(cell, price_low=low, price_mid=mid, price_high=high), 'strict': strict, 'relative_without_floor': relative, 'absolute_without_floor': absolute,
            'paths': [name for name, ok in (('RELATIVE', relative), ('ABSOLUTE', absolute)) if ok and below],
            'below_floor': below, 'dmid': gap/mid, 'dlow': glow/low, 'gmid': gap, 'glow': glow,
            'r': math.log(mid/price), 'w': (high-low)/mid, 'extreme_review': 10*gap >= 3*mid}, None


def shortlist(candidates, surfaces):
    decisions, selected, counts = {}, [], Counter()
    for ad in candidates:
        token, key = ad['token'], ad['key']
        result, reason = price_decision(ad['price'], surfaces.get(key, []))
        if reason:
            decisions[token] = {'reason': reason}
            counts[reason] += 1
            continue
        counts['BASE'] += 1
        counts['STRICT'] += int(result['strict'])
        for path in ('relative', 'absolute'):
            counts[path+'_without_floor'] += int(result[path+'_without_floor'])
            counts[path+'_with_floor'] += int(result['below_floor'] and result[path+'_without_floor'])
        for path in ('relative', 'absolute'):
            counts['strict_'+path+'_without_floor'] += int(result['strict'] and result[path+'_without_floor'])
            counts['strict_'+path+'_with_floor'] += int(result['strict'] and result['below_floor'] and result[path+'_without_floor'])
        decisions[token] = dict(result, key=list(key), price=ad['price'], input_sha256=ad['input_sha256'],
                                risk_codes=ad['risk_codes'], status='QUALIFIED' if result['paths'] else 'ECONOMIC_FILTER_NOT_MET')
        if result['paths']:
            selected.append(dict(ad, economics=result, risk_codes=ad['risk_codes'] + (['EXTREME_DISCOUNT_REVIEW'] if result['extreme_review'] else [])))
    # Exact ratio order (equivalent to R), then gap then token; no double counting.
    selected.sort(key=lambda c: (-Fraction(c['economics']['gmid'], c['economics']['cell']['price_mid']), -c['economics']['gmid'], c['token']))
    counts['QUALIFIED'] = len(selected)
    counts['SHORTLIST'] = min(len(selected), MAX_SHORTLIST)
    for i, ad in enumerate(selected):
        decisions[ad['token']]['status'] = 'SHORTLISTED' if i < MAX_SHORTLIST else 'SHORTLIST_LIMIT'
    return selected[:MAX_SHORTLIST], decisions, dict(counts)
