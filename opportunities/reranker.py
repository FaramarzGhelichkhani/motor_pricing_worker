"""Phase 6: structured-only Shadow LLM contract. No provider or network imports."""
from dataclasses import dataclass
from datetime import date
import json
import math
import re
from . import detector as d

VERSION = 'reranking-shadow-v1'
PROMPT_VERSION = 'structured-review-v1'
SCHEMA_VERSION = 'closed-reasons-v1'
PROMPT = ("Rank only supplied candidate IDs, using the supplied structured evidence. "
          "Never alter labels, prices or eligibility; no tools or external knowledge. "
          "Group and local history are observational, not independent confirmation. "
          "Return JSON selected and rejected, each ID exactly once, consecutive selected ranks. "
          "Use only each candidate's allowed reason codes and warnings. Zero selected is valid. "
          "Do not assert actual mechanical safety, sale, profit or market confirmation.")
VARIANTS = frozenset('DEFAULT AIR_COOLING LIQUID_COOLING KEYLESS TURBO NEW_FACE NEO CBS RIDE_MODES SINGLE_CYLINDER TWIN_CYLINDER FOUR_CYLINDER ABS TCS THAILAND INDONESIA'.split())
RISKS = frozenset('COPY_REVIEW_REQUIRED PUBLICATION_DATE_UNVERIFIED REPAIR_OR_MINOR_ACCIDENT_REVIEW FLAG_ACCIDENT_REVIEW FLAG_ENGINE_ISSUE_REVIEW FLAG_INCOMPLETE_DOCS_REVIEW FLAG_SWAP_REVIEW DOCUMENT_STATUS_UNKNOWN CITY_UNKNOWN EXTREME_DISCOUNT_REVIEW'.split())
VETO = frozenset(('TECHNICAL_RISK', 'DOCUMENT_RISK', 'MARKET_CONFLICT', 'EXTREME_DISCOUNT'))
MAX_RESPONSE_BYTES = 65536


class RerankUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    model: str
    input_tokens: int
    output_tokens: int
    reservation_microusd: int
    daily_microusd: int
    timeout_seconds: int
    max_selected: int = 15

    def __post_init__(self):
        if not isinstance(self.model, str) or not re.fullmatch(r'[A-Za-z0-9._/-]{1,100}', self.model):
            raise RerankUnavailable('MODEL_INVALID')
        for name, ceiling in (('input_tokens', 100000), ('output_tokens', 16000),
                              ('reservation_microusd', 10**9), ('daily_microusd', 10**10),
                              ('timeout_seconds', 120), ('max_selected', 15)):
            value = getattr(self, name)
            if type(value) is not int or not (0 if name == 'max_selected' else 1) <= value <= ceiling:
                raise RerankUnavailable('LIMIT_INVALID')
        if self.reservation_microusd > self.daily_microusd:
            raise RerankUnavailable('BUDGET_INVALID')


@dataclass(frozen=True)
class Reply:
    """Provider adapter contract: one attempt, no tools, total billed tokens/cost.

    Adapter must enforce its own transport deadline and approved billing ceiling.
    Unknown usage is None; never infer zero from missing metadata.
    """
    status: str
    body: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_microusd: int | None = None


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _numbers(source, names):
    return {k: _number(source.get(k)) for k in names}


def build_request(report, frame, config):
    """Only a closed, structured projection crosses the provider boundary.

    No token, URL, title/description, city name, arbitrary model/brand text,
    raw payload, sample identity or stored free-form diagnostics are sent.
    """
    shortlist = report['shortlist']
    if not isinstance(shortlist, list) or len(shortlist) > 30:
        raise RerankUnavailable('SHORTLIST_INVALID')
    if len({c['token'] for c in shortlist}) != len(shortlist):
        raise RerankUnavailable('SHORTLIST_INVALID')
    source = frame.set_index('token', verify_integrity=True).to_dict('index')
    mapping, groups, group_ids, candidates = {}, {}, {}, []
    for rank, c in enumerate(shortlist, 1):
        if c['rank'] != rank or c['token'] not in source:
            raise RerankUnavailable('SHORTLIST_INVALID')
        cid = f'c{rank:02d}'
        mapping[cid] = c['token']
        a, labels, econ = source[c['token']], c['labels'], c['economics']
        variant = labels['model_variant']
        if not isinstance(variant, str) or not set(variant.split('+')) <= VARIANTS:
            raise RerankUnavailable('VARIANT_CONTRACT_INVALID')
        gid = c['group_id']
        if gid not in group_ids:
            group_ids[gid] = f'g{len(group_ids)+1:02d}'
            group = report['groups'][gid]
            history = group.get('median_history', [])
            # ISO dates only, not arbitrary history payload strings.
            groups[group_ids[gid]] = dict(_numbers(group, ('tested_samples', 'mape', 'coverage_percent', 'total_surface_cells', 'publishable_cells')),
                statistics=_numbers(group.get('statistics', {}), ('total_samples', 'samples_last_month', 'price_p10', 'price_p50', 'price_p90')),
                median_history=[{'date': date.fromisoformat(x['date']).isoformat(), 'median_toman': _number(x.get('group_median_toman'))} for x in history[-32:]],
                available=group.get('status') == 'OBSERVATIONAL')
        cell, local = econ['cell'], c['local_market']
        risks = sorted(set(c['risk_codes']) & RISKS)
        if set(c['risk_codes']) - RISKS:
            risks.append('OTHER_REVIEW')
        warnings = risks + ['MANUAL_RELEASE_PIN', 'LOCAL_UNVERIFIED']
        assessment = local.get('observational_assessment')
        if assessment not in ('WEAK_CONFIRMATION', 'CONTRADICTED', 'INSUFFICIENT_DATA'):
            assessment = 'INSUFFICIENT_DATA'
        allowed_reject = ['LOW_PRIORITY', 'INSUFFICIENT_EVIDENCE']
        if set(risks) & {'REPAIR_OR_MINOR_ACCIDENT_REVIEW', 'FLAG_ENGINE_ISSUE_REVIEW', 'FLAG_ACCIDENT_REVIEW'}:
            allowed_reject.append('TECHNICAL_RISK')
        if set(risks) & {'DOCUMENT_STATUS_UNKNOWN', 'FLAG_INCOMPLETE_DOCS_REVIEW'}:
            allowed_reject.append('DOCUMENT_RISK')
        if assessment == 'CONTRADICTED':
            allowed_reject.append('MARKET_CONFLICT')
        if econ['extreme_review'] is True:
            allowed_reject.append('EXTREME_DISCOUNT')
        candidates.append(dict(candidate_id=cid, group_id=group_ids[gid], math_rank=rank,
            identity=dict(_numbers(labels, ('motorcycle_model_id', 'production_year', 'mileage_bucket', 'condition_tier')),
                          is_copy=int(labels['is_copy']), is_original=int(labels['is_original']) if labels.get('is_original') in (0, 1) else None),
            variant=variant, condition=_numbers(a, ('mileage', 'technical_score', 'flag_accident', 'flag_engine_issue', 'flag_new')),
            price_toman=c['price'], surface=_numbers(cell, ('price_low', 'price_mid', 'price_high')),
            economics=_numbers(econ, ('dmid', 'dlow', 'gmid', 'glow', 'w')),
            strict_quality=econ['strict'] is True, extreme=econ['extreme_review'] is True,
            risks=risks, local=dict(_numbers(local, ('sample_size_after_filters', 'availability_known_n', 'median_toman', 'mad_toman', 'empirical_percentile')),
                                    assessment=assessment, independent_confirmation=False),
            allowed_select=['PRICE_DISCOUNT', 'CONDITION_CONTEXT'] + (['MARKET_CONTEXT'] if groups[group_ids[gid]]['available'] else []),
            allowed_reject=allowed_reject, allowed_warnings=warnings))
    # Provider-neutral schema; per-ID evidence restrictions are checked locally.
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['selected', 'rejected'], 'properties': {}}
    for key in ('selected', 'rejected'):
        chosen = key == 'selected'
        properties = {'candidate_id': {'type': 'string', 'enum': list(mapping)},
                      'reason_code': {'type': 'string', 'enum': sorted({r for c in candidates for r in c['allowed_select' if chosen else 'allowed_reject']})}}
        if chosen:
            properties.update(rank={'type': 'integer', 'minimum': 1, 'maximum': 15},
                              risk_level={'type': 'string', 'enum': ['LOW', 'MEDIUM', 'HIGH']},
                              warnings={'type': 'array', 'maxItems': 14, 'items': {'type': 'string', 'enum': sorted({w for c in candidates for w in c['allowed_warnings']})}})
        schema['properties'][key] = {'type': 'array', 'maxItems': config.max_selected if chosen else 30,
            'items': {'type': 'object', 'additionalProperties': False, 'required': list(properties), 'properties': properties}}
    request = {'prompt_version': PROMPT_VERSION, 'schema_version': SCHEMA_VERSION, 'instruction': PROMPT,
               'max_selected': config.max_selected, 'groups': groups, 'candidates': candidates, 'response_schema': schema}
    # Conservative byte ceiling for the prototype, NOT a provider token count.
    if len(json.dumps(request, ensure_ascii=True, allow_nan=False).encode()) + 256 > config.input_tokens:
        raise RerankUnavailable('INPUT_BUDGET_EXCEEDED')
    return request, mapping


def validate_response(body, request):
    if not isinstance(body, str) or len(body) > MAX_RESPONSE_BYTES:
        raise RerankUnavailable('RESPONSE_SIZE_OR_TYPE')
    try:
        if len(body.encode('utf-8')) > MAX_RESPONSE_BYTES:
            raise RerankUnavailable('RESPONSE_SIZE_OR_TYPE')
    except UnicodeError:
        raise RerankUnavailable('RESPONSE_JSON_INVALID') from None
    try:
        result = d.parse_json(body)
    except (ValueError, d.OpportunityUnavailable, RecursionError):
        raise RerankUnavailable('RESPONSE_JSON_INVALID') from None
    if type(result) is not dict or set(result) != {'selected', 'rejected'}:
        raise RerankUnavailable('RESPONSE_SCHEMA_INVALID')
    selected, rejected = result['selected'], result['rejected']
    allowed = {c['candidate_id']: c for c in request['candidates']}
    if (type(selected) is not list or type(rejected) is not list or len(selected) > request['max_selected']
            or len(selected) + len(rejected) != len(allowed)):
        raise RerankUnavailable('RESPONSE_COVERAGE_INVALID')
    seen, ranks = set(), set()
    for rows, chosen in ((selected, True), (rejected, False)):
        for item in rows:
            fields = {'candidate_id', 'reason_code'} | ({'rank', 'risk_level', 'warnings'} if chosen else set())
            if type(item) is not dict or set(item) != fields or type(item['candidate_id']) is not str:
                raise RerankUnavailable('RESPONSE_SCHEMA_INVALID')
            cid = item['candidate_id']
            if cid not in allowed or cid in seen:
                raise RerankUnavailable('RESPONSE_ID_INVALID')
            seen.add(cid)
            evidence = allowed[cid]
            if item['reason_code'] not in evidence['allowed_select' if chosen else 'allowed_reject']:
                raise RerankUnavailable('RESPONSE_REASON_UNSUPPORTED')
            if chosen:
                rank, warnings = item['rank'], item['warnings']
                if (type(rank) is not int or rank in ranks or not 1 <= rank <= len(selected)
                        or item['risk_level'] not in ('LOW', 'MEDIUM', 'HIGH') or type(warnings) is not list
                        or any(type(w) is not str or w not in evidence['allowed_warnings'] for w in warnings)
                        or len(warnings) != len(set(warnings))):
                    raise RerankUnavailable('RESPONSE_SELECTION_INVALID')
                ranks.add(rank)
    return {'selected': sorted(selected, key=lambda x: x['rank']), 'rejected': rejected}


def assess(reply, request, config):
    """Never retain raw provider body or exception text; no partial response use."""
    usage = {k: getattr(reply, k, None) for k in ('input_tokens', 'output_tokens', 'cost_microusd')}
    known = all(type(v) is int and v >= 0 for v in usage.values())
    if any(v is not None and (type(v) is not int or v < 0) for v in usage.values()):
        known = False
    over = any(type(usage[k]) is int and usage[k] > limit for k, limit in (
        ('input_tokens', config.input_tokens), ('output_tokens', config.output_tokens), ('cost_microusd', config.reservation_microusd)))
    result = {'status': 'FAILED', 'reason': None, 'decision': None, 'usage_status': 'KNOWN' if known else 'UNKNOWN',
              'usage': {k: v if type(v) is int and v >= 0 else None for k, v in usage.items()}, 'budget_overrun': over,
              'fallback_authorized': False, 'fallback_ids': []}
    if over:
        result['reason'] = 'PROVIDER_BUDGET_OVERRUN'
    elif not isinstance(reply, Reply) or reply.status != 'OK':
        result['reason'] = reply.status if isinstance(reply, Reply) and reply.status in ('TIMEOUT', 'RATE_LIMIT', 'UNAVAILABLE', 'REFUSED', 'TRUNCATED', 'TRANSPORT_UNKNOWN') else 'TRANSPORT_UNKNOWN'
    else:
        try:
            result['decision'] = validate_response(reply.body, request)
            result['status'] = 'VALID'
        except RerankUnavailable as exc:
            result['reason'] = str(exc)
    return result


def experiments(request, result):
    ids = [c['candidate_id'] for c in request['candidates']]
    local = [c['candidate_id'] for c in request['candidates'] if c['local']['assessment'] != 'CONTRADICTED']
    decision = result['decision']
    # Descriptive comparison only; never grant a fallback/send authorization.
    return {'math': ids, 'math_plus_local': local, 'risk_veto': None if decision is None else
            [cid for cid in local if cid not in {r['candidate_id'] for r in decision['rejected'] if r['reason_code'] in VETO}],
            'full_rerank': None if decision is None else [r['candidate_id'] for r in decision['selected']],
            'fallback': [], 'fallback_reason': 'INDEPENDENT_EVIDENCE_AND_CALIBRATION_UNAVAILABLE'}
