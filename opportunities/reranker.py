"""Phase 6: compact, full-list reranking. No scientific decisions or I/O."""
from dataclasses import dataclass
import json
import math
import os
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from . import detector as d
from .reranking_prompt import (PROMPT, MIN_SCORE, MAX_SCORE, MIN_RANK,
    OPPORTUNITY_REASON_LIMIT, RANKING_REASON_LIMIT, MAX_WARNINGS, WARNING_LIMIT, MAX_RESPONSE_BYTES)

VERSION = 'reranking-shadow-v2'
PROMPT_VERSION = 'fa-opportunity-ranking-v4'
SCHEMA_VERSION = 'rank-all-score-v3'
PRIMARY = 'gemini-4-hydrogen'
RESERVE = 'gemini-3.8-flash'
FLAGS = ('flag_accident', 'flag_engine_issue', 'flag_service', 'flag_new_consumables',
         'flag_incomplete_docs', 'flag_urgent', 'flag_swap')
# Strip ordinary links in free text, including scheme-less domains.
_URL_RE = re.compile(
    r"(?:[a-z][a-z0-9+.-]*://|(?<!\w)//|(?<!\w)www\.)[^\s<>\"'«»،؛]+"
    r"|(?<![\w@.-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,63}\b"
    r"(?::[0-9]+)?(?:[/?#][^\s<>\"'«»،؛]*)?", re.IGNORECASE)
# Lightweight script check, not a semantic language detector.
_PERSIAN_WORD = re.compile(r'[آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیكيۀءؤئأإ]{2,}')


class RerankUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    model: str = PRIMARY
    reserve_model: str = RESERVE
    max_candidates: int = 30
    max_per_run: int = 15
    timeout_seconds: int = 60
    input_byte_limit: int = 120000
    output_tokens: int = 16000
    rpd: int = 20
    rpm: int = 5
    tpm: int = 250000

    def __post_init__(self):
        if {self.model, self.reserve_model} != {PRIMARY, RESERVE}:
            raise RerankUnavailable('MODEL_NOT_APPROVED')
        for field, low, high in (
            ('max_candidates', 1, 30), ('max_per_run', 0, 15),
            ('timeout_seconds', 1, 120), ('input_byte_limit', 1, 120000),
            ('output_tokens', 1, 16000), ('rpd', 1, 20), ('rpm', 1, 5),
            ('tpm', 1, 250000)):
            value = getattr(self, field)
            if type(value) is not int or not low <= value <= high:
                raise RerankUnavailable('LIMIT_INVALID')

    @classmethod
    def from_env(cls):
        return cls(model=os.getenv('OPPORTUNITY_LLM_MODEL', PRIMARY),
                   reserve_model=os.getenv('OPPORTUNITY_LLM_FALLBACK_MODEL', RESERVE),
                   max_candidates=int(os.getenv('OPPORTUNITY_MAX_CANDIDATES', '30')),
                   max_per_run=int(os.getenv('OPPORTUNITY_MAX_PER_RUN', '15')))


@dataclass(frozen=True)
class Reply:
    status: str
    body: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class RankedCandidate(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    candidate_id: str = Field(description="Exact temporary ID from the request; no new IDs.")
    rank: int = Field(ge=MIN_RANK, description="Unique consecutive rank in this batch.")
    score: int = Field(ge=MIN_SCORE, le=MAX_SCORE,
                       description="Relative pursuit attractiveness in this batch, not a probability.")
    risk_level: Literal['LOW', 'MEDIUM', 'HIGH', 'UNKNOWN'] = Field(
        description="Risk from available evidence, independent of opportunity rank.")
    opportunity_reason: str = Field(min_length=1, max_length=OPPORTUNITY_REASON_LIMIT,
        description=f"Persian main advantage and key caveat; 1–{OPPORTUNITY_REASON_LIMIT} characters.")
    ranking_reason: str = Field(min_length=1, max_length=RANKING_REASON_LIMIT,
        description=f"Persian comparative rationale; 1–{RANKING_REASON_LIMIT} characters.")
    warnings: list[Annotated[str, Field(min_length=1, max_length=WARNING_LIMIT,
        description=f"Evidence-based Persian warning; 1–{WARNING_LIMIT} characters.")]] = Field(
        max_length=MAX_WARNINGS,
        description=f"At most {MAX_WARNINGS} warnings, most important first; [] if none.")


class RankingResult(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    ranked_candidates: list[RankedCandidate] = Field(
        description="All input candidate IDs exactly once, in ascending rank order.")


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _flag(value):
    return bool(value) if type(value) in (bool, int, float) and value in (0, 1) else None


def _text(value, limit, excluded=(), identifiers=()):
    if not isinstance(value, str):
        return None
    # Redact before truncation, including known IDs embedded in other text.
    value = _URL_RE.sub(' ', value)
    for identifier in identifiers:
        value = value.replace(identifier, ' ')
    for part in excluded:
        if isinstance(part, str) and part.strip():
            value = re.sub(r'(?<!\w)'+re.escape(part.strip())+r'(?!\w)', ' ', value)
    value = ' '.join(value.split())
    data = value.encode('utf-8')
    if len(data) > limit:
        # Keep both ends of a long description. The model knows it may be partial.
        half = (limit-8)//2
        value = data[:half].decode('utf-8', 'ignore')+' … '+data[-half:].decode('utf-8', 'ignore')
    return value


def request_size(request):
    # Conservative local byte gate, not a provider tokenizer. No count_tokens call.
    return len(json.dumps(request, ensure_ascii=False, allow_nan=False).encode()) + len(
        json.dumps(RankingResult.model_json_schema(), ensure_ascii=False).encode()) + 1024


def build_request(report, frame, extras, market, config):
    shortlist = report['shortlist'][:config.max_candidates]
    if len(report['shortlist']) > 30 or len({c['token'] for c in shortlist}) != len(shortlist):
        raise RerankUnavailable('SHORTLIST_INVALID')
    source = frame.loc[frame['token'].isin([c['token'] for c in shortlist])].set_index(
        'token', verify_integrity=True).to_dict('index')
    groups, years, exact, candidates, mapping = {}, {}, {}, [], {}
    group_ids, year_ids, exact_ids = {}, {}, {}
    identifiers = {c['token'] for c in shortlist}
    identifiers.update(extras[c['token']].get('url') for c in shortlist)
    identifiers = sorted((v for v in identifiers if isinstance(v, str) and v),
                         key=lambda v: (-len(v), v))
    # Do not expose the math order even indirectly through candidate numbering.
    for index, c in enumerate(sorted(shortlist, key=lambda a: d.digest(a['token'])), 1):
        token, key = c['token'], c['key']
        a, x, econ = source[token], extras[token], c['economics']
        cid = f'c{index:02d}'
        mapping[cid] = token
        group = c['group_id']
        gid = group_ids.setdefault(group, f'g{len(group_ids)+1:02d}')
        if gid not in groups:
            stats = report['groups'][group].get('statistics', {})
            groups[gid] = dict(total_samples=_number(stats.get('total_samples')),
                               samples_last_month=_number(stats.get('samples_last_month')),
                               group_median_toman=_number(stats.get('price_p50')))
        year_key = tuple(key[:6])+(c.get('city'),)
        exact_key = tuple(key[:8])+(c.get('city'),)
        yid = year_ids.setdefault(year_key, f'y{len(year_ids)+1:02d}')
        eid = exact_ids.setdefault(exact_key, f's{len(exact_ids)+1:02d}')
        observed = market[token]
        years.setdefault(yid, {k: observed[k] for k in ('same_year_samples_30d', 'same_year_median_toman')})
        exact.setdefault(eid, {k: observed[k] for k in ('exact_samples_30d', 'exact_median_toman')})
        cell = econ['cell']
        score = _number(a.get('technical_score'))
        excluded = (x.get('city'), x.get('district'))
        candidates.append(dict(candidate_id=cid, group_id=gid, same_year_id=yid, exact_id=eid,
            real_brand=key[1], real_model=key[2], is_copy=bool(key[3]), model_variant=key[4],
            production_year=key[5], mileage=_number(a.get('mileage')),
            title=_text(a.get('title'), 300, excluded, identifiers),
            description=_text(a.get('description'), 2200, excluded, identifiers),
            engine_condition=_text(a.get('engine_condition'), 120, excluded, identifiers),
            body_condition=_text(a.get('body_condition'), 120, excluded, identifiers),
            document_status=_text(x.get('document_status'), 120, excluded, identifiers),
            technical_score=score if score in (1, 2, 3, 4, 5) else None,
            flags={k: _flag(a[k] if k in a else x.get(k)) for k in FLAGS},
            price_toman=c['price'], price_low=cell['price_low'], price_mid=cell['price_mid'],
            price_high=cell['price_high'], discount_percent=round(100*econ['dmid'], 4),
            price_gap_toman=econ['gmid']))
    request = dict(instruction=PROMPT, groups=groups, same_year_market=years,
                   exact_market=exact, candidates=candidates)
    if request_size(request) > config.input_byte_limit:
        raise RerankUnavailable('INPUT_BUDGET_EXCEEDED')
    return request, mapping


def report_evidence(report, extras, mapping):
    """Trusted Phase 7 display data; never send this to the LLM."""
    by_token = {c['token']: c for c in report['shortlist']}
    result = {}
    for cid, token in mapping.items():
        econ = by_token[token]['economics']
        result[cid] = dict(district=extras[token].get('district'), url=extras[token].get('url'),
                           discount_low_percent=round(100*econ['dlow'], 4),
                           estimated_mape_pct=_number(econ['cell'].get('estimated_mape_pct')),
                           reliability_tier=econ['cell'].get('reliability_tier'))
    return result


def _schema_error_code(exc):
    """Preserve existing bounded diagnostics without exposing response text."""
    categories = set()
    for error in exc.errors(include_input=False, include_context=False, include_url=False):
        loc, kind = error['loc'], error['type']
        field = loc[2] if len(loc) >= 3 and loc[0] == 'ranked_candidates' else None
        if field in ('opportunity_reason', 'ranking_reason', 'warnings') and kind in (
                'string_too_short', 'string_too_long', 'too_long', 'too_short'):
            categories.add('RESPONSE_TEXT_LIMIT')
        elif field == 'rank' and kind == 'greater_than_equal':
            categories.add('RESPONSE_RANK_INVALID')
        elif field == 'score' and kind in ('greater_than_equal', 'less_than_equal'):
            categories.add('RESPONSE_SCORE_INVALID')
        else:
            categories.add('RESPONSE_SCHEMA_INVALID')
    return next(iter(categories)) if len(categories) == 1 else 'RESPONSE_SCHEMA_INVALID'


def validate_response(body, request):
    try:
        if not isinstance(body, str) or len(body.encode('utf-8')) > MAX_RESPONSE_BYTES:
            raise RerankUnavailable('RESPONSE_SIZE_OR_TYPE')
        result = RankingResult.model_validate(d.parse_json(body), strict=True).model_dump()
    except ValidationError as exc:
        raise RerankUnavailable(_schema_error_code(exc)) from None
    except (ValueError, d.OpportunityUnavailable, RecursionError, UnicodeError):
        raise RerankUnavailable('RESPONSE_SCHEMA_INVALID') from None
    rows = result['ranked_candidates']
    ids = {c['candidate_id'] for c in request['candidates']}
    if len(rows) != len(ids) or {r['candidate_id'] for r in rows} != ids:
        raise RerankUnavailable('RESPONSE_COVERAGE_INVALID')
    if sorted(r['rank'] for r in rows) != list(range(MIN_RANK, len(ids)+MIN_RANK)):
        raise RerankUnavailable('RESPONSE_RANK_INVALID')
    rows.sort(key=lambda r: r['rank'])
    for i, row in enumerate(rows):
        if not MIN_SCORE <= row['score'] <= MAX_SCORE or (i and row['score'] > rows[i-1]['score']):
            raise RerankUnavailable('RESPONSE_SCORE_INVALID')
        if (not row['opportunity_reason'].strip()
                or len(row['opportunity_reason']) > OPPORTUNITY_REASON_LIMIT
                or not row['ranking_reason'].strip()
                or len(row['ranking_reason']) > RANKING_REASON_LIMIT
                or len(row['warnings']) > MAX_WARNINGS
                or any(not w.strip() or len(w) > WARNING_LIMIT for w in row['warnings'])):
            raise RerankUnavailable('RESPONSE_TEXT_LIMIT')
        if not all(_PERSIAN_WORD.search(v) for v in (row['opportunity_reason'],
                   row['ranking_reason'], *row['warnings'])):
            raise RerankUnavailable('RESPONSE_LANGUAGE_INVALID')
    return result


def assess(reply, request, config):
    usage = {k: getattr(reply, k, None) for k in ('input_tokens', 'output_tokens')}
    known = all(type(v) is int and v >= 0 for v in usage.values())
    result = dict(status='FAILED', reason=None, decision=None,
                  usage_status='KNOWN' if known else 'UNKNOWN',
                  usage={k: v if type(v) is int and v >= 0 else None for k, v in usage.items()})
    if not isinstance(reply, Reply) or reply.status != 'OK':
        result['reason'] = reply.status if isinstance(reply, Reply) and reply.status in (
            'REQUEST_DAILY_QUOTA', 'REQUEST_MINUTE_QUOTA', 'RATE_LIMIT', 'TIMEOUT',
            'REFUSED', 'TRUNCATED', 'UNAVAILABLE', 'TRANSPORT_UNKNOWN') else 'TRANSPORT_UNKNOWN'
    elif (type(usage['input_tokens']) is int and usage['input_tokens'] > config.tpm
          or type(usage['output_tokens']) is int and usage['output_tokens'] > config.output_tokens):
        result['reason'] = 'PROVIDER_TOKEN_OVERRUN'
    else:
        try:
            result.update(status='VALID', decision=validate_response(reply.body, request))
        except RerankUnavailable as exc:
            result['reason'] = str(exc)
    return result


def experiments(report, mapping, result, limit):
    reverse = {token: cid for cid, token in mapping.items()}
    math = [reverse[c['token']] for c in report['shortlist'] if c['token'] in reverse]
    local = [reverse[c['token']] for c in report['shortlist'] if c['token'] in reverse
             and c.get('local_market', {}).get('observational_assessment') != 'CONTRADICTED']
    rows = None if result['decision'] is None else result['decision']['ranked_candidates']
    return dict(math=math, math_plus_local=local,
                risk_veto=None if rows is None else [cid for cid in local if cid not in {
                    r['candidate_id'] for r in rows if r['risk_level'] == 'HIGH'}],
                full_rerank=None if rows is None else [r['candidate_id'] for r in rows],
                top_preview=[] if rows is None else [r['candidate_id'] for r in rows[:limit]],
                fallback=[], fallback_reason='INDEPENDENT_EVIDENCE_AND_CALIBRATION_UNAVAILABLE')
