"""Phase 7 native Bale text. Immutable inputs; no LLM, HTTP or DB."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import re
import unicodedata
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from .bale import MAX_TEXT, text_units

TEHRAN = ZoneInfo('Asia/Tehran')
TITLE = 'لیست فرصت‌های خرید در آگهی‌های دیوار'
RISK = {'LOW': 'کم', 'MEDIUM': 'متوسط', 'HIGH': 'زیاد', 'UNKNOWN': 'نامشخص'}
WARN = {
    'CONDITION_CONFLICT': 'شواهد متفاوت درباره وضعیت فنی یا بدنه؛ وضعیت بررسی شود',
    'VARIANT_CONFLICT': 'شواهد متعارض درباره تیپ یا تعداد سیلندر؛ بررسی شود',
    'COPY_REVIEW_REQUIRED': 'تشخیص اصل یا طرح نیازمند بررسی است',
    'MILEAGE_BUCKET_UNVERIFIED': 'بازه کارکرد نیازمند بررسی است',
    'CONDITION_UNVERIFIED': 'شواهد وضعیت فنی نیازمند بررسی است',
    'SEVERITY_EVIDENCE_UNAVAILABLE': 'شدت ایراد فنی یا تصادف نامشخص است',
    'SEVERE_ENGINE_REPAIR_REVIEW': 'ایراد شدید / نیاز به تعمیر انجین',
    'SEVERE_ACCIDENT_REVIEW': 'تصادف شدید',
    'MISSING_DOCUMENTS_REVIEW': 'مدارک موجود نیست؛ انتقال بررسی شود',
}
TTL = timedelta(minutes=180)


def aware(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError('OBSERVATION_TIME_INVALID')
    return value.astimezone(timezone.utc)


def safe(value, limit=100):
    if value is None:
        return 'نامشخص'
    s = ''.join(' ' if unicodedata.category(c).startswith('C') and c != '\u200c' else c
                for c in str(value))
    s = re.sub(r'(?i)\b(?:https?://|www\.)\S+', ' ', s)
    s = re.sub(r'[\[\]()*_\x60<>]', ' ', s)
    s = ' '.join(s.split())
    return (s[:limit-1] + '…' if limit is not None and len(s) > limit else s) or 'نامشخص'


def ad_link(value):
    if not isinstance(value, str) or len(value) > 400:
        return None
    try:
        u = urlsplit(value)
        if (u.scheme == 'https' and u.netloc in ('divar.ir', 'www.divar.ir')
                and u.path.startswith('/v/') and not u.query and not u.fragment
                and not re.search(r'[\s\[\]()*\\<>\x00-\x1f]', value)):
            return value
    except ValueError:
        pass
    return None


def million(value):
    if type(value) is not int:
        raise ValueError('PRICE_NOT_INTEGER_TOMAN')
    return format(Decimal(value) / Decimal(1_000_000), 'f').rstrip('0').rstrip('.') if value % 1_000_000 else str(value // 1_000_000)


def _market_pair(observed, count_key, median_key):
    """Stored comparable-ad statistics, not a new estimate or a new query."""
    count = observed.get(count_key)
    median = observed.get(median_key)
    # Counts and source prices originate from bounded DB rows and integer
    # toman prices (median may be a half-integer). Reject malformed evidence.
    count = count if type(count) is int and 0 <= count <= 2**31-1 else None
    price = 'نامشخص'
    if count is not None and count > 0 and type(median) in (int, float) and 1 <= median <= 2**63-1:
        value = Decimal(str(median)) / Decimal(1_000_000)
        price = format(value, 'f')
        if '.' in price:
            price = price.rstrip('0').rstrip('.')
    return f"{count if count is not None else 'نامشخص'}/{price}"


def market_line(llm, token):
    context = llm.get('market_context')
    observed = context.get(token) if isinstance(context, dict) else None
    observed = observed if isinstance(observed, dict) else {}
    year = _market_pair(observed, 'same_year_samples_30d', 'same_year_median_toman')
    exact = _market_pair(observed, 'exact_samples_30d', 'exact_median_toman')
    return f'بازار ۳۰روزه (تعداد/میانه): هم‌سال {year} | دقیق {exact}'


@dataclass(frozen=True)
class Candidate:
    token: str
    first_seen_at: datetime
    card: str
    review_expires_at: datetime | None = None


@dataclass(frozen=True)
class Part:
    tokens: tuple
    text: str
    expires_at: datetime


def candidate_expiry(candidate):
    """Legacy delivery TTL or the immutable mixed-member review deadline."""
    if candidate.review_expires_at is None:
        return candidate.first_seen_at + TTL
    from .continuation_state import MAX_TTL_MINUTES
    expiry = aware(candidate.review_expires_at)
    if not candidate.first_seen_at < expiry <= candidate.first_seen_at + timedelta(minutes=MAX_TTL_MINUTES):
        raise ValueError('CANDIDATE_EXPIRY_INVALID')
    return expiry


def math_only(result):
    return result.get('status') in ('FAILED','SKIPPED_PROVIDER') and bool(result.get('fallback_ids'))


def delivery_tokens(result):
    """The provider ledger and math fallback share one immutable result."""
    if result.get('status') != 'VALID' and not math_only(result):
        return ()
    mapping = result['candidate_ids']
    if not isinstance(mapping,dict):
        raise ValueError('RANK_COVERAGE_INVALID')
    ids = result['fallback_ids'] if math_only(result) else list(mapping)
    if (not isinstance(ids,list)
            or not 0 <= len(ids) <= len(mapping) <= 30
            or len(set(ids)) != len(ids) or not set(ids).issubset(mapping)
            or len(set(mapping.values())) != len(mapping)):
        raise ValueError('RANK_COVERAGE_INVALID')
    return tuple(mapping[cid] for cid in ids)


def ranked_cards(opportunity, llm):
    """Project authoritative economics in validated AI or mathematical order."""
    if opportunity.get('status') != 'COMPLETE':
        return []
    tokens = delivery_tokens(llm)
    if not tokens and llm.get('status') != 'VALID':
        return []
    by_token = {c['token']: c for c in opportunity['shortlist']}
    mapping, evidence = llm['candidate_ids'], llm['report_evidence']
    fallback = math_only(llm)
    if fallback:
        expected = [c['token'] for c in opportunity['shortlist'] if c['token'] in tokens]
        if (list(tokens) != expected or llm.get('decision') is not None
                or any(not by_token[t]['economics'].get('paths') for t in tokens)):
            raise ValueError('MATH_FALLBACK_INVALID')
        ranks = [dict(candidate_id=cid,rank=i) for i,cid in enumerate(llm['fallback_ids'],1)]
    else:
        ranks = llm['decision']['ranked_candidates']
        if (len(ranks) > 30 or set(mapping) != {r['candidate_id'] for r in ranks}
                or len(ranks) != len(mapping)
                or [r['rank'] for r in ranks] != list(range(1, len(ranks)+1))):
            raise ValueError('RANK_COVERAGE_INVALID')
    mixed = llm.get('continuation_version') is not None
    origins = llm.get('origins') if mixed else None
    if mixed and (not isinstance(origins, dict) or set(origins) != set(mapping.values())):
        raise ValueError('MIXED_ORIGINS_INVALID')
    result = []
    for r in ranks:
        cid = r['candidate_id']
        c, e = by_token[mapping[cid]], evidence[cid]
        k, econ = c['key'], c['economics']
        cell, price = econ['cell'], c['price']
        low, mid = cell['price_low'], cell['price_mid']
        if not all(type(v) is int for v in (price, low, mid)) or not 0 < price < low <= mid:
            raise ValueError('ECONOMICS_INVALID')
        if econ['gmid'] != mid-price:
            raise ValueError('PRICE_GAP_MISMATCH')
        name = safe(f'{k[1]} {k[2]}', 65)
        if k[4] != 'DEFAULT':
            name += ' ' + safe(k[4], 20)
        url = ad_link(e.get('url'))
        label = f'[{name}]({url})' if url else name + ' (لینک نامشخص)'
        mape = e.get('estimated_mape_pct')
        mape = f'{mape:.1f}٪' if type(mape) in (float, int) and 0 <= mape < 1000 else 'نامشخص'
        risk = 'ارزیابی نشده' if fallback else RISK[r['risk_level']]
        # The validated LLM contract already bounds every narrative. Preserve
        # all narratives without another length cap; only sanitize unsafe text.
        system_warnings = [WARN[x] for x in c.get('risk_codes', []) if x in WARN]
        analysis = ['رتبه براساس اختلاف نسبی قیمت؛ بدون بررسی هوش مصنوعی'] if fallback else [
            f"دلیل فرصت: {safe(r['opportunity_reason'], None)}",
            f"دلیل رتبه: {safe(r['ranking_reason'], None)}",
        ]
        if system_warnings:
            analysis += ['هشدارهای سیستم:'] + [f'• {w}' for w in system_warnings]
        if not fallback and r['warnings']:
            analysis += ['هشدارهای تحلیل:'] + [f'• {safe(w, None)}' for w in r['warnings']]
        km = c.get('mileage')
        km = f'{km:,}' if type(km) is int and km >= 0 else 'نامشخص'
        first_seen = aware(c['first_seen_at'])
        observed = first_seen.astimezone(TEHRAN).strftime('%Y-%m-%d %H:%M:%S')
        card = '\n'.join([
            f"{r['rank']:02d}. {label}" if fallback else
            f"{r['rank']:02d}. {label} | امتیاز نسبی پیگیری: {r['score']}/100",
            f"{'طرح' if k[3] else 'اصلی'} | {k[5]} | {km} کیلومتر | {safe(e.get('district'), 35)}",
            f"اولین مشاهده محلی (تهران): {observed}",
            f"قیمت آگهی: {million(price)} | تخمین میانه: {million(mid)}",
            f" *اختلاف قیمت: {million(mid-price)} میلیون تومان* ",
            f"تخفیف میانه: {100*(mid-price)/mid:.1f}٪ | تخفیف کف: {100*(low-price)/low:.1f}٪",
            f"خطا: {mape} | اعتبار: {safe(e.get('reliability_tier'), 8)} | ریسک: {risk}",
            market_line(llm, c['token']),
            *analysis,
        ])
        expiry = None
        if mixed:
            origin = origins[c['token']]
            if aware(origin['first_seen_at']) != first_seen:
                raise ValueError('MIXED_ORIGINS_INVALID')
            expiry = aware(origin['expires_at'])
        candidate = Candidate(c['token'], first_seen, card, expiry)
        candidate_expiry(candidate)
        result.append(candidate)
    return result


def opportunity_parts(candidates, day, slot, quota_used, model, *, prompt_version=None, independent=False, math_fallback=False):
    """Greedy pack whole cards; reserve room for final part numbering."""
    if not candidates:
        return []
    if len(candidates) > 15 or len({c.token for c in candidates}) != len(candidates):
        raise ValueError('CANDIDATE_LIMIT')
    head = (f' *{TITLE}* \n{day.isoformat()} | نوبت {slot} | '
            f'{len(candidates)} فرصت خرید')
    quota_text = 'Shadow؛ سهمیه رزرو نشده' if quota_used is None else f'سهمیه رزروشده: {quota_used} از ۳۰'
    analysis = ('نوع تحلیل: علمی و ریاضی؛ رتبه‌بندی هوش مصنوعی در دسترس نبود'
                if math_fallback else f'مدل تحلیل: {safe(model, 50)} | نسخه تحلیل: {safe(prompt_version, 50)}')
    foot = (f'\nتمام قیمت‌ها به میلیون تومان | {quota_text}'
            f'\n{analysis}'
            f'\nسلامت، مدارک و فعال بودن آگهی نیازمند بررسی است.')
    sep = '\n────────────────\n'
    groups = []
    for c in candidates:
        if not groups or independent:
            groups.append([])
        group = groups[-1]
        proposed = sep.join(x.card for x in group+[c])
        if text_units(head+'\nبخش 15/15\n'+proposed+foot) > MAX_TEXT:
            if not group:
                raise ValueError('CARD_TOO_LONG')
            group = []
            groups.append(group)
        group.append(c)
        if text_units(head+'\nبخش 15/15\n'+sep.join(x.card for x in group)+foot) > MAX_TEXT:
            raise ValueError('CARD_TOO_LONG')
    return [Part(tuple(c.token for c in group),
                 head + (f'\nبخش {i}/{len(groups)}' if len(groups) > 1 else '') + '\n'
                 + sep.join(c.card for c in group) + foot,
                 min(candidate_expiry(c) for c in group))
            for i, group in enumerate(groups, 1)]
