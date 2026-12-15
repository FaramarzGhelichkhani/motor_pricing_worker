"""Bounded reads of published Worker price surfaces and descriptive history."""
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import math
from statistics import median

from sqlalchemy import (Boolean, Date, Integer, String, JSON, Float, BigInteger,
                        column, table, select, tuple_, func, text, exists)
from .detector import GROUP, KEY, MAX_KEYS, OpportunityUnavailable, integer, digest

CHUNK = 200
MAX_PRICE_ROWS = 6000
MAX_HISTORY_ROWS = 12000
MAX_LOCAL_ROWS = 10000
MIN_LOCAL = 10  # provisional descriptive threshold; never a live gate


def _table(name, ints, strings, bools=(), dates=(), jsons=(), floats=()):
    return table(name, *[column(k, Integer) for k in ints], *[column(k, String) for k in strings],
                 *[column(k, Boolean) for k in bools], *[column(k, Date) for k in dates],
                 *[column(k, JSON) for k in jsons], *[column(k, Float) for k in floats],
                 *[column(k, BigInteger) for k in ('price_low', 'price_mid', 'price_high')])


# Worker physical columns not all declared in the legacy ORM. No reflection or DDL.
S = _table('estimator_pricesurface', ('id', 'snapshot_id', 'motorcycle_model_id', 'year', 'mileage_bucket', 'condition_tier'),
           ('real_brand', 'real_model', 'model_variant', 'color', 'reliability_tier', 'publish_state'),
           ('is_copy', 'is_reliable', 'is_factory'), floats=('estimated_mape_pct', 'estimated_interval_coverage_pct', 'isotonic_change_pct'))
H = _table('estimator_modelindexhistory', ('id', 'motorcycle_model_id', 'sample_count', 'total_surface_cells', 'publishable_cells'),
           ('real_brand', 'real_model', 'model_variant', 'algorithm', 'identity_key'), ('is_copy', 'is_reliable'),
           ('date',), ('market_payload',), ('mape', 'coverage_percent'))


def aware(value):
    value = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise OpportunityUnavailable('AWARE_TIME_REQUIRED')
    return value.astimezone(timezone.utc)


def json_row(row):
    # Preserve exact integer/boolean/NULL semantics in recorded evidence.
    return {k: v.isoformat() if isinstance(v, (datetime, date)) else v for k, v in row.items()}


def _chunks(keys):
    for i in range(0, len(keys), CHUNK):
        yield keys[i:i+CHUNK]


def _bounded_rows(db, stmt, remaining):
    rows = db.execute(stmt.limit(remaining+1)).mappings().all()
    if len(rows) > remaining:
        raise OpportunityUnavailable('MARKET_ROW_BUDGET_EXCEEDED')
    return [json_row(row) for row in rows]


def read_prices(db, keys):
    """Read exact published cells, regardless of their publication date.

    Duplicate exact cells remain ambiguous; never silently choose one.
    Caller holds one short read-only transaction. No group history scan.
    """
    keys = sorted(set(keys))
    if len(keys) > MAX_KEYS:
        raise OpportunityUnavailable('MARKET_KEY_BUDGET_EXCEEDED')
    cells = defaultdict(list)
    remaining = MAX_PRICE_ROWS
    for part in _chunks(keys):
        stmt = select(S, H.c.date.label('snapshot_date'), H.c.algorithm.label('snapshot_algorithm')).select_from(
            S.outerjoin(H, S.c.snapshot_id == H.c.id)).where(tuple_(*(S.c[k] for k in KEY)).in_(part))
        rows = _bounded_rows(db, stmt, remaining)
        remaining -= len(rows)
        for row in rows:
            cells[tuple(row[k] for k in KEY)].append(row)
    return dict(cells)


def _group_snapshot(candidate):
    return tuple(candidate['key'][:len(GROUP)]), candidate['economics']['cell']['snapshot_date']


def shortlist_group_id(candidate):
    group, day = _group_snapshot(candidate)
    # Cells from different dates must not share the wrong group context.
    return digest([*group, day])


def read_shortlist_groups(db, selected):
    """Optional history for selected groups/dates only, in a separate read snapshot."""
    from sqlalchemy import and_, or_
    contexts = {shortlist_group_id(c): {'status': 'UNAVAILABLE'} for c in selected}
    if not selected:
        return contexts
    try:
        scopes = {_group_snapshot(c) for c in selected}
        filters = []
        for group, day in scopes:
            if day is not None:
                day = date.fromisoformat(day)
                filters.append(and_(tuple_(*(H.c[k] for k in GROUP)) == group,
                                    H.c.date >= day-timedelta(days=30), H.c.date <= day))
        if not filters:
            return contexts
        begin_read(db)
        rows = _bounded_rows(db, select(H).where(or_(*filters)), MAX_HISTORY_ROWS)
        history = defaultdict(list)
        for row in rows:
            history[tuple(row[k] for k in GROUP)].append(row)
        return {shortlist_group_id(c): group_context(history.get(_group_snapshot(c)[0], []),
                                                     _group_snapshot(c)[1])
                for c in selected}
    except Exception:
        # Descriptive context never vetoes a usable surface or a shortlist.
        return contexts
    finally:
        db.rollback()


def _numeric(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def group_context(rows, day):
    if day is None:
        return {'status': 'UNAVAILABLE'}
    current = [r for r in rows if r['date'] == day]
    if len(current) != 1:
        return {'status': 'UNAVAILABLE'}
    r = current[0]
    payload = r.get('market_payload')
    stats = payload.get('statistics', {}) if isinstance(payload, dict) else {}
    if not isinstance(stats, dict):
        stats = {}
    tested = integer(stats.get('tested_samples'))
    series = defaultdict(list)
    for item in rows:
        if (day >= item['date'] >= (date.fromisoformat(day)-timedelta(days=30)).isoformat()
                and item['algorithm'] == r['algorithm'] and integer(item.get('price_mid')) is not None
                and item['price_mid'] > 1):
            series[item['date']].append(item['price_mid'])
    # Same-date duplicates are not silently averaged.
    trend = [{'date': d, 'group_median_toman': values[0]} for d, values in sorted(series.items()) if len(values) == 1]
    return {'status': 'OBSERVATIONAL', 'snapshot_id': r['id'], 'date': day,
            'statistics': {k: _numeric(stats.get(k)) for k in ('total_samples', 'samples_last_month', 'price_p10', 'price_p50', 'price_p90')},
            'tested_samples': tested, 'mape': _numeric(r.get('mape')) if tested and tested > 0 else None,
            'mdape': _numeric(stats.get('mdape')) if tested and tested > 0 else None,
            'coverage_percent': _numeric(r.get('coverage_percent')) if tested and tested > 0 else None,
            'group_is_reliable': r['is_reliable'], 'total_surface_cells': r['total_surface_cells'],
            'publishable_cells': r['publishable_cells'], 'tier_counts': payload.get('tier_counts') if isinstance(payload, dict) else None,
            'median_history': trend, 'duplicate_dates_omitted': sum(len(v) != 1 for v in series.values()),
            'interpretation': 'GROUP_HISTORY_MEDIAN_NOT_CELL_OR_SALES'}


def begin_read(db):
    db.rollback()
    dialect = db.get_bind().dialect.name
    if dialect == 'postgresql':
        db.execute(text('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY'))
        db.execute(text("SET LOCAL statement_timeout = '5s'"))
        db.execute(text("SET LOCAL lock_timeout = '2s'"))
    elif dialect == 'sqlite':
        db.execute(text('BEGIN'))
    else:
        raise OpportunityUnavailable('MARKET_DIALECT_UNSUPPORTED')


def _local_rows(db, candidates, run_id, cutoff, days, *, exclude_tokens=()):
    from core.models import RawListing, ProcessedListing
    from core.operational_models import cycle_runs as runs, cycle_members as members
    p, raw = ProcessedListing.__table__, RawListing.__table__
    pairs = sorted({(c['key'][1], c['key'][2], c['city']) for c in candidates if c.get('city')})
    if not pairs:
        return []
    # Durable earlier completion evidence does not prove that current labels
    # equal historical labels. Never present these rows as point-in-time truth.
    available = exists(select(members.c.token).select_from(members.join(runs, runs.c.run_id == members.c.run_id)).where(
        members.c.token == p.c.token, members.c.first_seen_at == raw.c.crawled_at,
        members.c.processing_status == 'PROCESSED_OK', runs.c.run_status == 'SUCCESS',
        runs.c.tracking_integrity == 'VALID', runs.c.processing_status == 'COMPLETE',
        runs.c.process_finished_at < cutoff, runs.c.finished_at < cutoff, p.c.created_at <= runs.c.process_finished_at))
    excluded = exists(select(members.c.token).where(members.c.run_id == run_id, members.c.token == p.c.token))
    fields = ('token', 'real_brand', 'real_model', 'city', 'is_copy', 'model_variant', 'production_year',
              'mileage_bucket', 'condition_tier', 'price', 'status', 'is_valid_ad', 'is_real_price', 'flag_installment',
              'engine_condition', 'document_status', 'flag_engine_issue', 'flag_accident', 'flag_incomplete_docs', 'flag_swap')
    stmt = select(*(p.c[k] for k in fields), raw.c.crawled_at, raw.c.is_processed,
                  available.label('availability_known')).select_from(p.join(raw, raw.c.token == p.c.token)).where(
        tuple_(p.c.real_brand, p.c.real_model, p.c.city).in_(pairs), ~excluded,
        raw.c.crawled_at >= cutoff-timedelta(days=days), raw.c.crawled_at < cutoff, p.c.created_at < cutoff)
    if exclude_tokens:
        if len(exclude_tokens) > 20000:
            raise OpportunityUnavailable('MARKET_EXCLUSION_LIMIT')
        stmt = stmt.where(p.c.token.not_in(tuple(exclude_tokens)))
    return _bounded_rows(db, stmt, MAX_LOCAL_ROWS)


def _quantile(values, q):
    at = (len(values)-1)*q
    lo = int(at)
    hi = min(lo+1, len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(at-lo)


def local_summary(candidate, rows, days, cutoff, asserted_release_time=None):
    k = candidate['key']
    pool = [r for r in rows if (r['real_brand'], r['real_model'], r['city']) == (k[1], k[2], candidate.get('city')) and r['token'] != candidate['token']]
    missing = sum(any(r[f] is None or r[f] == '' for f in ('is_copy', 'model_variant', 'production_year', 'mileage_bucket', 'condition_tier')) for r in pool)
    comparable = {}
    for r in pool:
        if ((integer(r['is_copy']), r['model_variant'], r['production_year'], r['mileage_bucket'], r['condition_tier']) !=
                (int(k[3]), k[4], k[5], k[6], k[7]) or r['is_processed'] != 1 or r['status'] != 'PROCESSED_OK'
                or r['is_valid_ad'] != 1 or r['is_real_price'] != 1 or r['flag_installment'] != 0
                or integer(r['price']) is None or r['price'] <= 0 or r['engine_condition'] == 'نیاز به تعمیر'
                or r['document_status'] in ('بدون مدارک', 'فاقد مدارک', 'غیرقابل انتقال')
                or any(r[f] != 0 for f in ('flag_engine_issue', 'flag_accident', 'flag_incomplete_docs', 'flag_swap'))):
            continue
        comparable[r['token']] = r
    values = sorted(r['price'] for r in comparable.values())
    n = len(values)
    known = sum(r['availability_known'] is True for r in comparable.values())
    summary = {'status': 'INSUFFICIENT_DATA', 'evidence_scope': 'OBSERVATIONAL_ONLY', 'sample_window_days': days,
               'observation_cutoff': cutoff.isoformat(), 'sample_size_before_filters': len(pool), 'missing_label_count': missing,
               'sample_size_after_filters': n, 'availability_known_n': known, 'availability_unknown_n': n-known,
               'sample_truncated': False, 'strict_confirmation_authorized': False,
               'reason': 'CANONICAL_POINT_IN_TIME_UNVERIFIED',
               'comparable_identity_version': 'CURRENT_CANONICAL_EXACT_LABELS', 'observational_assessment': 'INSUFFICIENT_DATA'}
    if n:
        p = candidate['price']
        middle = median(values)
        cheaper, equal = sum(v < p for v in values), sum(v == p for v in values)
        mad = median(abs(v-middle) for v in values)
        dates = [datetime.fromisoformat(r['crawled_at']) for r in comparable.values()]
        after_release = sum(aware(stamp) > asserted_release_time for stamp in dates) if asserted_release_time is not None and all(stamp.tzinfo is not None for stamp in dates) else None
        summary.update(median_toman=middle, p25_toman=_quantile(values, .25), p75_toman=_quantile(values, .75),
                       mad_toman=mad, cheaper_count=cheaper, equal_count=equal,
                       empirical_percentile=(cheaper+.5*equal)/n, discount_to_recent_median=(middle-p)/middle,
                       recent_vs_surface_mid=(middle-candidate['economics']['cell']['price_mid'])/candidate['economics']['cell']['price_mid'],
                       raw_first_seen_after_asserted_release_n=after_release)
        summary['potential_training_overlap_n'] = n-after_release if after_release is not None else None
        summary['sample_evidence'] = [{k: r[k] for k in ('token', 'price', 'crawled_at', 'availability_known')}
                                      for _, r in sorted(comparable.items())]
        if n >= MIN_LOCAL and mad > 0:
            summary['observational_assessment'] = 'CONTRADICTED' if p >= middle else 'WEAK_CONFIRMATION'
    return summary


def read_local_market(db, candidates, run_id, cutoff, *, exclude_tokens=()):
    """Two bounded queries at most, in a separate read-only snapshot."""
    try:
        begin_read(db)
        options = {'exclude_tokens': exclude_tokens} if exclude_tokens else {}
        first = _local_rows(db, candidates, run_id, cutoff, 7, **options)
        # Close database transaction before further work? A shared snapshot
        # across the two windows is required; only bounded simple summaries here.
        result = {c['token']: local_summary(c, first, 7, cutoff) for c in candidates}
        small = [c for c in candidates if result[c['token']]['sample_size_after_filters'] < MIN_LOCAL]
        if small:
            wider = _local_rows(db, small, run_id, cutoff, 30, **options)
            for c in small:
                result[c['token']] = local_summary(c, wider, 30, cutoff)
        return result
    except Exception as exc:
        capped = isinstance(exc, OpportunityUnavailable) and str(exc) == 'MARKET_ROW_BUDGET_EXCEEDED'
        return {c['token']: {'status': 'UNAVAILABLE', 'reason': 'LOCAL_ROW_BUDGET_EXCEEDED' if capped else 'LOCAL_QUERY_UNAVAILABLE',
                             'sample_truncated': True if capped else None, 'strict_confirmation_authorized': False} for c in candidates}
    finally:
        db.rollback()


def read_comparable_market(db, candidates, run_id, cutoff, *, exclude_tokens=()):
    """One bounded SELECT for the submitted candidates' 30-day market.

    Caller holds the Phase 6 read snapshot. Current canonical labels are
    descriptive evidence, not proof of historical labels or independent
    confirmation of the Estimator. Neither zero nor missing changes eligibility.
    """
    from core.models import RawListing, ProcessedListing
    from core.operational_models import cycle_members as members
    p, raw = ProcessedListing.__table__, RawListing.__table__
    if not candidates:
        return {}
    if len(candidates) > 30:
        raise OpportunityUnavailable('COMPARABLE_CANDIDATE_LIMIT')
    year_keys = {c['token']: (c['key'][1], c['key'][2], int(c['key'][3]),
                             c['key'][4], c['key'][5], c.get('city')) for c in candidates}
    keys = sorted({k for k in year_keys.values() if isinstance(k[-1], str) and k[-1]})
    result = {c['token']: {'same_year_samples_30d': None, 'same_year_median_toman': None,
                         'exact_samples_30d': None, 'exact_median_toman': None} for c in candidates}
    if not keys:
        return result
    fields = ('real_brand', 'real_model', 'is_copy', 'model_variant', 'production_year', 'city')
    excluded = exists(select(members.c.token).where(
        members.c.run_id == run_id, members.c.token == p.c.token))
    stmt = select(*(p.c[f] for f in fields), p.c.mileage_bucket, p.c.condition_tier,
                  p.c.price).select_from(p.join(raw, raw.c.token == p.c.token)).where(
        tuple_(*(p.c[f] for f in fields)).in_(keys), ~excluded,
        raw.c.crawled_at >= cutoff-timedelta(days=30), raw.c.crawled_at < cutoff,
        p.c.created_at < cutoff, raw.c.is_processed == 1, p.c.status == 'PROCESSED_OK',
        p.c.is_valid_ad == 1, p.c.is_real_price == 1, p.c.flag_installment == 0,
        p.c.price > 0)
    if exclude_tokens:
        if len(exclude_tokens) > 20000:
            raise OpportunityUnavailable('MARKET_EXCLUSION_LIMIT')
        stmt = stmt.where(p.c.token.not_in(tuple(exclude_tokens)))
    # Bound transferred rows. A failed/overflowed read means UNKNOWN, not zero.
    try:
        with db.begin_nested():
            rows = _bounded_rows(db, stmt, MAX_LOCAL_ROWS)
    except Exception:
        return result
    years, exact = defaultdict(list), defaultdict(list)
    for r in rows:
        k = tuple(r[f] for f in fields)
        years[k].append(r['price'])
        # Same-year prices do not require mileage or condition labels.
        if r['mileage_bucket'] in range(9) and r['condition_tier'] in (1, 2, 3):
            exact[k+(r['mileage_bucket'], r['condition_tier'])].append(r['price'])
    def summary(values):
        return len(values), median(values) if values else None
    ystats = {k: summary(years[k]) for k in keys}
    estats = {}
    for c in candidates:
        k = year_keys[c['token']]
        if k not in ystats:
            continue
        ek = k+tuple(c['key'][6:8])
        if ek not in estats:
            estats[ek] = summary(exact[ek])
        yn, ym = ystats[k]
        en, em = estats[ek]
        result[c['token']] = dict(same_year_samples_30d=yn, same_year_median_toman=ym,
                                  exact_samples_30d=en, exact_median_toman=em)
    return result
