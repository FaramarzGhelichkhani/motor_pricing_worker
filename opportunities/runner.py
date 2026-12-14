"""Phase 5 post-enrichment Shadow orchestration. Only operational JSON writes."""
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
import time

import pandas as pd
from sqlalchemy import inspect, literal, select, update, func, text
from . import enrichment as en, detector as d, market as m

MAX_REPORT_BYTES = 16 * 1024 * 1024  # prototype evidence ceiling, not a memory budget
REF_FIELDS = ('reference_version', 'checksum', 'source_git_commit', 'cutoff', 'created_at',
              'effective_jalali_year', 'identity_hash')
EXTRA = ('city', 'document_status', 'flag_swap', 'flag_incomplete_docs', 'flag_installment',
         'flag_service', 'flag_new_consumables', 'flag_urgent', 'district', 'url')


def _report(status, reason=None):
    return {'version': d.VERSION, 'mode': 'SHADOW', 'status': status, 'reason_codes': [reason] if reason else [],
            'evaluation_authorized': False, 'delivery_authorized': False, 'fallback_authorized': False,
            'statistical_path': 'NOT_CALIBRATED', 'shortlist': [], 'release': None}


def _enabled(name, default='false'):
    return os.getenv(name, default).strip().lower() in ('1', 'true', 'yes')


def _owned_run(db, context, *, lock=False):
    from core.operational_models import cycle_runs as runs
    from tasks.cycle_tracking import _validate_run_row
    stmt = select(runs).where(runs.c.run_id == context.run_id, runs.c.attempt_id == context.attempt_id)
    if lock:
        stmt = stmt.with_for_update()
    row = db.execute(stmt).mappings().one_or_none()
    if (row is None or not context.valid or _validate_run_row(db, row) != context.scheduled_slot
            or row['trigger_type'] != context.trigger_type or row['schedule_version'] != context.schedule_version
            or (row['run_status'], row['crawl_status'], row['processing_status'], row['tracking_integrity'], row['evaluation_status']) !=
            ('SUCCESS', 'COMPLETE', 'COMPLETE', 'VALID', 'BLOCKED')):
        raise d.OpportunityUnavailable('RUN_NOT_AUTHORIZED')
    metrics = row['metrics']
    if not isinstance(metrics, dict) or 'opportunity' in metrics:
        raise d.OpportunityUnavailable('RUN_ALREADY_RECORDED_OR_INVALID')
    proc, enriched = metrics.get('processing'), metrics.get('enrichment')
    if (not isinstance(proc, dict) or proc.get('recovered') is not False or proc.get('crawl_evidence_valid') is not True
            or proc.get('member_count_verified') is not True or not isinstance(enriched, dict)
            or enriched.get('version') != en.VERSION or enriched.get('status') != 'COMPLETE'
            or enriched.get('evaluation_authorized') is not False or enriched.get('delivery_authorized') is not False):
        raise d.OpportunityUnavailable('ENRICHMENT_NOT_AUTHORIZED')
    return row


def _snapshot(db, row, *, lock=False):
    from core.models import ProcessedListing
    from core.operational_models import cycle_members as members
    frame, skipped, provenance = en._load_cohort(db, row, lock=lock)
    p = ProcessedListing.__table__
    available = {c['name'] for c in inspect(db.connection()).get_columns('processed_listings')}
    stmt = select(p.c.token, *(p.c[k] if k in available else literal(None).label(k) for k in EXTRA)).select_from(
        members.join(p, p.c.token == members.c.token)).where(members.c.run_id == row['run_id']).order_by(p.c.token)
    extras = {r['token']: dict(r) for r in db.execute(stmt.limit(en.MAX_MEMBERS+1)).mappings()}
    if len(extras) != len(provenance):
        raise d.OpportunityUnavailable('EXTRA_COHORT_MISMATCH')
    return frame, skipped, provenance, extras


def _compare_snapshots(before, after):
    pd.testing.assert_frame_equal(before[0], after[0], check_exact=True)
    if before[1:] != after[1:]:
        raise d.OpportunityUnavailable('CANONICAL_COHORT_CHANGED')


def _candidate_inputs(row, snapshot, bundle, publication_id):
    frame, skipped, provenance, extras = snapshot
    prior = row['metrics']['enrichment']
    reference = dict({k: bundle[k] for k in REF_FIELDS}, publication_id=publication_id)
    if reference != prior.get('reference') or m.aware(bundle['created_at']) > _stamp(row['started_at']):
        raise d.OpportunityUnavailable('REFERENCE_CHANGED')
    if (prior.get('cohort_count') != len(provenance) or prior.get('scientific_input_count') != len(frame)
            or prior.get('canonical_recheck_policy') not in ('ROW_SHARE_LOCKS', 'SQLITE_IMMEDIATE')
            or not isinstance(prior.get('canonical_revalidated_at'), str)):
        raise d.OpportunityUnavailable('ENRICHMENT_PROVENANCE_UNAVAILABLE')
    if prior.get('input_contract') != {'columns': list(frame.columns), 'dtypes': {str(k): str(v) for k, v in frame.dtypes.items()}, 'row_order': 'TOKEN_ASC'}:
        raise d.OpportunityUnavailable('INPUT_CONTRACT_CHANGED')
    evidence = prior.get('members')
    if not isinstance(evidence, dict) or set(evidence) != set(frame['token']) | set(skipped) or any(evidence[t] != value for t, value in skipped.items()):
        raise d.OpportunityUnavailable('ENRICHMENT_MEMBERS_CHANGED')
    health = row['metrics'].get('health')
    assessment = health.get('assessment') if isinstance(health, dict) else None
    if (not isinstance(assessment, dict) or assessment.get('severity') not in ('NORMAL', 'WARNING', 'INSUFFICIENT_DATA')
            or health.get('collection_complete') is not True or health.get('cohort_evidence_valid') is not True
            or not isinstance(health.get('member_evidence'), dict)):
        raise d.OpportunityUnavailable('EXTRACTION_HEALTH_UNVERIFIED')
    return (*_verified_candidates(frame, skipped, provenance, extras, evidence,
                                  health['member_evidence'], bundle), reference)


def _verified_candidates(frame, skipped, provenance, extras, evidence, member_health, bundle):
    """Shared scientific candidate projection, after caller's provenance gate."""
    from tasks.update_processed_listings import _identity_key
    @lru_cache(maxsize=4000)
    def normalize(value):
        return _identity_key(pd.Series([value])).iloc[0]
    by_pair, by_id = d.identity_maps(bundle['identity_snapshot'], normalize)
    originals = {(r['__brand_key'], r['__model_key']): en._scalar(r['is_original'])
                 for r in bundle['identity_snapshot'].to_dict('records')}
    rules, watch_hash = d.parse_watchlist(os.getenv('OPPORTUNITY_WATCHLIST', '[]'), by_pair, by_id, normalize)
    candidates, decisions = [], {t: {'reason': s['reason_codes'][0]} for t, s in skipped.items()}
    projected = en.canonical_input(frame)
    first_seen = {p[0]: _stamp(p[1]) for p in provenance}
    for values in projected.itertuples(index=False, name=None):
        ad = {k: en._scalar(v) for k, v in zip(projected.columns, values)}
        token = ad['token']
        e = evidence[token]
        if not isinstance(e, dict) or d.digest(ad) != e.get('input_sha256'):
            raise d.OpportunityUnavailable('ENRICHMENT_INPUT_CHANGED')
        he = member_health.get(token)
        if (not isinstance(he, dict) or he.get('outcome') != 'PROCESSED_OK' or not isinstance(he.get('last_signals'), list)
                or set(he['last_signals']) & {'price_source', 'brand_model_raw', 'production_year', 'title', 'extraction_errors'}):
            decisions[token] = {'reason': 'MEMBER_HEALTH_UNVERIFIED'}
            continue
        ad.update(extras[token])  # actual installment flag, never SQL default for eligibility
        cand, reason = d.candidate(ad, e, rules, by_pair, normalize, bundle['effective_jalali_year'])
        if cand is None:
            decisions[token] = {'reason': reason}
        else:
            expected_original = originals[(normalize(ad['real_brand']), normalize(ad['real_model']))]
            if cand['labels'].get('is_original') not in (0, 1) or cand['labels']['is_original'] != expected_original:
                raise d.OpportunityUnavailable('REFERENCE_IDENTITY_MISMATCH')
            cand['first_seen_at'] = first_seen[token].isoformat()
            candidates.append(cand)
    return candidates, decisions, watch_hash


def _stamp(value):
    # Used only for synthetic SQLite, which drops timezone offsets.
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return m.aware(value)


def _evaluate(db, row, snapshot):
    now = datetime.now(timezone.utc)
    bundle, publication_id = en._load_pin(now)
    candidates, decisions, watch_hash, reference = _candidate_inputs(row, snapshot, bundle, publication_id)
    report = _report('COMPLETE')
    report.update(reference=reference, watchlist_hash=watch_hash, members=decisions,
                  cohort_count=len(snapshot[2]), hard_filter_pass_count=len(candidates), price_unit='TOMAN',
                  policy='PROVISIONAL_SHADOW_ONLY', health_severity=row['metrics']['health']['assessment']['severity'])
    if not candidates:
        report['counts'] = {'QUALIFIED': 0, 'SHORTLIST': 0}
        report['reason_counts'] = dict(Counter(x['reason'] for x in decisions.values()))
        return report
    pin = m.parse_release_pin(os.environ['OPPORTUNITY_RELEASE_PIN'], row['operational_day'], _stamp(row['started_at']), now)
    started = time.perf_counter()
    m.begin_read(db)
    try:
        cells, histories, pinned = m.read_prices(db, [c['key'] for c in candidates], pin)
        observed_at = datetime.now(timezone.utc).isoformat()
    finally:
        db.rollback()
    report['price_read_wall_seconds'] = round(time.perf_counter()-started, 6)
    selected, priced, counts = d.shortlist(candidates, cells, pinned)
    for token, value in priced.items():
        decisions[token] = value
    report['members'] = decisions
    report['counts'] = counts
    report['reason_counts'] = dict(Counter(x.get('reason', x.get('status', 'UNKNOWN')) for x in decisions.values()))
    # An asserted manual pin is a bounded observed-scope match, not global
    # audit/2PC linkage. No inference of automatic release validity.
    report['release'] = {k: pin[k] for k in ('release_id', 'audit_run_id', 'writer_run_id', 'audit_sha256', 'date', 'algorithm', 'price_unit', 'published_at', 'expires_at')}
    report['release'].update(pin_hash=d.digest(pin), mode='MANUAL_SHADOW_SCOPE', automatic_linkage_verified=False,
                             observed_at=observed_at, unit_provenance='OPERATOR_ASSERTED_TOMAN', requested_keys=len({c['key'] for c in candidates}), pinned_keys=len(pinned))
    report['groups'] = {}
    for c in selected:
        group = c['key'][:len(d.GROUP)]
        gid = d.digest(list(group))
        report['groups'].setdefault(gid, m.group_context(histories.get(group, []), pin['date']))
        c['group_id'] = gid
        c['key'] = list(c['key'])
    if selected and _enabled('OPPORTUNITY_LOCAL_MARKET_ENABLED'):
        started = time.perf_counter()
        local = m.read_local_market(db, selected, row['run_id'], _stamp(row['started_at']), pin)
        report['local_market_wall_seconds'] = round(time.perf_counter()-started, 6)
    else:
        local = {c['token']: {'status': 'UNAVAILABLE', 'reason': 'LOCAL_MARKET_DISABLED', 'strict_confirmation_authorized': False} for c in selected}
    report['local_samples'] = {}
    for rank, c in enumerate(selected, 1):
        summary = local[c['token']]
        sample = summary.pop('sample_evidence', None)
        if sample is not None:
            sample_id = d.digest(sample)
            report['local_samples'].setdefault(sample_id, sample)
            summary['sample_id'] = sample_id
        c.update(rank=rank, local_market=summary)
    report['shortlist'] = selected
    return report


def run_shadow_opportunity(db, context):
    """Only called after Phase 4's confirmed commit; never replay an uncertain write."""
    from core.operational_models import cycle_runs as runs
    from tasks.cycle_tracking import _bounded
    if not _enabled('OPPORTUNITY_ENABLED'):
        return _report('BLOCKED', 'OPPORTUNITY_DISABLED')
    if not _enabled('OPPORTUNITY_SHADOW_MODE', 'true') or _enabled('OPPORTUNITY_SEND_ENABLED'):
        return _report('BLOCKED', 'SHADOW_CONFIGURATION_REQUIRED')
    start = time.perf_counter()
    try:
        m.begin_read(db)
        try:
            row = _owned_run(db, context)
            snapshot = _snapshot(db, row)
        finally:
            db.rollback()
        try:
            report = _evaluate(db, row, snapshot)
        except d.OpportunityUnavailable as exc:
            report = _report('BLOCKED', str(exc))
        except Exception:
            report = _report('BLOCKED', 'OPPORTUNITY_INPUT_OR_MARKET_UNAVAILABLE')
        db.rollback()
        if report['status'] == 'COMPLETE' and len(json.dumps(report, ensure_ascii=False, allow_nan=False).encode()) > MAX_REPORT_BYTES:
            report = _report('BLOCKED', 'OPPORTUNITY_EVIDENCE_SIZE_LIMIT')
        # Short final write transaction; no market/fit/network under locks.
        if db.get_bind().dialect.name == 'sqlite':
            db.execute(text('BEGIN IMMEDIATE'))
        _bounded(db)
        current = _owned_run(db, context, lock=True)
        if current['metrics'] != row['metrics']:
            db.rollback()
            return _report('BLOCKED', 'RUN_EVIDENCE_CHANGED')
        if report['status'] == 'COMPLETE':
            try:
                _compare_snapshots(snapshot, _snapshot(db, current, lock=True))
            except (AssertionError, en.EnrichmentUnavailable, d.OpportunityUnavailable):
                report = _report('BLOCKED', 'CANONICAL_COHORT_CHANGED')
            if report.get('release') and datetime.now(timezone.utc) >= m.aware(report['release']['expires_at']):
                report = _report('BLOCKED', 'RELEASE_PIN_EXPIRED_BEFORE_COMMIT')
        report.update(recorded_at=datetime.now(timezone.utc).isoformat(), wall_seconds=round(time.perf_counter()-start, 6))
        changed = db.execute(update(runs).where(runs.c.run_id == context.run_id, runs.c.attempt_id == context.attempt_id,
            runs.c.run_status == 'SUCCESS', runs.c.evaluation_status == 'BLOCKED').values(
                metrics=dict(current['metrics'], opportunity=report), updated_at=func.now()))
        if changed.rowcount != 1:
            raise d.OpportunityUnavailable('OPPORTUNITY_OWNER_LOST')
        db.commit()
        return report
    except Exception:
        try:
            db.rollback()
        except Exception:
            try:
                db.invalidate()
            except Exception:
                pass
        return _report('BLOCKED', 'OPPORTUNITY_NOT_CONFIRMED')
