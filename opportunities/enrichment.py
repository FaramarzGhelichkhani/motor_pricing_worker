"""Phase 4: frozen-reference shadow enrichment, never canonical label writes.

Only the complete, currently owned, naturally finalized Run cohort is read.
No watchlist, historical fit, release lookup, notification or recovery replay.
Member-keyed evidence uses existing Run JSON pending a storage decision.
"""
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
import time

import pandas as pd
from sqlalchemy import inspect, literal, literal_column, select, update, func, text

VERSION = 'enrichment-shadow-v3'
MAX_MEMBERS = 20000  # reject the entire oversized cohort, never sample it
# Exact SELECT order of update_processed_listings.update_main. Optional date
# remains absent when absent in schema; weight and installment have SQL defaults.
PREFIX = ('token', 'title', 'description', 'real_brand', 'real_model', 'is_copy',
          'brand_model_raw', 'created_at')
SUFFIX = ('label_weight', 'flag_installment', 'production_year', 'mileage',
          'mileage_bucket', 'price', 'engine_condition', 'body_condition',
          'technical_score', 'flag_accident', 'flag_engine_issue', 'flag_new', 'is_real_price')
DIAGNOSTICS = ('copy_label_decision_reason', 'copy_label_review_flag',
               'copy_label_evidence_price', 'copy_label_evidence_text',
               'copy_price_evidence_status', 'copy_label_db_mismatch', 'copy_label_changed',
               'variant_source', 'variant_confidence', 'variant_conflict',
               'variant_cylinder_evidence', 'variant_evidence_source',
               'condition_conflict', 'condition_unknown', 'condition_confidence', 'condition_reason',
               'engine_issue_severity', 'accident_severity')


class EnrichmentUnavailable(RuntimeError):
    pass


def canonical_columns(has_publish_date):
    return PREFIX + (('publish_date',) if has_publish_date else ()) + SUFFIX


def canonical_input(frame):
    """Keep exact scientific input, including absent columns and SQL defaults."""
    columns = canonical_columns('publish_date' in frame)
    if not frame.columns.is_unique or set(columns) - set(frame.columns):
        raise EnrichmentUnavailable('CANONICAL_INPUT_CONTRACT_MISMATCH')
    result = frame.loc[:, list(columns)].copy().reset_index(drop=True)
    if (result['token'].duplicated().any() or
            not all(isinstance(t, str) and t for t in result['token'])):
        raise EnrichmentUnavailable('CANONICAL_TOKEN_CONTRACT_MISMATCH')
    return result


def resolve_identity(frame, identity_snapshot):
    from tasks.update_processed_listings import _identity_key
    from tasks.reference_cache import _identity_encode
    # The loader already validates this; also protect direct in-memory callers.
    _identity_encode(identity_snapshot)
    pair = ['__brand_key', '__model_key']
    original = frame.copy()
    original[pair[0]] = _identity_key(original['real_brand'])
    original[pair[1]] = _identity_key(original['real_model'])
    joined = original.merge(identity_snapshot, on=pair, how='left', validate='many_to_one', sort=False)
    if len(joined) != len(frame) or not joined['token'].equals(frame['token']):
        raise EnrichmentUnavailable('IDENTITY_JOIN_CHANGED_COHORT')
    return joined.drop(columns=pair)


def apply_frozen(frame, bundle):
    """Canonical preparation + original apply APIs, in the original order."""
    from tasks.update_processed_listings import _set_publish_date, CURRENT_JALALI_YEAR
    from ml_engine.copy_label_cleaning import _correct_is_copy_labels
    from ml_engine.variant_labeling_v2 import _add_model_variant
    from ml_engine.condition_dropin import _build_condition_features

    year = bundle['effective_jalali_year']
    if type(year) is not int or year != CURRENT_JALALI_YEAR:
        raise EnrichmentUnavailable('REFERENCE_YEAR_MISMATCH')
    ref, registry = bundle['copy_price_reference'], bundle['variant_registry']
    if (not isinstance(ref, dict) or ref.get('schema') != 'copy_price_reference_v10'
            or not isinstance(ref.get('families'), dict) or not ref['families']
            or not isinstance(registry, dict) or registry.get('version') != 'variant_v2'
            or not isinstance(registry.get('enabled'), dict)):
        raise EnrichmentUnavailable('REFERENCE_CONTRACT_MISMATCH')
    frame = canonical_input(frame)
    if frame.empty:
        return frame
    result = resolve_identity(frame, bundle['identity_snapshot'])
    result = _set_publish_date(result)
    result['production_year'] = pd.to_numeric(result['production_year'], errors='coerce')
    result['age'] = (year - result['production_year']).clip(lower=0)
    result['production_age'] = result['age']
    result['is_brand_new'] = pd.to_numeric(result['flag_new'], errors='coerce').fillna(0).astype(bool)
    result['is_copy'] = pd.to_numeric(result['is_copy'], errors='coerce').fillna(0).astype(int)
    original = result['is_original'].copy(deep=True)
    result = _correct_is_copy_labels(result, price_reference=ref)
    pd.testing.assert_series_equal(result['is_original'], original, check_dtype=True)
    result = _add_model_variant(result, registry=registry)  # never fit
    result = _build_condition_features(result)
    pd.testing.assert_series_equal(result['is_original'], original, check_dtype=True)
    if len(result) != len(frame) or not result['token'].equals(frame['token']):
        raise EnrichmentUnavailable('SCIENTIFIC_APPLY_CHANGED_COHORT')
    if set(DIAGNOSTICS) - set(result.columns):
        raise EnrichmentUnavailable('SCIENTIFIC_DIAGNOSTICS_MISSING')
    return result


def _scalar(value):
    if pd.isna(value):
        return None
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, datetime):
        return value.isoformat()
    if type(value) is float and not math.isfinite(value):
        return None
    if type(value) not in (str, bool, int, float):
        raise EnrichmentUnavailable('UNSUPPORTED_EVIDENCE_VALUE')
    return value


def _number(value):
    value = _scalar(value)
    return value if type(value) in (int, float, bool) else None


def _whole(value):
    value = _number(value)
    return value is not None and value == int(value)


def _risk(original, labeled, publication_date, year):
    from pipeline._02_cleaner import get_mileage_bucket
    reasons = []
    if (not _whole(labeled['motorcycle_model_id']) or labeled['motorcycle_model_id'] <= 0
            or _number(labeled['is_original']) not in (0, 1)):
        reasons.append('IDENTITY_UNMATCHED')
    if _number(original['is_copy']) not in (0, 1) or _number(labeled['is_copy']) not in (0, 1):
        reasons.append('COPY_INPUT_INVALID')
    # Consume the scientific modules' existing diagnostics. DEFAULT and its
    # confidence of zero are normal Variant V2 outputs. Price/text evidence
    # and catalog mismatch remain diagnostics, not new independent vetoes.
    if _number(labeled['copy_label_review_flag']) != 0:
        reasons.append('COPY_REVIEW_REQUIRED')
    if _number(labeled['variant_conflict']) != 0:
        reasons.append('VARIANT_CONFLICT')
    if _scalar(labeled['model_variant']) in (None, ''):
        reasons.append('VARIANT_UNVERIFIED')
    if _number(labeled['condition_conflict']) != 0:
        reasons.append('CONDITION_CONFLICT')
    if (_number(labeled['condition_unknown']) != 0 or _number(labeled['condition_tier']) not in (1, 2, 3)):
        reasons.append('CONDITION_UNVERIFIED')
    km, bucket, new = (_number(original[c]) for c in ('mileage', 'mileage_bucket', 'flag_new'))
    if (not _whole(km) or km < 0 or not _whole(bucket) or new not in (0, 1)
            or bucket != get_mileage_bucket(int(km), int(new))):
        reasons.append('MILEAGE_BUCKET_UNVERIFIED')
    production_year = _number(original['production_year'])
    if not _whole(production_year) or not 1390 < production_year <= year:
        reasons.append('PRODUCTION_YEAR_UNVERIFIED')
    if _number(original['price']) is None or not 50_000_000 < original['price'] < 5_000_000_000:
        reasons.append('PRICE_UNVERIFIED')
    if _number(original['is_real_price']) != 1:
        reasons.append('REAL_PRICE_UNVERIFIED')
    if _number(original['flag_installment']) != 0:
        reasons.append('INSTALLMENT_UNVERIFIED')
    if pd.isna(publication_date) or publication_date == '1405-02-23':
        reasons.append('PUBLICATION_DATE_UNVERIFIED')
    return reasons


def enrich_listings(listings, bundle):
    """Apply to a canonical-eligible frame; return evidence, never eligibility."""
    from tasks.update_processed_listings import _jalali_date_from_db
    original = canonical_input(listings)
    labeled = apply_frozen(original, bundle)
    evidence = {}
    if original.empty:
        return labeled, evidence
    dates = (_jalali_date_from_db(original['publish_date']) if 'publish_date' in original
             else pd.Series(pd.NA, index=original.index))
    label_columns = ('motorcycle_model_id', 'is_original', 'is_copy', 'production_year',
                     'mileage_bucket', 'model_variant', 'condition_tier')
    selected = list(label_columns + DIAGNOSTICS)
    for pos, (raw_values, label_values) in enumerate(zip(
            original.itertuples(index=False, name=None),
            labeled.loc[:, selected].itertuples(index=False, name=None))):
        before = dict(zip(original.columns, raw_values))
        after = dict(zip(selected, label_values))
        reasons = _risk(before, after, dates.iloc[pos], bundle['effective_jalali_year'])
        labels = {key: _scalar(after[key]) for key in label_columns}
        # Hash only the exact input; no title, description or raw payload stored.
        serialized = json.dumps({k: _scalar(v) for k, v in before.items()}, ensure_ascii=False,
                                sort_keys=True, allow_nan=False, separators=(',', ':'))
        evidence[before['token']] = {'status': 'REVIEW_REQUIRED' if reasons else 'SHADOW_LABELS_READY',
                                    'reason_codes': reasons, 'labels': labels,
                                    'input_sha256': hashlib.sha256(serialized.encode('utf-8')).hexdigest(),
                                    'diagnostics': {key: _scalar(after[key]) for key in DIAGNOSTICS}}
    return labeled, evidence


def _load_pin(now):
    from tasks.reference_cache import load_bundle
    from tasks.update_processed_listings import CURRENT_JALALI_YEAR
    # All pin parameters explicit. No directory discovery or latest fallback.
    receipt = json.loads(os.environ['WORKER_ENRICHMENT_RECEIPT'])
    max_age = timedelta(minutes=int(os.environ['WORKER_ENRICHMENT_MAX_AGE_MINUTES']))
    min_cutoff = datetime.fromisoformat(os.environ['WORKER_ENRICHMENT_MIN_CUTOFF'])
    bundle = load_bundle(os.environ['WORKER_REFERENCE_CACHE_DIR'], receipt,
                         receipt_key=bytes.fromhex(os.environ['WORKER_REFERENCE_RECEIPT_KEY']),
                         expected_source_commit=os.environ['WORKER_ENRICHMENT_SOURCE_COMMIT'],
                         expected_year=CURRENT_JALALI_YEAR, min_cutoff=min_cutoff, max_age=max_age, now=now)
    return bundle, receipt['publication_id']


def _read_canonical_frame(db, membership_filters, cutoff):
    """Shared exact SQL projection; only the verified membership scope varies."""
    from core.models import ProcessedListing
    from core.operational_models import cycle_members as members
    p = ProcessedListing.__table__.alias('p')
    # Optional columns are determined from the actual Worker schema, as in
    # Update Main. label_weight is not necessarily declared in the ORM.
    available = {c['name'] for c in inspect(db.connection()).get_columns('processed_listings')}
    columns = canonical_columns('publish_date' in available)
    expressions = []
    for name in columns:
        if name in available:
            expressions.append(p.c[name] if name in p.c else literal_column('p.label_weight').label(name))
        elif name == 'label_weight':
            expressions.append(literal(1.0).label(name))
        elif name == 'flag_installment':
            expressions.append(literal(0).label(name))
        else:
            raise EnrichmentUnavailable('CANONICAL_INPUT_COLUMN_UNAVAILABLE')
    query = select(*expressions).select_from(members.join(p, p.c.token == members.c.token)).where(
        *membership_filters,
        p.c.status == 'PROCESSED_OK', p.c.is_valid_ad == 1, p.c.is_real_price == 1,
        p.c.created_at >= cutoff - timedelta(days=60), p.c.created_at <= cutoff,
    ).order_by(members.c.token)
    return pd.read_sql(query, db.connection())


def _load_cohort(db, row, *, lock=False):
    from core.models import RawListing, ProcessedListing
    from core.operational_models import cycle_members as members
    from tasks.processing_tracking import _canonical_columns, _outcome, TERMINAL
    expected = row['metrics'].get('inserted_tokens')
    if type(expected) is not int or not 0 <= expected <= MAX_MEMBERS:
        raise EnrichmentUnavailable('MEMBER_COHORT_UNVERIFIED')
    # The Run row is locked throughout. At the final recheck, lock the exact
    # membership and canonical rows (including skipped members). No Raw JSON
    # is read: only provenance and fields affecting eligibility or science.
    pg_lock = lock and db.get_bind().dialect.name == 'postgresql'
    registration = select(members.c.token, members.c.first_seen_at, members.c.processing_status).where(
        members.c.run_id == row['run_id']).order_by(members.c.token).limit(MAX_MEMBERS + 1)
    if pg_lock:
        registration = registration.with_for_update(read=True, of=members)
    registered = db.execute(registration).all()
    if (expected != len(registered) or len(registered) > MAX_MEMBERS
            or any(r.processing_status not in TERMINAL for r in registered)):
        raise EnrichmentUnavailable('MEMBER_COHORT_UNVERIFIED')
    raw, processed = RawListing.__table__, ProcessedListing.__table__
    provenance_query = select(members.c.token, members.c.first_seen_at, members.c.processing_status,
        *_canonical_columns(), processed.c.is_real_price).select_from(
        members.join(raw, raw.c.token == members.c.token)
               .join(processed, processed.c.token == members.c.token)
    ).where(members.c.run_id == row['run_id']).order_by(members.c.token).limit(MAX_MEMBERS + 1)
    if pg_lock:
        provenance_query = provenance_query.with_for_update(read=True, of=(raw, processed))
    provenance = db.execute(provenance_query).mappings().all()
    if (len(provenance) != expected or any(
            (r['token'], r['first_seen_at'], r['processing_status']) != tuple(reg)
            or _outcome(r, member=True) != r['processing_status']
            for r, reg in zip(provenance, registered))):
        raise EnrichmentUnavailable('MEMBER_COHORT_UNVERIFIED')
    registered = {r.token: r.processing_status for r in registered}
    frame = _read_canonical_frame(db, (members.c.run_id == row['run_id'],
        members.c.processing_status == 'PROCESSED_OK'), row['finished_at'])
    included = set(frame['token'])
    if not included.issubset({t for t, s in registered.items() if s == 'PROCESSED_OK'}):
        raise EnrichmentUnavailable('COHORT_QUERY_MISMATCH')
    skipped = {t: {'status': 'SKIPPED', 'reason_codes': [
        'NOT_PROCESSED_OK' if status != 'PROCESSED_OK' else 'OUTSIDE_CANONICAL_FILTER']}
        for t, status in registered.items() if t not in included}
    return frame, skipped, tuple(tuple(r.values()) for r in provenance)


def _report(status, reason=None):
    return {'version': VERSION, 'mode': 'SHADOW', 'status': status,
            'reason_codes': [reason] if reason else [], 'evaluation_authorized': False,
            'delivery_authorized': False, 'reference': None, 'members': None}


def run_shadow_enrichment(db, context):
    """Called once after successful Phase 1B commit, with the original owner.

    All writes target the existing operational Run row, in a separate
    transaction. A row lock prevents competing finalizations of the evidence.
    Re-read and lock canonical inputs before commit, retaining the locks
    until the outer transaction ends. The single-writer gate still applies,
    and future consumers must revalidate freshness after this commit.
    No automatic replay, including after an ambiguous evidence commit.
    """
    from core.operational_models import cycle_runs as runs
    from tasks.cycle_tracking import _bounded, _validate_run_row, _stored_slot
    started = time.perf_counter()
    try:
        db.rollback()
        dialect = db.get_bind().dialect.name
        if dialect == 'sqlite':
            # SQLite has no row locks. Local-only development serializes writers
            # from the first read; PostgreSQL uses short final row locks instead.
            db.execute(text('BEGIN IMMEDIATE'))
        elif dialect != 'postgresql':
            raise EnrichmentUnavailable('UNSUPPORTED_ENRICHMENT_DIALECT')
        _bounded(db)
        row = db.execute(select(runs).where(runs.c.run_id == context.run_id,
            runs.c.attempt_id == context.attempt_id).with_for_update()).mappings().one_or_none()
        if (row is None or not context.valid or _validate_run_row(db, row) != context.scheduled_slot
                or row['trigger_type'] != context.trigger_type or row['schedule_version'] != context.schedule_version
                or (row['run_status'], row['crawl_status'], row['processing_status'], row['tracking_integrity'],
                    row['evaluation_status']) != ('SUCCESS', 'COMPLETE', 'COMPLETE', 'VALID', 'BLOCKED')):
            db.rollback()
            return _report('BLOCKED', 'RUN_NOT_AUTHORIZED')
        metrics = row['metrics']
        processing = metrics.get('processing') if isinstance(metrics, dict) else None
        if (not isinstance(processing, dict) or processing.get('recovered') is not False
                or processing.get('crawl_evidence_valid') is not True
                or processing.get('member_count_verified') is not True
                or 'enrichment' in metrics):
            db.rollback()
            return _report('BLOCKED', 'RUN_EVIDENCE_UNAVAILABLE_OR_ALREADY_RECORDED')
        try:
            now = datetime.now(timezone.utc)
            bundle, publication_id = _load_pin(now)
            # Pin must predate Run start, not be a later cache discovered after processing.
            if datetime.fromisoformat(bundle['created_at']) > _stored_slot(db, row['started_at']):
                raise EnrichmentUnavailable('REFERENCE_POSTDATES_RUN')
        except Exception:
            report = _report('BLOCKED', 'REFERENCE_UNAVAILABLE_OR_MISMATCH')
        else:
            # Isolate a failing optional query/apply in its own savepoint. Never
            # commit a report if the outer connection/transaction is damaged.
            from tasks.processing_tracking import _optional_snapshot
            def compute():
                frame, skipped, provenance = _load_cohort(db, row)
                labeled, evidence = enrich_listings(frame, bundle)
                evidence.update(skipped)
                if len(evidence) != metrics['inserted_tokens']:
                    raise EnrichmentUnavailable('EVIDENCE_COUNT_MISMATCH')
                result = _report('COMPLETE')
                result.update(reference={k: bundle[k] for k in ('reference_version', 'checksum',
                    'source_git_commit', 'cutoff', 'created_at', 'effective_jalali_year', 'identity_hash')},
                    members=evidence, cohort_count=len(evidence), scientific_input_count=len(labeled),
                    input_contract={'columns': list(frame.columns),
                                    'dtypes': {str(k): str(v) for k, v in frame.dtypes.items()},
                                    'row_order': 'TOKEN_ASC'},
                    counts=dict(Counter(v['status'] for v in evidence.values())))
                result['reference']['publication_id'] = publication_id
                # Compute first, then acquire shared row locks and compare the
                # exact projected frame, provenance and excluded-member set.
                # RELEASE SAVEPOINT retains PostgreSQL locks until outer commit.
                recheck_start = time.perf_counter()
                try:
                    current, current_skipped, current_provenance = _load_cohort(db, row, lock=True)
                    pd.testing.assert_frame_equal(frame, current, check_exact=True)
                    if skipped != current_skipped or provenance != current_provenance:
                        raise EnrichmentUnavailable('CANONICAL_COHORT_CHANGED')
                except (EnrichmentUnavailable, AssertionError):
                    return _report('BLOCKED', 'CANONICAL_COHORT_CHANGED')
                result['canonical_revalidated_at'] = datetime.now(timezone.utc).isoformat()
                result['canonical_recheck_seconds'] = round(time.perf_counter() - recheck_start, 6)
                result['canonical_recheck_policy'] = 'ROW_SHARE_LOCKS' if dialect == 'postgresql' else 'SQLITE_IMMEDIATE'
                return result
            report = _optional_snapshot(db, compute)
            if report is None:
                report = _report('BLOCKED', 'ENRICHMENT_COMPUTE_UNAVAILABLE')
        report['wall_seconds'] = round(time.perf_counter() - started, 6)
        report['recorded_at'] = datetime.now(timezone.utc).isoformat()
        result = db.execute(update(runs).where(runs.c.run_id == context.run_id,
            runs.c.attempt_id == context.attempt_id, runs.c.run_status == 'SUCCESS',
            runs.c.crawl_status == 'COMPLETE', runs.c.processing_status == 'COMPLETE',
            runs.c.tracking_integrity == 'VALID', runs.c.evaluation_status == 'BLOCKED').values(
                metrics=dict(metrics, enrichment=report), updated_at=func.now()))
        if result.rowcount != 1:
            raise EnrichmentUnavailable('ENRICHMENT_OWNER_LOST')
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
        return _report('BLOCKED', 'ENRICHMENT_COMMIT_UNCONFIRMED')
