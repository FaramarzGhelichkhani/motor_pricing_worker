"""Reference provenance for a NEW mixed-source Shadow evaluation.

Use the existing signed bundle loader and exact, operator-pinned market reader.
No latest-file fallback, fitting, publishing, or historical data reconstruction.
A retry of an existing request must match the complete frozen stamp.
"""
from datetime import date, datetime, timedelta
import hashlib
import json
import os
import re
from zoneinfo import ZoneInfo
from .continuation_state import ContinuationUnavailable as Error, aware

REF_FIELDS = ('reference_version', 'checksum', 'source_git_commit', 'cutoff', 'created_at',
              'effective_jalali_year', 'identity_hash')
RELEASE_FIELDS = ('release_id', 'audit_run_id', 'writer_run_id', 'audit_sha256', 'date',
                  'algorithm', 'price_unit', 'published_at', 'expires_at')
VERSION = 'continuation-reference-v1'
HEX = re.compile(r'[0-9a-f]{64}')


def digest(value):
    # Identical canonical JSON hash contract to detector.digest.
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def stamp(value):
    try:
        return aware(datetime.fromisoformat(value) if isinstance(value, str) else value)
    except (ValueError, TypeError):
        raise Error('REFERENCE_TIME_INVALID') from None


def hash_ok(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def _rows(data):
    return [{'key': list(key), 'rows': sorted(rows, key=lambda row: row['id'])}
            for key, rows in sorted(data.items())]


def freeze_metadata(bundle, publication_id, pin, *, evaluation_day, cutoff, now,
                    max_age_minutes, keys, cells, histories, pinned):
    """Project VERIFIED loader/market outputs; do not use as a verifier of pins."""
    try:
        if (type(evaluation_day) is not date or type(max_age_minutes) is not int
                or max_age_minutes <= 0 or not isinstance(publication_id, str) or not publication_id):
            raise Error('REFERENCE_METADATA_INVALID')
        keys = sorted(set(keys))
        if not keys or len(keys) > 2000 or not pinned or not set(pinned).issubset(keys):
            raise Error('REFERENCE_SCOPE_INVALID')
        if set(cells)-set(pinned) or set(histories)-{k[:5] for k in pinned}:
            raise Error('REFERENCE_SCOPE_INVALID')
        reference = dict({k: bundle[k] for k in REF_FIELDS}, publication_id=publication_id)
        release = {k: pin[k] for k in RELEASE_FIELDS}
        deadline = min(stamp(reference['cutoff']) + timedelta(minutes=max_age_minutes),
                       stamp(release['expires_at']))
        result = dict(version=VERSION, evaluation_day=evaluation_day.isoformat(),
                      evaluation_cutoff=stamp(cutoff).isoformat(), reference=reference,
                      release=release, max_age_minutes=max_age_minutes,
                      reference_deadline=deadline.isoformat(), pin_sha256=digest(pin),
                      requested_keys_sha256=digest([list(k) for k in keys]),
                      pinned_keys_sha256=digest([list(k) for k in sorted(pinned)]),
                      price_evidence_sha256=digest({'cells': _rows(cells), 'histories': _rows(histories)}))
        validate_metadata(result, now)
        return result
    except Error:
        raise
    except (KeyError, ValueError, TypeError, OverflowError):
        raise Error('REFERENCE_METADATA_INVALID') from None


def validate_metadata(value, now):
    """Check a frozen stamp's internal contract and freshness, not its signature."""
    try:
        now = stamp(now)
        if not isinstance(value, dict) or set(value) != {
                'version', 'evaluation_day', 'evaluation_cutoff', 'reference', 'release',
                'max_age_minutes', 'reference_deadline', 'pin_sha256', 'requested_keys_sha256',
                'pinned_keys_sha256', 'price_evidence_sha256'} or value['version'] != VERSION:
            raise Error('REFERENCE_METADATA_INVALID')
        ref, release = value['reference'], value['release']
        if set(ref) != set(REF_FIELDS)|{'publication_id'} or set(release) != set(RELEASE_FIELDS):
            raise Error('REFERENCE_METADATA_INVALID')
        if not all(hash_ok(value[k]) for k in ('pin_sha256', 'requested_keys_sha256',
                                             'pinned_keys_sha256', 'price_evidence_sha256')):
            raise Error('REFERENCE_METADATA_INVALID')
        if not all(hash_ok(ref[k]) for k in ('checksum', 'identity_hash')) or not hash_ok(release['audit_sha256']):
            raise Error('REFERENCE_METADATA_INVALID')
        if not isinstance(ref['source_git_commit'], str) or not re.fullmatch(r'[0-9a-f]{40}', ref['source_git_commit']):
            raise Error('REFERENCE_METADATA_INVALID')
        if (type(ref['effective_jalali_year']) is not int or
                not all(isinstance(ref[k], str) and ref[k] for k in ('reference_version','publication_id')) or
                not all(isinstance(release[k], str) and release[k] for k in RELEASE_FIELDS)):
            raise Error('REFERENCE_METADATA_INVALID')
        day = date.fromisoformat(value['evaluation_day'])
        cut, ref_cut, created = map(stamp, (value['evaluation_cutoff'], ref['cutoff'], ref['created_at']))
        published, expires = map(stamp, (release['published_at'], release['expires_at']))
        age = value['max_age_minutes']
        if type(age) is not int or age <= 0:
            raise Error('REFERENCE_METADATA_INVALID')
        deadline = min(ref_cut + timedelta(minutes=age), expires)
        if (release['date'] != day.isoformat() or release['price_unit'] != 'TOMAN'
                or published.astimezone(ZoneInfo('Asia/Tehran')).date() != day
                or not ref_cut <= created <= cut <= now or not published <= cut
                or stamp(value['reference_deadline']) != deadline):
            raise Error('REFERENCE_TIME_INVALID')
        # Match the strict release expiry in market.parse_release_pin. The
        # reference's existing age check is inclusive at the age boundary.
        if now >= expires or now > ref_cut + timedelta(minutes=age):
            raise Error('REFERENCE_EXPIRED')
        return value
    except Error:
        raise
    except (KeyError, ValueError, TypeError, OverflowError):
        raise Error('REFERENCE_METADATA_INVALID') from None


def load_current(db, *, evaluation_day, cutoff, now, keys):
    """New evaluation uses CURRENT host operational day, not the source day.

    Returns metadata plus in-memory verified inputs for the existing scientific
    pipeline. Call outside an evidence-write transaction; no DB writes.
    """
    from . import enrichment as en, market as m
    if db.in_transaction():
        raise Error('REFERENCE_READ_REQUIRES_CLEAN_SESSION')
    try:
        cutoff, now = stamp(cutoff), stamp(now)
        keys = sorted(set(keys))
        if cutoff > now or not keys or len(keys) > 2000:
            raise Error('REFERENCE_SCOPE_INVALID')
        max_age = int(os.environ['WORKER_ENRICHMENT_MAX_AGE_MINUTES'])
        bundle, publication_id = en._load_pin(now)  # signed receipt, checksum, year, age
        pin = m.parse_release_pin(os.environ['OPPORTUNITY_RELEASE_PIN'], evaluation_day, cutoff, now)
        if stamp(bundle['created_at']) > cutoff:
            raise Error('REFERENCE_CREATED_AFTER_CUTOFF')
        try:
            m.begin_read(db)
            cells, histories, pinned = m.read_prices(db, keys, pin)
        finally:
            db.rollback()
        metadata = freeze_metadata(bundle, publication_id, pin, evaluation_day=evaluation_day,
            cutoff=cutoff, now=now, max_age_minutes=max_age, keys=keys, cells=cells,
            histories=histories, pinned=pinned)
        return metadata, bundle, pin, cells, histories, pinned
    except Error:
        raise
    except Exception:
        # No raw pin, DSN, paths, receipts or secrets in diagnostics.
        raise Error('REFERENCE_UNAVAILABLE_OR_UNVERIFIED') from None


def require_same_frozen(expected, observed, now):
    validate_metadata(expected, now)
    validate_metadata(observed, now)
    if expected != observed:
        raise Error('FROZEN_REFERENCE_CHANGED')


def reload_frozen(db, expected, *, now, keys):
    """Retries never switch Reference, Release or historical market evidence."""
    validate_metadata(expected, now)
    loaded = load_current(db, evaluation_day=date.fromisoformat(expected['evaluation_day']),
                          cutoff=stamp(expected['evaluation_cutoff']), now=now, keys=keys)
    require_same_frozen(expected, loaded[0], now)
    return loaded
