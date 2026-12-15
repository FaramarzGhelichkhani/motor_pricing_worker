"""Scientific reference provenance for a mixed Shadow evaluation.

The price evidence is recorded in the prepared shortlist, not a release pin.
Price updates do not invalidate an already prepared recommendation.
"""
from datetime import date, datetime
import hashlib
import json
import re
from .continuation_state import ContinuationUnavailable as Error, aware

REF_FIELDS = ('reference_version', 'checksum', 'source_git_commit', 'cutoff', 'created_at',
              'effective_jalali_year', 'identity_hash')
VERSION = 'continuation-reference-v2'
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


def reference_metadata(bundle, publication_id, *, evaluation_day, cutoff, now):
    result = dict(version=VERSION, evaluation_day=evaluation_day.isoformat(),
                  evaluation_cutoff=stamp(cutoff).isoformat(),
                  reference=dict({k: bundle[k] for k in REF_FIELDS}, publication_id=publication_id))
    return validate_metadata(result, now)


def validate_metadata(value, now):
    """Check reference schema and time ordering, without an age limit."""
    try:
        if (not isinstance(value, dict) or set(value) != {
                'version', 'evaluation_day', 'evaluation_cutoff', 'reference'}
                or value['version'] != VERSION):
            raise Error('REFERENCE_METADATA_INVALID')
        ref = value['reference']
        if (set(ref) != set(REF_FIELDS)|{'publication_id'}
                or not all(hash_ok(ref[k]) for k in ('checksum', 'identity_hash'))
                or type(ref['effective_jalali_year']) is not int
                or not all(isinstance(ref[k], str) and ref[k] for k in ('reference_version','publication_id'))):
            raise Error('REFERENCE_METADATA_INVALID')
        date.fromisoformat(value['evaluation_day'])
        cut, ref_cut, created = map(stamp, (value['evaluation_cutoff'], ref['cutoff'], ref['created_at']))
        if not ref_cut <= created <= cut <= stamp(now):
            raise Error('REFERENCE_TIME_INVALID')
        return value
    except Error:
        raise
    except (KeyError, ValueError, TypeError, OverflowError):
        raise Error('REFERENCE_METADATA_INVALID') from None


def verify_current_reference(report, now):
    """Recheck the file validated by this preparation; no second scientific load."""
    import os
    from tasks.reference_cache import require_current_file
    frozen = validate_metadata(report['reference'], now)
    checksum = report.get('reference_file_sha256')
    if not hash_ok(checksum):
        raise Error('REFERENCE_FILE_PROOF_MISSING')
    require_current_file(os.environ['WORKER_REFERENCE_CACHE_DIR'], checksum)
    return frozen


def require_same_frozen(expected, observed, now):
    """Protect scientific/request evidence, not changing market prices."""
    validate_metadata(expected, now)
    validate_metadata(observed, now)
    if expected != observed:
        raise Error('FROZEN_REFERENCE_CHANGED')
