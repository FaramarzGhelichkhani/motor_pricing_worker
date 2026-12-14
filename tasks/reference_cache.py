"""Phase 3 experimental file reference cache, never a canonical data source.

The caller must supply a signed publication receipt, source commit, minimum capture cutoff
and maximum age. No latest/previous fallback. Production storage, TTL, source
provenance and single Update Main writer require separate approval.
"""
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
from importlib.metadata import PackageNotFoundError, version as package_version
import math
import os
from pathlib import Path
import re
import tempfile
import time
from uuid import uuid4

import numpy as np
import pandas as pd

SCHEMA = 'reference-bundle-v1'
RECEIPT_SCHEMA = 'reference-publication-v1'
IDENTITY_COLUMNS = ('__brand_key', '__model_key', 'motorcycle_model_id', 'is_original')
MAX_BYTES = 16 * 1024 * 1024  # prototype safety ceiling, not a production budget
DTYPES = ('object', 'bool', 'boolean', 'int8', 'int16', 'int32', 'int64',
          'uint8', 'uint16', 'uint32', 'uint64', 'Int8', 'Int16', 'Int32', 'Int64',
          'UInt8', 'UInt16', 'UInt32', 'UInt64', 'float32', 'float64', 'Float32', 'Float64')


class ReferenceUnavailable(RuntimeError):
    pass


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode('utf-8')


def _json_chunks(value):
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, sort_keys=True,
                               separators=(',', ':'))
    for chunk in encoder.iterencode(value):
        yield chunk.encode('utf-8')


def _hash(value):
    digest = hashlib.sha256()
    for chunk in _json_chunks(value):
        digest.update(chunk)
    return digest.hexdigest()


def _receipt_key(key):
    if type(key) is not bytes or len(key) != 32:
        raise ReferenceUnavailable('RECEIPT_KEY_REQUIRED')
    return key


def _issue_receipt(version, checksum, key):
    # Only called after all publication barriers and cleanup succeed.
    claims = {'schema': RECEIPT_SCHEMA, 'version': version, 'checksum': checksum,
              'publication_id': uuid4().hex}
    return dict(claims, signature=hmac.new(key, _json(claims), hashlib.sha256).hexdigest())


def _verify_receipt(receipt, key):
    key = _receipt_key(key)
    if type(receipt) is not dict or set(receipt) != {'schema', 'version', 'checksum', 'publication_id', 'signature'}:
        raise ReferenceUnavailable('PUBLICATION_RECEIPT_REQUIRED')
    if (receipt['schema'] != RECEIPT_SCHEMA or
            any(not isinstance(receipt[k], str) or not re.fullmatch(r'[0-9a-f]{64}', receipt[k])
                for k in ('checksum', 'signature'))):
        raise ReferenceUnavailable('PUBLICATION_RECEIPT_INVALID')
    _version(receipt['version'])
    _version(receipt['publication_id'])
    claims = {k: v for k, v in receipt.items() if k != 'signature'}
    expected = hmac.new(key, _json(claims), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(receipt['signature'], expected):
        raise ReferenceUnavailable('PUBLICATION_RECEIPT_INVALID')
    return claims


def _write_bounded(handle, value):
    # Bound serialized bytes before the expensive round-trip decode. This is
    # not a bound on the already constructed object or one encoded string.
    size = 0
    for chunk in _json_chunks(value):
        size += len(chunk)
        if size > MAX_BYTES:
            raise ReferenceUnavailable('REFERENCE_SIZE_LIMIT')
        handle.write(chunk)
    return size


def _sync_directory(path):
    if os.name != 'posix':
        raise ReferenceUnavailable('DIRECTORY_SYNC_UNSUPPORTED')
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _encode(value):
    # Explicit types only; no pickle, imports from data, or arbitrary constructors.
    if value is pd.NA:
        return {'t': 'na'}
    if isinstance(value, np.generic):
        dtype = value.dtype
        if dtype.kind not in 'biuf' or dtype.itemsize > 8:
            raise ReferenceUnavailable('UNSUPPORTED_NUMPY_SCALAR')
        return {'t': 'numpy', 'dtype': dtype.str, 'v': _encode(value.item())}
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if math.isnan(value):
            return {'t': 'nan'}
        if not math.isfinite(value):
            raise ReferenceUnavailable('NONFINITE_REFERENCE')
        return value
    if type(value) in (tuple, list):
        return {'t': 'tuple' if type(value) is tuple else 'list', 'v': [_encode(x) for x in value]}
    if type(value) is dict:
        # Preserve key types and iteration order, including tuple keys.
        return {'t': 'dict', 'v': [[_encode(k), _encode(v)] for k, v in value.items()]}
    raise ReferenceUnavailable('UNSUPPORTED_REFERENCE_TYPE')


def _decode(value):
    if value is None or type(value) in (str, bool, int, float):
        if type(value) is float and not math.isfinite(value):
            raise ReferenceUnavailable('NONFINITE_REFERENCE')
        return value
    tag = value['t']
    if tag == 'na':
        return pd.NA
    if tag == 'nan':
        return float('nan')
    if tag in ('tuple', 'list'):
        items = [_decode(x) for x in value['v']]
        return tuple(items) if tag == 'tuple' else items
    if tag == 'dict':
        result = {}
        for k, v in value['v']:
            key = _decode(k)
            if key in result:
                raise ReferenceUnavailable('DUPLICATE_REFERENCE_KEY')
            result[key] = _decode(v)
        return result
    if tag == 'numpy':
        dtype = np.dtype(value['dtype'])
        if dtype.kind not in 'biuf' or dtype.itemsize > 8:
            raise ReferenceUnavailable('UNSUPPORTED_NUMPY_SCALAR')
        return dtype.type(_decode(value['v']))
    raise ReferenceUnavailable('UNKNOWN_REFERENCE_TAG')


def _matches_encoding(value, encoded):
    """Equivalent round-trip check without constructing a second tagged tree."""
    if type(value) in (dict, list, tuple):
        tag = 'dict' if type(value) is dict else 'list' if type(value) is list else 'tuple'
        if (type(encoded) is not dict or set(encoded) != {'t', 'v'} or encoded['t'] != tag
                or type(encoded['v']) is not list or len(value) != len(encoded['v'])):
            return False
        if tag == 'dict':
            return all(type(pair) is list and len(pair) == 2 and
                       _matches_encoding(k, pair[0]) and _matches_encoding(v, pair[1])
                       for (k, v), pair in zip(value.items(), encoded['v']))
        return all(_matches_encoding(v, e) for v, e in zip(value, encoded['v']))
    return _encode(value) == encoded


def _dtype_spec(dtype):
    if isinstance(dtype, pd.StringDtype):
        return {'name': 'string', 'storage': dtype.storage, 'na': _encode(dtype.na_value)}
    name = str(dtype)
    if name not in DTYPES:
        raise ReferenceUnavailable('UNSUPPORTED_IDENTITY_DTYPE')
    return {'name': name}


def _identity_encode(frame):
    # Index is not a join key. Keep canonical row order, normalized keys and
    # exact dtypes; never infer is_original from the ad's is_copy.
    if tuple(frame.columns) != IDENTITY_COLUMNS or frame.empty:
        raise ReferenceUnavailable('IDENTITY_CONTRACT_MISMATCH')
    ids = pd.to_numeric(frame['motorcycle_model_id'], errors='coerce')
    if (frame[list(IDENTITY_COLUMNS[:2])].isna().any().any()
            or not all(isinstance(x, str) and x for col in IDENTITY_COLUMNS[:2] for x in frame[col])
            or not (ids.notna() & (ids > 0) & (ids % 1 == 0)).all()
            or not pd.to_numeric(frame['is_original'], errors='coerce').isin([0, 1]).all()):
        raise ReferenceUnavailable('INVALID_IDENTITY_ROW')
    if frame.duplicated(list(IDENTITY_COLUMNS[:2])).any():
        raise ReferenceUnavailable('AMBIGUOUS_IDENTITY')
    return [{'name': name, 'dtype': _dtype_spec(frame[name].dtype),
             'values': _encode(frame[name].tolist())} for name in IDENTITY_COLUMNS]


def _identity_decode(columns):
    if tuple(x['name'] for x in columns) != IDENTITY_COLUMNS:
        raise ReferenceUnavailable('IDENTITY_CONTRACT_MISMATCH')
    result = {}
    for col in columns:
        spec = col['dtype']
        if spec['name'] == 'string':
            if spec['storage'] not in ('python', 'pyarrow', 'pyarrow_numpy'):
                raise ReferenceUnavailable('UNSUPPORTED_STRING_STORAGE')
            na = _decode(spec['na'])
            # pandas 2.x supports only pd.NA; pandas 3.x also supports NaN.
            if na is pd.NA:
                dtype = pd.StringDtype(storage=spec['storage'])
            else:
                dtype = pd.StringDtype(storage=spec['storage'], na_value=na)
        else:
            dtype = spec['name']
            if dtype not in DTYPES:
                raise ReferenceUnavailable('UNSUPPORTED_IDENTITY_DTYPE')
        series = pd.Series(_decode(col['values']), dtype=dtype)
        if _dtype_spec(series.dtype) != spec:
            raise ReferenceUnavailable('IDENTITY_DTYPE_MISMATCH')
        result[col['name']] = series
    frame = pd.DataFrame(result)
    if _identity_encode(frame) != columns:
        raise ReferenceUnavailable('IDENTITY_ROUNDTRIP_MISMATCH')
    return frame


def _utc(value):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ReferenceUnavailable('AWARE_TIME_REQUIRED')
    return value.astimezone(timezone.utc)


def _parse_time(value):
    return _utc(datetime.fromisoformat(value))


def _directory(value):
    path = Path(value)
    if not path.is_absolute() or not path.is_dir():
        raise ReferenceUnavailable('CACHE_DIRECTORY_UNAVAILABLE')
    return path


def _commit(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{40}', value):
        raise ReferenceUnavailable('SOURCE_COMMIT_REQUIRED')
    return value


def _version(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{32}', value):
        raise ReferenceUnavailable('INVALID_REFERENCE_VERSION')
    return value


def _references(copy_ref, registry):
    if (not isinstance(copy_ref, dict) or copy_ref.get('schema') != 'copy_price_reference_v10'
            or not isinstance(copy_ref.get('families'), dict) or not copy_ref['families']
            or not isinstance(copy_ref.get('config'), dict)
            or not isinstance(registry, dict) or registry.get('version') != 'variant_v2'
            or not isinstance(registry.get('enabled'), dict)):
        raise ReferenceUnavailable('REFERENCE_CONTRACT_MISMATCH')


def _runtime():
    result = {}
    for name in ('pandas', 'numpy', 'scipy', 'scikit-learn', 'jdatetime'):
        try:
            result[name] = package_version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def _peak_rss():
    try:
        import resource
        import sys
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value * 1024) if sys.platform.startswith('linux') else int(value) if sys.platform == 'darwin' else None
    except (ImportError, OSError, AttributeError, ValueError):
        return None


def make_bundle(identity, copy_ref, registry, *, source_commit, cutoff, year, manifest, created_at=None):
    _references(copy_ref, registry)
    cutoff = _utc(cutoff)
    created = _utc(created_at or datetime.now(timezone.utc))
    if created < cutoff or type(year) is not int:
        raise ReferenceUnavailable('REFERENCE_METADATA_INVALID')
    encoded_identity = _identity_encode(identity)
    payload = {'schema_version': SCHEMA, 'reference_version': uuid4().hex,
               'source_git_commit': _commit(source_commit), 'cutoff': cutoff.isoformat(),
               'created_at': created.isoformat(), 'effective_jalali_year': year,
               'identity_snapshot': encoded_identity, 'identity_hash': _hash(encoded_identity),
               'copy_price_reference': _encode(copy_ref), 'variant_registry': _encode(registry),
               'manifest': _encode(manifest),
               'runtime': _runtime()}
    return {'payload': payload, 'checksum': _hash(payload)}


def _verify(bundle):
    payload = bundle['payload']
    if (payload['schema_version'] != SCHEMA or
            not hmac.compare_digest(bundle['checksum'], _hash(payload)) or
            not hmac.compare_digest(payload['identity_hash'], _hash(payload['identity_snapshot']))):
        raise ReferenceUnavailable('REFERENCE_CHECKSUM_OR_SCHEMA_MISMATCH')
    _version(payload['reference_version'])
    _commit(payload['source_git_commit'])
    if _parse_time(payload['created_at']) < _parse_time(payload['cutoff']):
        raise ReferenceUnavailable('REFERENCE_TIME_INVALID')
    if payload['runtime'] != _runtime():
        raise ReferenceUnavailable('REFERENCE_RUNTIME_MISMATCH')
    identity = _identity_decode(payload['identity_snapshot'])
    copy_ref = _decode(payload['copy_price_reference'])
    registry = _decode(payload['variant_registry'])
    _references(copy_ref, registry)
    if (not _matches_encoding(copy_ref, payload['copy_price_reference'])
            or not _matches_encoding(registry, payload['variant_registry'])):
        raise ReferenceUnavailable('REFERENCE_ROUNDTRIP_MISMATCH')
    manifest = _decode(payload['manifest'])
    if (type(payload['effective_jalali_year']) is not int or not isinstance(manifest, dict)
            or manifest.get('status') != 'CANONICAL_UPDATE_VERIFIED'):
        raise ReferenceUnavailable('REFERENCE_MANIFEST_INVALID')
    return dict(payload, identity_snapshot=identity, copy_price_reference=copy_ref,
                variant_registry=registry, manifest=manifest, checksum=bundle['checksum'])


def publish_bundle(directory, bundle, *, receipt_key):
    """Publish immutable version and return signed receipt only after barriers.

    A visible file is never proof of publication. Ambiguous failures may leave
    an orphan file; do not discover, re-sign or overwrite it. The receipt must
    be retained via a trusted channel independent of directory discovery.
    """
    key = _receipt_key(receipt_key)
    path = _directory(directory)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path, prefix='.reference-', delete=False) as handle:
            temp = Path(handle.name)
            size = _write_bounded(handle, bundle)
            verified = _verify(bundle)
            version, checksum = verified['reference_version'], verified['checksum']
            del verified
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp, path / (version + '.json'))
        temp.unlink()
        temp = None
        _sync_directory(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return _issue_receipt(version, checksum, key), size


def load_bundle(directory, receipt, *, receipt_key, expected_source_commit, expected_year, min_cutoff, max_age, now=None):
    """Explicit pinned read. No fallback, no network, no fitting."""
    try:
        if not isinstance(max_age, timedelta) or max_age <= timedelta(0):
            raise ReferenceUnavailable('REFERENCE_TTL_REQUIRED')
        claims = _verify_receipt(receipt, receipt_key)
        version = claims['version']
        now = _utc(now or datetime.now(timezone.utc))
        path = _directory(directory) / (version + '.json')
        with path.open('rb') as handle:
            data = handle.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ReferenceUnavailable('REFERENCE_SIZE_LIMIT')
        value = _verify(json.loads(data))
        cutoff = _parse_time(value['cutoff'])
        created = _parse_time(value['created_at'])
        if (value['reference_version'] != version or value['source_git_commit'] != _commit(expected_source_commit)
                or not hmac.compare_digest(value['checksum'], claims['checksum'])):
            raise ReferenceUnavailable('REFERENCE_PIN_MISMATCH')
        if type(expected_year) is not int or value['effective_jalali_year'] != expected_year:
            raise ReferenceUnavailable('REFERENCE_YEAR_MISMATCH')
        if cutoff < _utc(min_cutoff) or created > now or now - cutoff > max_age:
            raise ReferenceUnavailable('REFERENCE_STALE_OR_FUTURE')
        return value
    except ReferenceUnavailable:
        raise
    except Exception:
        raise ReferenceUnavailable('REFERENCE_UNAVAILABLE_OR_CORRUPT') from None


class ReferenceCapture:
    def __init__(self, directory, source_commit, *, receipt_key):
        self.directory = _directory(directory)
        self.source_commit = _commit(source_commit)
        self.receipt_key = _receipt_key(receipt_key)
        self.receipt = None
        self.cutoff = datetime.now(timezone.utc)  # conservative start, not a shared DB snapshot
        self.identity = None
        self.registry = None
        self.counts = {}
        self.timings = {}
        self.last = time.perf_counter(), time.process_time()
        self.failed = False

    def mark(self, stage):
        now = time.perf_counter(), time.process_time()
        self.timings[stage] = {'wall_seconds': now[0] - self.last[0], 'cpu_seconds': now[1] - self.last[1]}
        self.last = now

    def capture_identity(self, models):
        self.identity = models.copy(deep=True)
        self.counts['identity_rows'] = len(models)

    def count(self, key, value):
        self.counts[key] = value

    def capture_registry(self, registry):
        self.registry = registry

    def finish(self, price_reference, year, updated_rows):
        if self.failed or self.identity is None or self.registry is None:
            raise ReferenceUnavailable('CAPTURE_INCOMPLETE')
        self.counts['copy_fit_valid_rows'] = price_reference['reference_n']
        self.counts['copy_families'] = len(price_reference['families'])
        self.counts['variant_groups'] = len(self.registry['enabled'])
        self.counts['canonical_updated_rows'] = updated_rows
        manifest = {'status': 'CANONICAL_UPDATE_VERIFIED', 'fit_input_counts': dict(self.counts),
                    'timings': dict(self.timings), 'process_peak_rss_bytes': _peak_rss(), 'cutoff_semantics': 'CAPTURE_START_NOT_DB_SNAPSHOT',
                    'identity_scope': 'NORMALIZED_VALID_CHILD_JOIN_ROWS', 'backend': 'FILE_PROTOTYPE'}
        begin = time.perf_counter()
        cpu_begin = time.process_time()
        rss_before = _peak_rss()
        bundle = make_bundle(self.identity, price_reference, self.registry, source_commit=self.source_commit,
                             cutoff=self.cutoff, year=year, manifest=manifest)
        receipt, size = publish_bundle(self.directory, bundle, receipt_key=self.receipt_key)
        # Trusted operator/log handoff, never a receipt reconstructed from the file.
        # The signing key is not logged or serialized in the bundle.
        print('REFERENCE: published ' + _json({'receipt': receipt, 'bytes': size,
              'export_wall_seconds': time.perf_counter()-begin,
              'export_cpu_seconds': time.process_time()-cpu_begin,
              'process_peak_rss_before_bytes': rss_before,
              'process_peak_rss_after_bytes': _peak_rss()}).decode('utf-8'), flush=True)
        self.receipt = receipt
        return receipt


def _safe_log(message):
    try:
        print(message, flush=True)
    except Exception:
        pass


def open_capture():
    if os.getenv('WORKER_REFERENCE_EXPORT_ENABLED', 'false').strip().lower() not in ('1', 'true', 'yes'):
        return None
    try:
        return ReferenceCapture(os.environ['WORKER_REFERENCE_CACHE_DIR'], os.environ['WORKER_REFERENCE_SOURCE_COMMIT'],
                                receipt_key=bytes.fromhex(os.environ['WORKER_REFERENCE_RECEIPT_KEY']))
    except Exception:
        _safe_log('REFERENCE: capture unavailable; canonical update unchanged')
        return None


def observe_capture(capture, method, *args):
    if capture is not None and not capture.failed:
        try:
            getattr(capture, method)(*args)
        except Exception:
            capture.failed = True
            _safe_log('REFERENCE: capture/export unavailable; canonical update unchanged')
