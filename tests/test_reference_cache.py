"""Synthetic reference contract tests, no network/production dependencies."""
from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import stat
import sys
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from tasks import reference_cache as rc

SHA = 'a' * 40
KEY = bytes(range(32))  # synthetic only


def directory_sync_fixture():
    # Windows tests exercise logic, not filesystem durability. Production
    # publication on a platform without a directory barrier fails closed.
    return nullcontext() if os.name == 'posix' else patch.object(rc, '_sync_directory')
NOW = datetime(2026, 12, 13, 6, tzinfo=timezone.utc)


def fixture():
    identity = pd.DataFrame({'__brand_key': pd.Series(['honda', 'kavir'], dtype='string'),
                             '__model_key': pd.Series(['click 150', 'click 150'], dtype='string'),
                             'motorcycle_model_id': pd.Series([7, 8], dtype='Int64'),
                             'is_original': pd.Series([True, False], dtype='boolean')})
    copy_ref = {'schema': 'copy_price_reference_v10', 'config': {'min_family_n': 180},
                'families': {'click 150': {'year_bands': {'1402': {'low': np.float64(18.5), 'high': 19.5}}}},
                'reference_n': 300, 'reference_family_counts': {'click 150': 300}}
    registry = {'version': 'variant_v2', 'enabled': {'id:7|copy:0': ['ABS'], ('test', 1): ('TCS',)},
                'min_variant_support': np.int64(7)}
    return identity, copy_ref, registry


def bundle():
    return rc.make_bundle(*fixture(), source_commit=SHA, cutoff=NOW, created_at=NOW,
                          year=1405, manifest={'status': 'CANONICAL_UPDATE_VERIFIED', 'nullable': pd.NA})


class ReferenceCacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.enterContext(directory_sync_fixture())

    def load(self, receipt, **kw):
        args = dict(receipt_key=KEY, expected_source_commit=SHA, expected_year=1405, min_cutoff=NOW,
                    max_age=timedelta(hours=1), now=NOW)
        args.update(kw)
        return rc.load_bundle(self.directory, receipt, **args)

    def test_roundtrip_exact_types_and_restart(self):
        identity, copy_ref, registry = fixture()
        receipt, size = rc.publish_bundle(self.directory, bundle(), receipt_key=KEY)
        result = self.load(receipt)
        pd.testing.assert_frame_equal(result['identity_snapshot'], identity)
        self.assertEqual(rc._encode(result['copy_price_reference']), rc._encode(copy_ref))
        self.assertEqual(rc._encode(result['variant_registry']), rc._encode(registry))
        self.assertIs(type(result['variant_registry']['min_variant_support']), np.int64)
        self.assertIs(result['manifest']['nullable'], pd.NA)
        self.assertEqual(size, (self.directory / (receipt['version'] + '.json')).stat().st_size)
        self.assertEqual(len(list(self.directory.iterdir())), 1)

    def test_no_overwrite_and_failed_publish_keeps_prior(self):
        old = bundle()
        receipt, _ = rc.publish_bundle(self.directory, old, receipt_key=KEY)
        before = (self.directory / (receipt['version'] + '.json')).read_bytes()
        with self.assertRaises(FileExistsError):
            rc.publish_bundle(self.directory, old, receipt_key=KEY)
        with patch.object(rc.os, 'link', side_effect=OSError('synthetic')):
            with self.assertRaises(OSError):
                rc.publish_bundle(self.directory, bundle(), receipt_key=KEY)
        self.assertEqual((self.directory / (receipt['version'] + '.json')).read_bytes(), before)
        self.assertEqual(len(list(self.directory.iterdir())), 1)
        self.load(receipt)

    def test_stale_future_wrong_source_year_cutoff_and_missing(self):
        receipt, _ = rc.publish_bundle(self.directory, bundle(), receipt_key=KEY)
        for kw in ({'now': NOW + timedelta(hours=2)}, {'now': NOW - timedelta(seconds=1)},
                   {'min_cutoff': NOW + timedelta(seconds=1)}, {'expected_source_commit': 'b'*40},
                   {'expected_year': 1406}, {'max_age': timedelta(0)}, {'max_age': None}):
            with self.subTest(kw=kw), self.assertRaises(rc.ReferenceUnavailable):
                self.load(receipt, **kw)
        with self.assertRaises(rc.ReferenceUnavailable):
            self.load('0'*32)
        with self.assertRaises(rc.ReferenceUnavailable):
            self.load('../bad')

    def test_corruption_and_schema_runtime_mismatch(self):
        data = bundle()
        receipt, _ = rc.publish_bundle(self.directory, data, receipt_key=KEY)
        file = self.directory / (receipt['version'] + '.json')
        data['payload']['effective_jalali_year'] = 1406
        file.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(rc.ReferenceUnavailable):
            self.load(receipt)
        for key, value in (('schema_version', 'unknown'), ('runtime', {}), ('identity_hash', '0'*64)):
            bad = bundle()
            bad['payload'][key] = value
            bad['checksum'] = rc._hash(bad['payload'])
            with self.assertRaises(rc.ReferenceUnavailable):
                rc.publish_bundle(self.directory, bad, receipt_key=KEY)

    def test_size_limit_and_unsafe_types(self):
        data = bundle()
        with patch.object(rc, 'MAX_BYTES', 10), patch.object(rc, '_verify') as verify, self.assertRaises(rc.ReferenceUnavailable):
            rc.publish_bundle(self.directory, data, receipt_key=KEY)
        verify.assert_not_called()
        self.assertEqual(list(self.directory.iterdir()), [])
        for value in (object(), float('inf'), np.complex64(1)):
            with self.assertRaises(rc.ReferenceUnavailable):
                rc._encode(value)
        value = {('a', 1): [pd.NA, np.float32(0.25), float('nan'), None]}
        self.assertEqual(rc._encode(rc._decode(rc._encode(value))), rc._encode(value))

    def test_invalid_identity_and_incomplete_capture(self):
        identity, copy_ref, registry = fixture()
        with self.assertRaises(rc.ReferenceUnavailable):
            rc.make_bundle(pd.concat([identity, identity]), copy_ref, registry, source_commit=SHA,
                           cutoff=NOW, year=1405, manifest={})
        capture = rc.ReferenceCapture(self.directory, SHA, receipt_key=KEY)
        rc.observe_capture(capture, 'finish', copy_ref, 1405, 0)
        self.assertTrue(capture.failed)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_disabled_invalid_config_and_export_failure_are_isolated(self):
        with patch.dict(rc.os.environ, {}, clear=True):
            self.assertIsNone(rc.open_capture())
        with patch.dict(rc.os.environ, {'WORKER_REFERENCE_EXPORT_ENABLED': 'true'}, clear=True):
            self.assertIsNone(rc.open_capture())
        identity, copy_ref, registry = fixture()
        capture = rc.ReferenceCapture(self.directory, SHA, receipt_key=KEY)
        capture.capture_identity(identity)
        capture.capture_registry(registry)
        with patch.object(rc, 'publish_bundle', side_effect=OSError('synthetic')):
            rc.observe_capture(capture, 'finish', copy_ref, 1405, 1)
        self.assertTrue(capture.failed)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_failed_directory_sync_leaves_orphan_unpinnable(self):
        data = bundle()
        version = data['payload']['reference_version']
        with patch.object(rc, '_sync_directory', side_effect=OSError('synthetic directory fsync')), patch.object(rc, '_issue_receipt') as issue:
            with self.assertRaises(OSError):
                rc.publish_bundle(self.directory, data, receipt_key=KEY)
            issue.assert_not_called()
        self.assertTrue((self.directory / (version + '.json')).exists())
        with self.assertRaises(rc.ReferenceUnavailable):
            self.load(version)
        forged = dict(schema=rc.RECEIPT_SCHEMA, version=version, checksum=data['checksum'],
                      publication_id='0'*32, signature='0'*64)
        with self.assertRaises(rc.ReferenceUnavailable):
            self.load(forged)
        with self.assertRaises(FileExistsError):
            rc.publish_bundle(self.directory, data, receipt_key=KEY)

    @unittest.skipUnless(os.name == 'posix', 'Real fsync fault injection requires POSIX')
    def test_fsync_failure_at_file_and_directory_barriers(self):
        real_fsync = os.fsync
        for directory_failure in (False, True):
            data = bundle()
            version = data['payload']['reference_version']
            def fail(fd):
                if stat.S_ISDIR(os.fstat(fd).st_mode) == directory_failure:
                    raise OSError('synthetic fsync failure')
                return real_fsync(fd)
            with patch.object(rc.os, 'fsync', side_effect=fail), patch.object(rc, '_issue_receipt') as issue:
                with self.assertRaises(OSError):
                    rc.publish_bundle(self.directory, data, receipt_key=KEY)
                issue.assert_not_called()
            self.assertEqual((self.directory / (version + '.json')).exists(), directory_failure)
            with self.assertRaises(rc.ReferenceUnavailable):
                self.load(version)

    def test_receipt_tampering_and_wrong_key(self):
        receipt, _ = rc.publish_bundle(self.directory, bundle(), receipt_key=KEY)
        for claims in (None, receipt['version'], dict(receipt, checksum='0'*64),
                       dict(receipt, version='0'*32), dict(receipt, publication_id='0'*32),
                       dict(receipt, signature='0'*64)):
            with self.assertRaises(rc.ReferenceUnavailable):
                self.load(claims)
        with self.assertRaises(rc.ReferenceUnavailable):
            self.load(receipt, receipt_key=b'x'*32)
        self.load(receipt)

    def test_signed_receipt_binds_content_even_after_recomputed_hash(self):
        data = bundle()
        receipt, _ = rc.publish_bundle(self.directory, data, receipt_key=KEY)
        data['payload']['manifest'] = rc._encode({'status': 'CANONICAL_UPDATE_VERIFIED', 'changed': True})
        data['checksum'] = rc._hash(data['payload'])
        (self.directory / (receipt['version'] + '.json')).write_bytes(rc._json(data))
        with self.assertRaises(rc.ReferenceUnavailable):
            self.load(receipt)

    @unittest.skipUnless(os.name == 'posix', 'Real crash/barrier test requires POSIX')
    def test_crash_before_and_after_link_no_receipt(self):
        # Only synthetic inputs; child imports no application or DB modules.
        code = """
import os, sys
from pathlib import Path
from unittest.mock import patch
from tasks import reference_cache as rc
sys.path.insert(0, 'tests')
from test_reference_cache import bundle, KEY
real_link = os.link
def crash(src, dst):
    if sys.argv[2] == 'after':
        real_link(src, dst)
    os._exit(79)
if sys.argv[2] == 'before-receipt':
    with patch.object(rc, '_issue_receipt', side_effect=lambda *a: os._exit(79)):
        rc.publish_bundle(Path(sys.argv[1]), bundle(), receipt_key=KEY)
else:
    with patch.object(rc.os, 'link', side_effect=crash):
        rc.publish_bundle(Path(sys.argv[1]), bundle(), receipt_key=KEY)
"""
        for stage in ('before', 'after', 'before-receipt'):
            with tempfile.TemporaryDirectory(dir=self.directory) as directory:
                result = subprocess.run([sys.executable, '-B', '-c', code, directory, stage],
                                        cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 79, result.stderr.decode(errors='replace'))
                files = list(Path(directory).glob('*.json'))
                self.assertEqual(len(files), int(stage != 'before'))
                self.assertEqual(result.stdout, b'')
                for file in files:
                    with self.assertRaises(rc.ReferenceUnavailable):
                        rc.load_bundle(directory, file.stem, receipt_key=KEY, expected_source_commit=SHA,
                                       expected_year=1405, min_cutoff=NOW, max_age=timedelta(hours=1), now=NOW)

    def test_restart_with_signed_receipt(self):
        receipt, _ = rc.publish_bundle(self.directory, bundle(), receipt_key=KEY)
        code = """
import json, sys
from datetime import timedelta
from tasks import reference_cache as rc
sys.path.insert(0, 'tests')
from test_reference_cache import SHA, NOW, KEY
value = rc.load_bundle(sys.argv[1], json.loads(sys.stdin.read()), receipt_key=KEY,
                       expected_source_commit=SHA, expected_year=1405, min_cutoff=NOW,
                       max_age=timedelta(hours=1), now=NOW)
assert value['identity_snapshot']['motorcycle_model_id'].tolist() == [7, 8]
"""
        result = subprocess.run([sys.executable, '-B', '-c', code, str(self.directory)], input=json.dumps(receipt),
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_stream_hash_and_size_parity(self):
        import hashlib
        data = bundle()
        self.assertEqual(b''.join(rc._json_chunks(data)), rc._json(data))
        self.assertEqual(rc._hash(data), hashlib.sha256(rc._json(data)).hexdigest())
        value = {('a', 1): [pd.NA, np.float32(.25), float('nan'), None]}
        encoded = rc._encode(value)
        self.assertTrue(rc._matches_encoding(rc._decode(encoded), encoded))
        self.assertFalse(rc._matches_encoding(value, rc._encode({('a', 1): []})))
        self.assertFalse(rc._matches_encoding([1], rc._encode((1,))))

    def test_capture_manifest_and_no_mutation(self):
        identity, copy_ref, registry = fixture()
        original = identity.copy(deep=True)
        capture = rc.ReferenceCapture(self.directory, SHA, receipt_key=KEY)
        capture.capture_identity(identity)
        capture.count('target_rows', 10)
        capture.count('history_rows', 300)
        capture.capture_registry(registry)
        capture.mark('variant')
        rc.observe_capture(capture, 'finish', copy_ref, 1405, 2)
        self.assertFalse(capture.failed)
        file, = self.directory.glob('*.json')
        result = rc.load_bundle(self.directory, capture.receipt, receipt_key=KEY, expected_source_commit=SHA,
                                expected_year=1405, min_cutoff=capture.cutoff,
                                max_age=timedelta(hours=1))
        pd.testing.assert_frame_equal(identity, original)
        pd.testing.assert_frame_equal(result['identity_snapshot'], original)
        self.assertEqual(result['manifest']['fit_input_counts']['copy_fit_valid_rows'], 300)
        self.assertEqual(result['manifest']['fit_input_counts']['canonical_updated_rows'], 2)
        self.assertIn('variant', result['manifest']['timings'])


if __name__ == '__main__':
    unittest.main()
