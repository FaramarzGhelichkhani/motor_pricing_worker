"""Synthetic reference contract tests, no network/production dependencies."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from tasks import reference_cache as rc

SHA = 'a' * 40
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

    def load(self, version, **kw):
        args = dict(expected_source_commit=SHA, expected_year=1405, min_cutoff=NOW,
                    max_age=timedelta(hours=1), now=NOW)
        args.update(kw)
        return rc.load_bundle(self.directory, version, **args)

    def test_roundtrip_exact_types_and_restart(self):
        identity, copy_ref, registry = fixture()
        version, size = rc.publish_bundle(self.directory, bundle())
        result = self.load(version)
        pd.testing.assert_frame_equal(result['identity_snapshot'], identity)
        self.assertEqual(rc._encode(result['copy_price_reference']), rc._encode(copy_ref))
        self.assertEqual(rc._encode(result['variant_registry']), rc._encode(registry))
        self.assertIs(type(result['variant_registry']['min_variant_support']), np.int64)
        self.assertIs(result['manifest']['nullable'], pd.NA)
        self.assertEqual(size, (self.directory / (version + '.json')).stat().st_size)
        self.assertEqual(len(list(self.directory.iterdir())), 1)

    def test_no_overwrite_and_failed_publish_keeps_prior(self):
        old = bundle()
        version, _ = rc.publish_bundle(self.directory, old)
        before = (self.directory / (version + '.json')).read_bytes()
        with self.assertRaises(FileExistsError):
            rc.publish_bundle(self.directory, old)
        with patch.object(rc.os, 'link', side_effect=OSError('synthetic')):
            with self.assertRaises(OSError):
                rc.publish_bundle(self.directory, bundle())
        self.assertEqual((self.directory / (version + '.json')).read_bytes(), before)
        self.assertEqual(len(list(self.directory.iterdir())), 1)
        self.load(version)

    def test_stale_future_wrong_source_year_cutoff_and_missing(self):
        version, _ = rc.publish_bundle(self.directory, bundle())
        for kw in ({'now': NOW + timedelta(hours=2)}, {'now': NOW - timedelta(seconds=1)},
                   {'min_cutoff': NOW + timedelta(seconds=1)}, {'expected_source_commit': 'b'*40},
                   {'expected_year': 1406}, {'max_age': timedelta(0)}, {'max_age': None}):
            with self.subTest(kw=kw), self.assertRaises(rc.ReferenceUnavailable):
                self.load(version, **kw)
        with self.assertRaises(rc.ReferenceUnavailable):
            self.load('0'*32)
        with self.assertRaises(rc.ReferenceUnavailable):
            self.load('../bad')

    def test_corruption_and_schema_runtime_mismatch(self):
        data = bundle()
        version, _ = rc.publish_bundle(self.directory, data)
        file = self.directory / (version + '.json')
        data['payload']['effective_jalali_year'] = 1406
        file.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(rc.ReferenceUnavailable):
            self.load(version)
        for key, value in (('schema_version', 'unknown'), ('runtime', {}), ('identity_hash', '0'*64)):
            bad = bundle()
            bad['payload'][key] = value
            bad['checksum'] = rc._hash(bad['payload'])
            with self.assertRaises(rc.ReferenceUnavailable):
                rc.publish_bundle(self.directory, bad)

    def test_size_limit_and_unsafe_types(self):
        with patch.object(rc, 'MAX_BYTES', 10), self.assertRaises(rc.ReferenceUnavailable):
            rc.publish_bundle(self.directory, bundle())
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
        capture = rc.ReferenceCapture(self.directory, SHA)
        rc.observe_capture(capture, 'finish', copy_ref, 1405, 0)
        self.assertTrue(capture.failed)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_disabled_invalid_config_and_export_failure_are_isolated(self):
        with patch.dict(rc.os.environ, {}, clear=True):
            self.assertIsNone(rc.open_capture())
        with patch.dict(rc.os.environ, {'WORKER_REFERENCE_EXPORT_ENABLED': 'true'}, clear=True):
            self.assertIsNone(rc.open_capture())
        identity, copy_ref, registry = fixture()
        capture = rc.ReferenceCapture(self.directory, SHA)
        capture.capture_identity(identity)
        capture.capture_registry(registry)
        with patch.object(rc, 'publish_bundle', side_effect=OSError('synthetic')):
            rc.observe_capture(capture, 'finish', copy_ref, 1405, 1)
        self.assertTrue(capture.failed)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_capture_manifest_and_no_mutation(self):
        identity, copy_ref, registry = fixture()
        original = identity.copy(deep=True)
        capture = rc.ReferenceCapture(self.directory, SHA)
        capture.capture_identity(identity)
        capture.count('target_rows', 10)
        capture.count('history_rows', 300)
        capture.capture_registry(registry)
        capture.mark('variant')
        rc.observe_capture(capture, 'finish', copy_ref, 1405, 2)
        self.assertFalse(capture.failed)
        file, = self.directory.glob('*.json')
        result = rc.load_bundle(self.directory, file.stem, expected_source_commit=SHA,
                                expected_year=1405, min_cutoff=capture.cutoff,
                                max_age=timedelta(hours=1))
        pd.testing.assert_frame_equal(identity, original)
        pd.testing.assert_frame_equal(result['identity_snapshot'], original)
        self.assertEqual(result['manifest']['fit_input_counts']['copy_fit_valid_rows'], 300)
        self.assertEqual(result['manifest']['fit_input_counts']['canonical_updated_rows'], 2)
        self.assertIn('variant', result['manifest']['timings'])


if __name__ == '__main__':
    unittest.main()
