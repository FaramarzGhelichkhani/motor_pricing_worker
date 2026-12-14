"""Offline acceptance of test-only connection policy."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from phase1a_pg_config import (read_test_url, validate_test_url, expected_connect_kwargs,
    native_connection_allowed, backend_matches, TEST_URL, REMOTE_HOST)

LOCAL = "postgresql+psycopg2://fixture:synthetic@127.0.0.1:5432/phase1a_test"
REMOTE = LOCAL.replace("127.0.0.1:5432", REMOTE_HOST + ":31497")


class TestPostgresEndpointPolicy(unittest.TestCase):
    def test_dotenv_only_reads_test_variable_and_env_wins(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("DATABASE_URL=never-use-this\n", encoding="utf-8")
            self.assertIsNone(read_test_url(root, {}))
            with (root / ".env").open("a", encoding="utf-8") as f:
                f.write(TEST_URL + "=" + REMOTE + "\n")
            self.assertEqual(read_test_url(root, {}), REMOTE)
            self.assertEqual(read_test_url(root, {TEST_URL: LOCAL}), LOCAL)
            self.assertEqual(read_test_url(root, {TEST_URL: ""}), "")

    def test_remote_requires_separate_approval(self):
        self.assertEqual(validate_test_url(LOCAL).host, "127.0.0.1")
        with self.assertRaises(ValueError):
            validate_test_url(REMOTE)
        self.assertEqual(validate_test_url(REMOTE, allow_remote=True).host, REMOTE_HOST)

    def test_reject_other_db_host_and_unsafe_options(self):
        invalid = [REMOTE.replace("phase1a_test", "workerdbtzf_db"),
                   REMOTE.replace(REMOTE_HOST, "example.invalid"),
                   REMOTE.replace(":31497", ""), REMOTE.replace(":synthetic", ""),
                   REMOTE.replace("postgresql+psycopg2", "postgresql+asyncpg"),
                   REMOTE + "?host=example.invalid", REMOTE + "?dbname=workerdbtzf_db",
                   REMOTE + "?options=-csearch_path=public", REMOTE + "?sslmode=disable",
                   REMOTE + "?sslmode=require&sslmode=verify-full"]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_test_url(value, allow_remote=True)

    def test_native_guard_pins_exact_connection_and_schema(self):
        url = validate_test_url(REMOTE + "?sslmode=require", allow_remote=True)
        expected = expected_connect_kwargs(url)
        self.assertTrue(native_connection_allowed(expected, (), expected))
        self.assertTrue(native_connection_allowed(expected, (), dict(expected,
                        options="-csearch_path=phase1a_" + "a"*32)))
        for kwargs in (dict(expected, dbname="workerdbtzf_db"),
                       dict(expected, port=5432), dict(expected, host="127.0.0.1"),
                       dict(expected, sslmode="disable"), dict(expected, hostaddr="127.0.0.1"),
                       dict(expected, options="-csearch_path=public")):
            self.assertFalse(native_connection_allowed(expected, (), kwargs))
        self.assertFalse(native_connection_allowed(expected, ("dsn",), {}))
        self.assertFalse(native_connection_allowed(None, (), expected))

    def test_remote_proxy_backend_identity_vs_local(self):
        url = validate_test_url(REMOTE, allow_remote=True)
        row = dict(db="phase1a_test", usr="fixture", server="10.0.0.8", port=5432)
        self.assertTrue(backend_matches(url, row))
        self.assertFalse(backend_matches(url, dict(row, db="workerdbtzf_db")))
        self.assertFalse(backend_matches(url, dict(row, usr="other")))
        self.assertFalse(backend_matches(url, dict(row, server=None)))
        local = validate_test_url(LOCAL)
        self.assertFalse(backend_matches(local, row))
        self.assertTrue(backend_matches(local, dict(row, server="127.0.0.1")))
