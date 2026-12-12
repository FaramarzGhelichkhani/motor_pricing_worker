"""Run Phase 1A and/or existing Divar regression tests with synthetic config.

Works in Bash, PowerShell and CMD:
    python tests/run_phase1a_tests.py --baseline
    python tests/run_phase1a_tests.py
Optional disposable loopback PG database (no Docker dependency):
    PHASE1A_TEST_DATABASE_URL=<explicit test URL>
Python networking is denied. The opt-in psycopg driver uses only the guarded
local PostgreSQL URL in PostgreSQLTrackingTests.
"""
import argparse
import os
from pathlib import Path
import socket
import sys
import unittest

import dotenv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="Existing tests only")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.dont_write_bytecode = True
    os.environ.update({
        "ENVIRONMENT": "development",
        "DATABASE_URL": "sqlite:///:memory:",
        "DJANGO_DB_URL": "postgresql+psycopg2://test:test@127.0.0.1:1/test",
        "DJANGO_DB_INTERAL_URL": "postgresql+psycopg2://test:test@127.0.0.1:1/test",
        "GEMINI_API_KEY": "isolated-test-key",
        "GEMINI_API_KEY_RESERVE": "isolated-test-key",
        "MODEL_NAME": "test-model",
        "PROXY_URL": "",
        "WORKER_RUN_TRACKING_ENABLED": "false",
        "PHASE1A_ISOLATED_TEST": "1",
        "PYTHON_DOTENV_DISABLED": "1",
    })
    dotenv.load_dotenv = lambda *a, **k: False
    attempts = []

    def deny_network(*a, **k):
        attempts.append(1)
        raise OSError("Python network disabled in isolated tests")

    socket.socket.connect = deny_network
    socket.socket.connect_ex = deny_network
    socket.create_connection = deny_network
    socket.getaddrinfo = deny_network
    loader = unittest.TestLoader()
    suite = loader.discover(str(root / "tests"), pattern="test_divar_*.py",
                            top_level_dir=str(root / "tests"))
    if not args.baseline:
        suite.addTests(loader.discover(str(root / "tests"),
                                      pattern="test_worker_run_tracking.py",
                                      top_level_dir=str(root / "tests")))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print("Network attempts:", len(attempts))
    print("Tests:", result.testsRun, "Failures:", len(result.failures),
          "Errors:", len(result.errors), "Skipped:", len(result.skipped))
    return 0 if result.testsRun and result.wasSuccessful() and not attempts else 1


if __name__ == "__main__":
    sys.exit(main())
