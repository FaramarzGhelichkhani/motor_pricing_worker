"""Isolated test runner; no Docker, provider network or production credentials.

    python tests/run_phase1a_tests.py --baseline
    python tests/run_phase1a_tests.py

Optional PostgreSQL integration is for a reviewer-owned disposable database only:
    PHASE1A_TEST_DATABASE_URL=postgresql+psycopg2://...@127.0.0.1:PORT/phase1a_test
    python tests/run_phase1a_tests.py --postgres
For the approved AsiaTech remote endpoint add --allow-remote-postgres.
Only the dedicated test URL can be read from the project .env.
Use a dedicated non-superuser role and empty public schema. No implicit opt-in.
"""
import argparse
import os
from pathlib import Path
import socket
import sys
import unittest

import dotenv
from phase1a_pg_config import (read_test_url, validate_test_url, expected_connect_kwargs,
                               native_connection_allowed, REMOTE_APPROVAL)


def isolated_environment(inherited, postgres=False):
    # Retain operating-system essentials only, not project secrets, proxies,
    # PG service options or any inherited opt-in/test marker.
    keep = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "TMPDIR",
            "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TZ", "TZDIR",
            "LANG", "LC_ALL", "LC_CTYPE", "PYTHONIOENCODING"}
    env = {key: value for key, value in inherited.items() if key.upper() in keep}
    env.update({
        "ENVIRONMENT": "development",
        "DATABASE_URL": "sqlite:///:memory:",
        "DJANGO_DB_URL": "postgresql+psycopg2://test:test@127.0.0.1:1/test",
        "DJANGO_DB_INTERAL_URL": "postgresql+psycopg2://test:test@127.0.0.1:1/test",
        "GEMINI_API_KEY": "isolated-test-key",
        "GEMINI_API_KEY_RESERVE": "isolated-test-key",
        "MODEL_NAME": "test-model",
        "PROXY_URL": "",
        "WORKER_RUN_TRACKING_ENABLED": "false",
        "WORKER_PROCESSING_TRACKING_ENABLED": "false",
        "WORKER_FRESH_FIRST_ENABLED": "false",
        "WORKER_CRAWL_EIGHT_SLOTS_ENABLED": "false",
        "DIVAR_HEALTH_MONITORING_ENABLED": "false",
        "WORKER_REFERENCE_EXPORT_ENABLED": "false",
        "WORKER_ENRICHMENT_ENABLED": "false",
        "OPPORTUNITY_ENABLED": "false",
        "OPPORTUNITY_SHADOW_MODE": "true",
        "OPPORTUNITY_SEND_ENABLED": "false",
        "OPPORTUNITY_LOCAL_MARKET_ENABLED": "false",
        "OPPORTUNITY_LLM_ENABLED": "false",
        "OPPORTUNITY_LLM_PROVIDER_APPROVED": "false",
        "OPPORTUNITY_MAX_CANDIDATES": "30",
        "OPPORTUNITY_MAX_PER_RUN": "15",
        "OPPORTUNITY_MATH_FALLBACK_ENABLED": "false",
        "BALE_ENABLED": "false",
        "DAILY_REPORT_ENABLED": "false",
        "DAILY_REPORT_SEND_ENABLED": "false",
        "DIVAR_HEALTH_ALERT_ENABLED": "false",
        "DIVAR_HEALTH_ALERT_SEND_ENABLED": "false",
        "PHASE1A_ISOLATED_TEST": "1",
        "PHASE1A_POSTGRES_OPT_IN": "1" if postgres else "0",
        "PYTHON_DOTENV_DISABLED": "1",
    })
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="Existing tests only")
    parser.add_argument("--postgres", action="store_true", help="Explicit disposable PostgreSQL integration opt-in")
    parser.add_argument("--allow-remote-postgres", action="store_true",
                        help="Explicitly allow the approved AsiaTech phase1a_test endpoint")
    args = parser.parse_args()
    if args.allow_remote_postgres and not args.postgres:
        parser.error("--allow-remote-postgres requires --postgres")
    if args.baseline and args.postgres:
        parser.error("--postgres is only for the full suite")
    root = Path(__file__).resolve().parents[1]
    pg_url = read_test_url(root, os.environ) if args.postgres else None
    if args.postgres and not pg_url:
        parser.error("--postgres requires PHASE1A_TEST_DATABASE_URL in environment or project .env")
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.dont_write_bytecode = True
    # Parse every Phase 1A/1B entry point and affected test module before
    # imports. Compile in memory only, even when running --baseline.
    for relative in (
        "main.py", "core/crawl_schedule.py", "core/operational_models.py",
        "pipeline/_00_crawler.py", "tasks/cycle_tracking.py", "tasks/process_batch.py",
        "tasks/processing_tracking.py", "tasks/processing_selection.py", "tests/test_opportunity_processing_selection.py", "tests/test_worker_run_tracking.py",
        "tests/test_worker_processing_tracking.py", "tests/run_phase1a_tests.py",
        "tasks/extraction_health.py", "tests/test_extraction_health.py",
        "tests/test_extraction_health_integration.py",
        "tasks/reference_cache.py", "tasks/update_processed_listings.py",
        "tests/test_reference_cache.py", "tests/test_reference_capture.py",
        "opportunities/__init__.py", "opportunities/enrichment.py",
        "tests/test_incremental_enrichment.py",
        "opportunities/continuation_state.py", "opportunities/continuation_members.py",
        "tests/test_opportunity_continuation_state.py",
        "opportunities/continuation_reference.py", "opportunities/continuation_ledger.py", "opportunities/provider_budget.py",
        "tests/test_opportunity_continuation_ledger.py",
        "tests/test_opportunity_continuation_integration.py",
        "opportunities/continuation_recovery.py", "opportunities/continuation_cohort.py",
        "opportunities/continuation_dispatch.py", "tests/test_opportunity_continuation_dispatch.py",
        "tests/test_opportunity_eight_slots.py",
        "tests/test_opportunity_continuation_postgres.py",
        "tests/phase1a_pg_config.py", "tests/test_opportunity_postgres_config.py",
        "tests/test_opportunity_continuation_prepare.py", "tests/test_opportunity_continuation_science.py",
        "opportunities/detector.py", "opportunities/market.py", "opportunities/runner.py",
        "tests/test_opportunity_detector.py", "tests/test_opportunity_market.py",
        "tests/test_opportunity_runner.py",
        "opportunities/reranking_prompt.py", "opportunities/reranker.py", "opportunities/llm_tracking.py", "opportunities/gemini_adapter.py",
        "scripts/check_opportunity_prompt.py", "scripts/run_opportunity_prompt_suite.py",
        "opportunities/reranking_prompt_v5.py", "opportunities/reranking_prompt_v51.py",
        "scripts/opportunity_prompt_diagnostics.py", "tests/test_opportunity_prompt_suite.py",
        "opportunities/provider_policy.py", "opportunities/provider_diagnostics.py",
        "tests/test_opportunity_provider_policy.py",
        "tests/test_llm_reranker.py", "tests/test_llm_tracking.py", "tests/test_llm_adapter.py",
        "opportunities/bale.py", "opportunities/notification_render.py", "opportunities/notification_reports.py",
        "opportunities/notification_outbox.py", "opportunities/notification_shadow.py",
        "tests/test_notification_phase7.py", "opportunities/notification_live.py",
        "tests/test_opportunity_notification_live.py",
    ):
        source = (root / relative).read_bytes()
        compile(source, relative, "exec")
    print("Tracking syntax preflight: PASS")
    clean = isolated_environment(os.environ, args.postgres)
    os.environ.clear()
    os.environ.update(clean)
    dotenv.load_dotenv = lambda *a, **k: False
    attempts = []
    allowed_native = []
    pg_expected = None
    if args.postgres:
        try:
            url = validate_test_url(pg_url, allow_remote=args.allow_remote_postgres)
            pg_expected = expected_connect_kwargs(url)
        except ValueError as exc:
            parser.error(str(exc))
        os.environ["PHASE1A_TEST_DATABASE_URL"] = pg_url
        os.environ[REMOTE_APPROVAL] = "1" if args.allow_remote_postgres else "0"

    def deny_network(*a, **k):
        attempts.append(1)
        raise OSError("Python network disabled in isolated tests")

    socket.socket.connect = deny_network
    socket.socket.connect_ex = deny_network
    socket.create_connection = deny_network
    socket.getaddrinfo = deny_network

    # libpq uses native sockets; Python's socket guard alone is insufficient.
    # This project uses psycopg2, and only the explicit test endpoint is allowed.
    import psycopg2
    native_connect = psycopg2.connect

    def guarded_pg_connect(*a, **kw):
        if not native_connection_allowed(pg_expected, a, kw):
            attempts.append(1)
            raise OSError("Unapproved native PostgreSQL connection blocked")
        allowed_native.append(1)
        return native_connect(**kw)

    psycopg2.connect = guarded_pg_connect
    loader = unittest.TestLoader()
    suite = loader.discover(str(root / "tests"), pattern="test_divar_*.py",
                            top_level_dir=str(root / "tests"))
    if not args.baseline:
        suite.addTests(loader.discover(str(root / "tests"),
                                      pattern="test_worker_run_tracking.py",
                                      top_level_dir=str(root / "tests")))
        suite.addTests(loader.discover(str(root / "tests"),
                                      pattern="test_worker_processing_tracking.py",
                                      top_level_dir=str(root / "tests")))
        suite.addTests(loader.discover(str(root / "tests"),
                                      pattern="test_extraction_health*.py",
                                      top_level_dir=str(root / "tests")))
        suite.addTests(loader.discover(str(root / "tests"),
                                      pattern="test_reference_*.py",
                                      top_level_dir=str(root / "tests")))
        suite.addTests(loader.discover(str(root / "tests"),
                                      pattern="test_incremental_enrichment.py",
                                      top_level_dir=str(root / "tests")))
        suite.addTests(loader.discover(str(root / "tests"),
                                      pattern="test_opportunity_*.py",
                                      top_level_dir=str(root / "tests")))
        suite.addTests(loader.discover(str(root / "tests"),
                                      pattern="test_llm_*.py",
                                      top_level_dir=str(root / "tests")))
        suite.addTests(loader.discover(str(root / "tests"),
                                      pattern="test_notification_phase7.py",
                                      top_level_dir=str(root / "tests")))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    pg_skips = sum("PostgreSQL" in str(test) for test, _ in result.skipped)
    print("Network attempts:", len(attempts))
    print("Approved native PostgreSQL connections:", len(allowed_native))
    print("PostgreSQL requested:", args.postgres, "PostgreSQL skipped:", pg_skips)
    print("Tests:", result.testsRun, "Failures:", len(result.failures),
          "Errors:", len(result.errors), "Skipped:", len(result.skipped))
    pg_ok = not args.postgres or (bool(allowed_native) and not pg_skips)
    return 0 if result.testsRun and result.wasSuccessful() and not attempts and pg_ok else 1


if __name__ == "__main__":
    sys.exit(main())
