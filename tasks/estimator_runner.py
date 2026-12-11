"""Standalone nightly estimator. Default is a read-only, non-publishing run."""
import argparse
import logging
import os
import resource
import sys
import time

LOG = logging.getLogger("estimator_runner")
LOCK_KEY = 73103020411


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Allow production writes")
    parser.add_argument("--loss-function", default=None, help="Override the residual model loss")
    parser.add_argument("--algorithm", default=None, help="Caller-supplied database algorithm label")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    started = time.monotonic()
    try:
        # Set before importing any numerical library.
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ[key] = "1"
        os.environ.setdefault("ML_THREADS", "1")
        if not 1 <= int(os.environ["ML_THREADS"]) <= 64:
            raise ValueError("ML_THREADS must be between 1 and 64")
        for key in ("DATABASE_URL", "DJANGO_DB_URL"):
            if not os.environ.get(key):
                raise ValueError(f"{key} must be configured")
        os.environ["ENVIRONMENT"] = "production"
        if not args.publish:
            os.environ["PGOPTIONS"] = (os.environ.get("PGOPTIONS", "") +
                                      " -c default_transaction_read_only=on").strip()

        from sqlalchemy import text
        from core.database import engine, django_engine
        from tasks.estimator_v2 import run_price_estimation_pipeline

        for db_engine in (engine, django_engine):
            if db_engine.dialect.name != "postgresql":
                raise ValueError("Both estimator databases must be PostgreSQL")
            if not args.publish:
                with db_engine.connect() as conn:
                    if conn.execute(text("SHOW transaction_read_only")).scalar_one() != "on":
                        raise RuntimeError("Read-only verification failed")

        # A session-scoped lock shared by new Worker and Django runners.
        # Old deployed versions do not take this lock; disable old schedule before cutover.
        with django_engine.connect() as conn:
            acquired = conn.execute(text("SELECT pg_try_advisory_lock(:key)"),
                                    {"key": LOCK_KEY}).scalar_one()
            if not acquired:
                LOG.error("Another estimator is running; aborting")
                return 2
            try:
                result = run_price_estimation_pipeline(
                    publish=args.publish, loss_function=args.loss_function,
                    algorithm=args.algorithm,
                )
                if result is not True:
                    LOG.error("Estimator did not complete successfully")
                    return 1
                return 0
            finally:
                conn.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": LOCK_KEY})
    except Exception:
        LOG.exception("Standalone estimator failed")
        return 1
    finally:
        LOG.info("Estimator metrics: elapsed_seconds=%.2f max_rss_mib=%.2f",
                 time.monotonic() - started,
                 resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


if __name__ == "__main__":
    sys.exit(main())
