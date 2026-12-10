import os
import logging
import json
import resource
import time
import uuid
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import jdatetime
import pandas as pd
from sqlalchemy.orm import Session

from core.config import LOOKBACK_DAYS
from core.models import ProcessedListing
from core.database import DjangoSession, SessionLocal
from ml_engine._01_data_prep import DataPreprocessor
from motorcycle_surface.core import MotorcyclePriceSurface, SurfaceConfig
from motorcycle_surface.release_gate import validate_recent_oof_release
from motorcycle_surface.publication_policy import POLICY_VERSION


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def _audit_run_dir(asof, audit):
    root = Path(os.getenv('ESTIMATOR_AUDIT_DIR', 'output/release_audits'))
    return root / f"{pd.Timestamp(asof).date()}_{audit['run_id']}"


_ANALYSIS_REPORTS = (
    ('backtest_results', 'backtest_results.csv', None),
    ('backtest_cells', 'backtest_cells.csv.gz', 'gzip'),
    ('model_quality_report', 'model_quality_report.csv', None),
)


def _persist_analysis_reports(asof, audit, builder, *, names=None, required=False):
    """Save existing analysis frames; never train again or write to a database."""
    manifest = audit.setdefault('artifacts', {})
    for attribute, filename, compression in _ANALYSIS_REPORTS:
        if names is not None and attribute not in names:
            continue
        if attribute in manifest:
            continue
        target = _audit_run_dir(asof, audit) / filename
        staging = target.with_name(target.name + '.tmp')
        try:
            frame = getattr(builder, attribute, None)
            if frame is None or frame.empty:
                manifest[attribute] = {'status': 'not_available'}
                if required:
                    raise RuntimeError(f'Required analysis report is empty: {attribute}')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Explicit compression is needed because the staging name ends in .tmp.
            # Chunked CSV export limits temporary memory during serialization.
            frame.to_csv(staging, index=False, compression=compression,
                         encoding='utf-8', chunksize=500)
            staging.replace(target)
            manifest[attribute] = {
                'status': 'saved',
                'file': filename,
                'rows': len(frame),
                'columns': len(frame.columns),
                'bytes': target.stat().st_size,
            }
            logger.info('Analysis report saved: %s | rows=%s', target, len(frame))
        except Exception as exc:
            manifest[attribute] = {'status': 'error', 'error_type': type(exc).__name__}
            try:
                staging.unlink(missing_ok=True)
            except OSError:
                logger.warning('Could not remove incomplete report: %s', staging)
            logger.exception('Could not persist analysis report: %s', attribute)
            if required:
                raise
        finally:
            # Release the temporary model-quality frame before the next export.
            # Backtest frames are still owned by the builder.
            frame = None


def _persist_release_audit(asof, status, report, *, audit, started, final=False):
    """Update one file per run; approval is not proof of database commit."""
    outdir = _audit_run_dir(asof, audit)
    outdir.mkdir(parents=True, exist_ok=True)
    filename = outdir / 'release_audit.json'
    staging = filename.with_suffix('.json.tmp')
    payload = {
        'asof': str(pd.Timestamp(asof).date()),
        'status': status,
        'policy_version': POLICY_VERSION,
        **audit,
        'duration_seconds': round(time.monotonic() - started, 2),
        'peak_ram_mib': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
        'finished_at': datetime.now(ZoneInfo("Asia/Tehran")).isoformat() if final else None,
        'report': report,
    }
    staging.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    staging.replace(filename)
    logger.info('Release audit saved: %s', filename)


def run_price_estimation_pipeline(*, publish=True, loss_function=None, algorithm=None):
    """Daily ads-only training, market-risk publication and database update."""
    logger.info("Starting daily price estimation pipeline...")

    # One Gregorian business date for the whole pipeline; no same-day ads.
    asof = pd.Timestamp(datetime.now(ZoneInfo("Asia/Tehran")).date())
    cutoff = asof.date() - timedelta(days=LOOKBACK_DAYS)
    cutoff_jalali = jdatetime.date.fromgregorian(date=cutoff).strftime("%Y-%m-%d")
    asof_jalali = jdatetime.date.fromgregorian(date=asof.date()).strftime("%Y-%m-%d")

    started = time.monotonic()
    audit = {
        'run_id': uuid.uuid4().hex,
        'started_at': datetime.now(ZoneInfo("Asia/Tehran")).isoformat(),
        'git_commit': os.getenv('ESTIMATOR_GIT_COMMIT'),
        'algorithm': algorithm,
        'loss_function': loss_function,
        'requirements_hash': os.getenv('ESTIMATOR_REQUIREMENTS_HASH'),
        'installed_dependencies_hash': os.getenv('ESTIMATOR_DEPENDENCIES_HASH'),
        'ml_threads': None,
        'mode': 'publish' if publish else 'dry_run',
        'quality_approved': False,
        'publication_attempted': False,
        'publication_success': None,
        'eligible_cells': None,
        'eligible_models': None,
        'published_cells': 0,
        'published_models': 0,
        'database_results': None,
        'artifacts': {},
    }
    report = {}
    status = 'error'
    db: Session | None = None
    django_db = None
    surface_builder = None
    try:
        config = SurfaceConfig(age_iterations=2000, residual_iterations=3000,
                               threads=int(os.getenv('ML_THREADS', '6')))
        if loss_function is not None:
            config.residual_loss_function = loss_function
        audit.update(ml_threads=config.threads, loss_function=config.residual_loss_function,
                     algorithm=algorithm if algorithm is not None else f'TwoStage24:{config.residual_loss_function}')
        db = SessionLocal()
        django_db = DjangoSession()
        # 1. Load ads and Django model IDs (same queries as the original runner).
        query_ids = """
            SELECT m.id AS motorcycle_model_id, b.name_en AS real_brand,
                   m.name_en AS real_model, m.is_original AS is_original,
                   m.parent_id AS parent_id
            FROM motor_motormodel m
            JOIN motor_brand b ON m.brand_id = b.id
            WHERE m.parent_id IS NOT NULL
        """
        django_models_df = pd.read_sql(query_ids, django_db.bind)

        query = db.query(ProcessedListing).filter(
            ProcessedListing.is_valid_ad == 1,
            ProcessedListing.status == 'PROCESSED_OK',
            ProcessedListing.publish_date >= cutoff_jalali,
            ProcessedListing.publish_date < asof_jalali,
        ).statement
        raw_df = pd.read_sql(query, db.bind)
        if raw_df.empty:
            logger.warning("No eligible listings for asof=%s", asof.date())
            status = "no_data"
            return {"status": "no_data"}

        raw_df = raw_df.merge(django_models_df, on=["real_brand", "real_model"], how="left")
        if "source" in raw_df.columns:
            raw_df = raw_df.loc[raw_df["source"].fillna("ads").astype(str).str.lower().eq("ads")].copy()

        # 2. Preprocess ads only. The asof-aware Preprocessor accepts asof.
        logger.info("Preprocessing %s ads | asof=%s", len(raw_df), asof.date())
        preprocessor = DataPreprocessor(raw_df=raw_df, asof=asof)
        cleaned_df = preprocessor.enrich_feature(enable_baseline=False)
        if cleaned_df.empty:
            logger.warning("No data after preprocessing")
            status = "no_data_after_prep"
            return {"status": "no_data_after_prep"}

        # 3. Train and generate all age-valid mileage buckets.
        logger.info("Training motorcycle price surfaces...")
        surface_builder = MotorcyclePriceSurface(
            crawler_db=db,
            production_db=django_db,  # Only approved USED prices.
            config=config,
        )
        if algorithm is not None:
            if not isinstance(algorithm, str) or not algorithm.strip() or len(algorithm) > 120:
                raise ValueError('algorithm must be a non-empty string of at most 120 characters')
            surface_builder.algo = algorithm
        logger.info('Estimator algorithm=%s | residual_loss_function=%s',
                    surface_builder.algo, config.residual_loss_function)
        surface_builder.fit(cleaned_df, asof=asof, do_backtest=True)
        _persist_analysis_reports(asof, audit, surface_builder,
                                  names={'backtest_results', 'backtest_cells'}, required=True)
        surface = surface_builder.create_surface(asof=asof)
        _persist_analysis_reports(asof, audit, surface_builder,
                                  names={'model_quality_report'}, required=True)

        # Only the market-risk policy is allowed to set is_reliable.
        if surface.empty:
            raise ValueError("Empty surface: database not updated")
        if not surface["policy_version"].eq(POLICY_VERSION).all():
            raise ValueError("market-risk publication policy was not applied")
        if not surface["is_reliable"].equals(surface["publication_allowed"]):
            raise ValueError("is_reliable does not match market-risk publication decision")
        if "is_factory" in surface and surface["is_factory"].fillna(False).any():
            raise ValueError("Factory price found in used-market surface")

        # Apply all quality gates before optional publication.
        # Fail-closed BEFORE modifying either database when quality degrades.
        published = surface.loc[surface['is_reliable']]
        audit.update(eligible_cells=len(published), eligible_models=int(published.motorcycle_model_id.nunique()), total_cells=len(surface))
        if published.motorcycle_model_id.nunique() < 100:
            raise ValueError('Publication safety stop: fewer than 100 models')
        report = validate_recent_oof_release(surface_builder)
        audit['quality_approved'] = True
        if not publish:
            status = 'dry_run_approved'
            logger.info('Dry run approved; no database publication | rows=%s | models=%s',
                        len(published), published.motorcycle_model_id.nunique())
            return True

        # A durable approval audit must exist before attempting any write.
        # Pending counts are unknown until the database writer returns.
        pending_audit = dict(audit, published_cells=None, published_models=None)
        _persist_release_audit(asof, 'publication_pending', report, audit=pending_audit, started=started)
        audit.update(publication_attempted=True, published_cells=None, published_models=None)
        result = surface_builder.update_database()
        audit['publication_success'] = True
        status = 'published'
        audit['database_results'] = result
        production = result.get('production', {})
        audit['published_cells'] = production.get('inserted')
        audit['published_models'] = production.get('motorcycle_count')
        logger.info("Done | asof=%s | total=%s | published=%s | models=%s",
                    asof.date(), len(surface), audit['published_cells'], audit['published_models'])
        return True

    except Exception as exc:
        for session in (db, django_db):
            if session is not None:
                try:
                    session.rollback()
                except Exception:
                    logger.exception('Session rollback failed')
        if audit['publication_attempted']:
            status = 'publication_unconfirmed'
            # A durable two-phase COMMIT may exist; do not claim rollback.
            audit['published_cells'] = None
            audit['published_models'] = None
        else:
            status = 'blocked' if publish else 'dry_run_blocked'
        report = getattr(exc, 'report', report)
        audit['error_type'] = type(exc).__name__
        logger.exception('Pipeline failed; inspect publication status before retrying')
        return {"status": "error", "message": str(exc)}
    finally:
        try:
            # Keep completed diagnostics on failed/blocked runs too. Never
            # overwrite a saved report or retry a report that already failed.
            _persist_analysis_reports(asof, audit, surface_builder)
        except Exception:
            logger.exception('Could not finish analysis report manifest')
        try:
            _persist_release_audit(asof, status, report, audit=audit, started=started, final=True)
        except Exception:
            logger.exception('Could not persist final release audit')
        for session in (db, django_db):
            if session is not None:
                session.close()
