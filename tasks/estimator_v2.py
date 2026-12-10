import os
import logging
import json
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

def _persist_release_audit(asof, status, report):
    # No database write: on release failure, the last snapshot is untouched.
    outdir = Path('output/release_audits')
    outdir.mkdir(parents=True, exist_ok=True)
    filename = outdir / f'used_release_{pd.Timestamp(asof).date()}_{status}.json'
    staging = filename.with_suffix('.json.tmp')
    staging.write_text(json.dumps({
        'asof': str(pd.Timestamp(asof).date()),
        'status': status,
        'policy_version': POLICY_VERSION,
        'report': report,
    }, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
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

    db: Session = SessionLocal()
    django_db = DjangoSession()
    try:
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
            return {"status": "no_data_after_prep"}

        # 3. Train and generate all age-valid mileage buckets.
        logger.info("Training motorcycle price surfaces...")
        config = SurfaceConfig(age_iterations=2000, residual_iterations=3000,
                               threads=int(os.getenv('ML_THREADS', '6')))
        if loss_function is not None:
            config.residual_loss_function = loss_function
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
        surface = surface_builder.create_surface(asof=asof)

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
        if published.motorcycle_model_id.nunique() < 100:
            raise ValueError('Publication safety stop: fewer than 100 models')
        release_report = validate_recent_oof_release(surface_builder)
        if not publish:
            _persist_release_audit(asof, 'dry_run_approved', release_report)
            logger.info('Dry run approved; no database publication | rows=%s | models=%s',
                        len(published), published.motorcycle_model_id.nunique())
            return True
        _persist_release_audit(asof, 'approved', release_report)
        surface_builder.update_database()
        published = surface.loc[surface["is_reliable"]]
        models = published["motorcycle_model_id"].nunique()
        logger.info("Done | asof=%s | total=%s | published=%s | models=%s",
                    asof.date(), len(surface), len(published), models)
        return True

    except Exception as exc:
        db.rollback()
        django_db.rollback()
        try:
            _persist_release_audit(asof, 'blocked' if publish else 'dry_run_blocked', getattr(exc, 'report', {'error':str(exc)}))
        except Exception:
            logger.exception('Could not persist failed release audit')
        logger.exception('Pipeline failed; existing committed snapshot retained')
        return {"status": "error", "message": str(exc)}
    finally:
        db.close()
        django_db.close()
