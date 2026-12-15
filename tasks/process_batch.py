from collections import Counter
from tasks.extraction_health import observe, log_summary
from tasks.cycle_tracking import TrackingAbort
from sqlalchemy.orm import Session
from core.models import RawListing, ProcessedListing
from pipeline import extract_raw_cleaned_features
from pipeline import validate_pre_conditions
from pipeline import  normalize_ai_output
from pipeline import AICritic
from pipeline import get_mileage_bucket
from dictionary.classifier_manager import engine 

ai_client = AICritic()

def _observe(metrics, event, tokens=()):
    if metrics is not None:
        try:
            metrics.note(event, tokens)
        except Exception:
            # Telemetry cannot convert a committed canonical outcome to failure.
            metrics.observation_failed = True


class RecoveryCommitUnconfirmed(TrackingAbort):
    """Stop the pass; a canonical/evidence transaction may have committed."""


def _commit_terminal(db, token, metrics):
    callback = getattr(metrics, 'before_terminal_commit', None)
    if callback is None:
        db.commit()
        return
    try:
        # Flush actual canonical writes (including server defaults) before
        # proving their result. Callback MUST NOT commit or roll back.
        from tasks.cycle_tracking import _bounded
        _bounded(db)
        db.flush()
        callback(db, token)
        db.commit()
    except Exception:
        try:
            db.rollback()
        except Exception:
            db.invalidate()
        # Never route a lost ACK through the legacy Raw=-1 error handler.
        raise RecoveryCommitUnconfirmed('RECOVERY_TERMINAL_COMMIT_UNCONFIRMED') from None


def run_processing_cycle(db: Session, batch_size: int = 30, *, metrics=None, tokens=None):
    query = db.query(RawListing).filter(RawListing.is_processed == 0)
    if tokens is not None:
        if len(tokens) > batch_size or len(set(tokens)) != len(tokens):
            raise ValueError("INVALID_PROCESSING_SELECTION")
        query = query.filter(RawListing.token.in_(tokens))
    raw_ads = query.order_by(RawListing.crawled_at, RawListing.token).limit(batch_size).all()
    if not raw_ads: return 0
    _observe(metrics, "selected", (raw.token for raw in raw_ads))

    rejected_count = 0
    local_reasons = Counter()
    ai_outcomes = Counter()
    prep_failed = db_failed = 0
    seen = set()
    unmatched_or_duplicate = 0
    batch_payloads = []
    features_map = {}
    extraction_health = Counter()
    monitor = getattr(metrics, "health_monitor", None)

    # فاز 1: پردازش محلی (پایتون)
    for raw in raw_ads:
        try:
            health = {}
            try:
                features = extract_raw_cleaned_features(raw.raw_json, health=health)
            except Exception as exc:
                if monitor is not None:
                    observe(monitor, "record_extraction", raw.token, health, None)
                extraction_health["extraction_errors"] += 1
                extraction_health["schema_warnings"] += 1
                print(f"WARNING: DIVAR_SCHEMA_SUSPECTED token={raw.token} "
                      f"error_type={type(exc).__name__} "
                      f"json_keys={health.get('json_keys', [])}", flush=True)
                raise
            if monitor is not None:
                observe(monitor, "record_extraction", raw.token, health, features)
            missing = health.get("missing", [])
            if missing:
                extraction_health.update(missing)
                extraction_health["schema_warnings"] += 1
                print(f"WARNING: DIVAR_SCHEMA_SUSPECTED token={raw.token} "
                      f"missing={','.join(missing)} "
                      f"json_keys={health.get('json_keys', [])}", flush=True)

            is_valid, reject_reason = validate_pre_conditions(features)
            if not is_valid:
                token = raw.token
                if getattr(metrics, 'before_terminal_commit', None) is None:
                    _save_rejected(db, token, features, reject_reason)
                else:
                    _save_rejected(db, token, features, reject_reason, metrics=metrics)
                rejected_count += 1
                local_reasons[reject_reason] += 1
                _observe(metrics, "local_finalized", (token,))
                continue

            sys_brand, sys_model = engine.rule_engine_guess(features["title"], features["description"], features["brand_model_raw"])
            
            features_map[raw.token] = features
            batch_payloads.append({
                "token": raw.token,
                "title": features["title"],
                "description": features["description"],
                "sys_brand": sys_brand, "sys_model": sys_model, 
                "engine_volume": features["engine_volume"],
            })
        except RecoveryCommitUnconfirmed:
            raise
        except Exception as e:
            db.rollback()
            print(f"Error prepping {raw.token}: {e}")
            prep_failed += 1
            _observe(metrics, "prep_failed", (raw.token,))

    # فاز 2: هوش مصنوعی
    print(f"Batch selected={len(raw_ads)} locally_rejected={rejected_count} Gemini_candidates={len(batch_payloads)}")
    fields = ("extraction_errors", "price_source", "city", "brand_model_raw",
              "mileage", "title", "production_year", "schema_warnings")
    print("EXTRACTION HEALTH: " + f"selected={len(raw_ads)} " +
          " ".join(f"{key}={extraction_health[key]}" for key in fields), flush=True)
    def log_outcomes():
        log_summary(f"Batch outcomes: selected={len(raw_ads)} local_reasons={dict(sorted(local_reasons.items()))} "
              f"AI_submitted={len(batch_payloads)} AI_received={len(seen)} "
              f"AI_missing={len(batch_payloads)-len(seen)} "
              f"AI_unmatched_or_duplicate={unmatched_or_duplicate} "
              f"AI_outcomes={dict(sorted(ai_outcomes.items()))} "
              f"prep_failed={prep_failed} AI_result_or_DB_failed={db_failed}")
    if not batch_payloads:
        log_outcomes()
        return rejected_count
    db.rollback()
    _observe(metrics, "ai_submitted", (item["token"] for item in batch_payloads))
    ai_result = ai_client.analyze_batch(batch_payloads)
    if not ai_result or not ai_result.results:
        print("Gemini returned no results; candidates remain pending.")
        _observe(metrics, "ai_empty_response", (item["token"] for item in batch_payloads))
        log_outcomes()
        return rejected_count

    success_count = 0
    for res in ai_result.results:
        token = res.token
        _observe(metrics, "ai_returned", (token,))
        if token not in features_map or token in seen:
            unmatched_or_duplicate += 1
            continue
        seen.add(token)
        
        try:
            features = features_map[token]
            final_brand, final_model = normalize_ai_output(res.corrected_brand, res.corrected_model)
            
            if not res.is_valid_ad:
                features["status"] = "INVALID_AD"
            else:
                features["status"] = "QUARANTINE" if res.confidence_score < 0.85 else "PROCESSED_OK"
            
            features["is_valid_ad"] = 1 if res.is_valid_ad else 0
            features["is_system_guess_correct"]= 1 if res.is_system_guess_correct else 0 
            features["real_brand"] = final_brand
            features["real_model"] = final_model
            features["is_copy"] = 1 if res.is_copy else 0
            features["seller_type"] = res.seller_type
            features["technical_score"] = res.technical_score
            features["is_real_price"] = 1 if res.is_real_price else 0
            
            features["flag_clean"] = 1 if res.flag_clean else 0
            features["flag_accessories"] = 1 if res.flag_accessories else 0
            features["flag_new_consumables"] = 1 if res.flag_new_consumables else 0
            features["flag_first_owner"] = 1 if res.flag_first_owner else 0
            features["flag_white_doc"] = 1 if res.flag_white_doc else 0
            features["flag_full_docs"] = 1 if res.flag_full_docs else 0
            features["flag_incomplete_docs"] = 1 if res.flag_incomplete_docs else 0
            features["flag_insurance"] = 1 if res.flag_insurance else 0
            features["flag_accident"] = 1 if res.flag_accident else 0
            features["flag_engine_issue"] = 1 if res.flag_engine_issue else 0
            features["flag_installment"] = 1 if res.flag_installment else 0
            features["flag_swap"] = 1 if res.flag_swap else 0
            features["flag_urgent"] = 1 if res.flag_urgent else 0
            features["flag_service"] = 1 if res.flag_service else 0
            features["url"] = f"https://divar.ir/v/{token}"
            flag_new = 1 if res.flag_new else 0
            features["flag_new"] = flag_new
            features["mileage_bucket"]= get_mileage_bucket(features.get("mileage"), flag_new)
            
            # ساخت رکورد ORM
            processed_obj = ProcessedListing(
                token=token,
                **features            
            )
            
            db.merge(processed_obj) 
            
            # آپدیت وضعیت به پردازش شده (1)
            raw_db_obj = db.query(RawListing).filter(RawListing.token == token).first()
            raw_db_obj.is_processed = 1
            
            _commit_terminal(db, token, metrics)
            success_count += 1
            ai_outcomes[features["status"]] += 1
            
        except RecoveryCommitUnconfirmed:
            raise
        except Exception as e:
            db.rollback() # اگر ارور داد، فقط همین تراکنش لغو می‌شود
            print(f"❌ DB Save Error on token {token}: {e}")
            db_failed += 1
            _observe(metrics, "db_failed", (token,))
            try:
                failed_raw = db.query(RawListing).filter(RawListing.token == token).first()
                if failed_raw:
                    failed_raw.is_processed = -1 
                    db.commit()
            except:
                db.rollback()
        else:
            _observe(metrics, "ai_finalized", (token,))

    print(f"Batch finalized: AI={success_count} locally_rejected={rejected_count}")
    log_outcomes()
    return success_count + rejected_count

def _save_rejected(db, token, f, reason, *, metrics=None):
    obj = ProcessedListing(token=token, status=reason, is_valid_ad=0, **f)
    db.merge(obj)
    raw_obj = db.query(RawListing).filter(RawListing.token == token).first()
    raw_obj.is_processed = 1
    _commit_terminal(db, token, metrics)
    