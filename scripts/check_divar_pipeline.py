"""Read-only production verification; --gemini calls the API once without writes."""
import argparse
from collections import Counter
import json
import time

from sqlalchemy import text
from core.database import SessionLocal
from core.models import RawListing
from pipeline import extract_raw_cleaned_features, validate_pre_conditions


def audit_pending(gemini=False):
    db = SessionLocal()
    counts = Counter()
    missing = Counter()
    candidates = []
    try:
        db.execute(text("SET TRANSACTION READ ONLY"))
        for raw in db.query(RawListing).filter(RawListing.is_processed == 0).yield_per(100):
            counts["TOTAL"] += 1
            try:
                f = extract_raw_cleaned_features(raw.raw_json)
                for k, v in f.items():
                    if v is None or v == "" or (k == "price" and not v):
                        missing[k] += 1
                valid, reason = validate_pre_conditions(f)
                counts["VALID" if valid else reason] += 1
                if valid and len(candidates) < 30:
                    candidates.append((raw.token, f))
            except Exception as exc:
                counts["EXTRACTION_ERROR"] += 1
                print("Extraction error:", type(exc).__name__)
    finally:
        db.rollback()
        db.close()

    print("VALIDATION:", dict(counts))
    print("MISSING:", dict(missing))
    if gemini:
        if not candidates:
            raise SystemExit("No valid pending candidates; Gemini was not called.")
        from pipeline import AICritic
        from dictionary.classifier_manager import engine
        payload = []
        for token, f in candidates:
            brand, model = engine.rule_engine_guess(f["title"], f["description"], f["brand_model_raw"])
            payload.append(dict(token=token, title=f["title"], description=f["description"],
                                sys_brand=brand, sys_model=model, engine_volume=f["engine_volume"]))
        start = time.monotonic()
        result = AICritic().analyze_batch(payload)
        if not result:
            raise SystemExit("Gemini returned no result.")
        expected = {p["token"] for p in payload}
        actual = [r.token for r in result.results]
        for r in result.results:
            print(r.token, r.corrected_brand, r.corrected_model, r.is_valid_ad, r.confidence_score)
        print("Gemini seconds:", round(time.monotonic() - start, 2), "sent:", len(payload), "returned:", len(actual))
        if set(actual) != expected or len(actual) != len(expected):
            raise SystemExit("Gemini token coverage mismatch.")


def live_crawl():
    from pipeline import DivarEnterpriseCrawler
    crawler = DivarEnterpriseCrawler(db=None, target_pages=1)
    try:
        response = crawler.session.post(crawler.search_url, json={
            "city_ids": ["1"], "search_data": {"form_data": {"data": {
                "category": {"str": {"value": "motorcycles"}}}}},
        }, headers=crawler._get_headers(), timeout=15)
        response.raise_for_status()
        cards = [w["data"] for w in response.json().get("list_widgets", [])
                 if w.get("widget_type") == "POST_ROW"]
        print("Live cards:", len(cards))
        if not cards:
            raise SystemExit("No live cards returned.")
        for card in cards[:3]:
            token = card["token"]
            response = crawler.session.get(crawler.details_url.format(token=token),
                headers=crawler._get_headers("https://divar.ir/v/" + token), timeout=15)
            response.raise_for_status()
            f = extract_raw_cleaned_features(json.dumps(response.json(), ensure_ascii=False))
            print(token, f["price"], f["city"], f["district"], f["brand_model_raw"],
                  f["production_year"], f["mileage"], validate_pre_conditions(f))
            time.sleep(3)
    finally:
        crawler.session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemini", action="store_true")
    parser.add_argument("--live-crawl", action="store_true")
    args = parser.parse_args()
    if args.live_crawl:
        live_crawl()
    audit_pending(args.gemini)
