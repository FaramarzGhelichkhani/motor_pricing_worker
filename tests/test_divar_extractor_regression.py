"""Reduced fixtures from real Divar API captures, 2026-12-11."""
import json
import unittest
from pipeline._01_extractor import extract_raw_cleaned_features as extract
from pipeline._02_cleaner import validate_pre_conditions


def fixture(price="۲۸۵,۰۰۰,۰۰۰ تومان", seo_price="285000000", year="۱۴۰۱", mileage="۱۰,۰۰۰"):
    return {
        "share": {"title": "طرح‌آیروکس‌1401"}, "city": {"name": "تهران"},
        "seo": {
            "web_info": {"city_persian": "تهران", "district_persian": "تختی"},
            "post_seo_schema": {"model": "Yamaha Aerox 155", "description": "موتور طرح آیروکس",
                "productionDate": "0", "offers": {"price": seo_price, "priceCurrency": "IRR"},
                "mileageFromOdometer": {"value": "10000", "unitCode": "KMT"}},
        },
        "sections": [{"section_name": "LIST_DATA", "widgets": [
            {"widget_type": "GROUP_INFO_ROW", "data": {"items": [
                {"title": "کارکرد", "value": mileage}, {"title": "مدل (سال تولید)", "value": year}]}},
            {"widget_type": "UNEXPANDABLE_ROW", "data": {"title": "قیمت", "value": price}},
            {"widget_type": "UNEXPANDABLE_ROW", "data": {"title": "حجم موتور", "value": "۱۵۵ سی‌سی"}},
            {"widget_type": "UNEXPANDABLE_ROW", "data": {"title": "برند و مدل", "value": "یاماها ایروکس 155"}},
        ]}],
    }


class ExtractorTests(unittest.TestCase):
    def features(self, data):
        return extract(json.dumps(data, ensure_ascii=False))

    def test_new_captured_structure(self):
        f = self.features(fixture())
        self.assertEqual((f["price"], f["city"], f["district"], f["brand_model_raw"]),
                         (285000000, "تهران", "تختی", "Yamaha Aerox 155"))
        self.assertEqual((f["production_year"], f["mileage"], f["engine_volume"]), (1401, 10000, 155))
        self.assertTrue(validate_pre_conditions(f)[0])

    def test_legacy_fields(self):
        d = fixture()
        d["webengage"] = {"price": 300000000, "city": "old-city", "district": "old-district", "brand_model": "old-model"}
        f = self.features(d)
        self.assertEqual((f["price"], f["city"], f["district"], f["brand_model_raw"]),
                         (300000000, "old-city", "old-district", "old-model"))

    def test_display_price_over_conflicting_seo(self):
        self.assertEqual(self.features(fixture(seo_price="2850000000"))["price"], 285000000)

    def test_seo_fallback(self):
        d = fixture()
        d["sections"][0]["widgets"].pop(1)
        self.assertEqual(self.features(d)["price"], 285000000)

    def test_negotiable(self):
        self.assertEqual(self.features(fixture(price="توافقی"))["price"], 0)

    def test_low_price(self):
        self.assertEqual(validate_pre_conditions(self.features(fixture(price="۱,۰۰۰ تومان"))),
                         (False, "INVALID_PRICE_RANGE"))

    def test_old_year(self):
        self.assertEqual(validate_pre_conditions(self.features(fixture(year="۱۳۸۳"))),
                         (False, "INVALID_OLD_YEAR"))

    def test_zero_mileage(self):
        self.assertEqual(self.features(fixture(mileage="۰"))["mileage"], 0)

    def test_null_webengage_and_missing_seo(self):
        d = fixture()
        d["webengage"] = None
        del d["seo"]
        f = self.features(d)
        self.assertEqual((f["price"], f["city"], f["brand_model_raw"]),
                         (285000000, "تهران", "یاماها ایروکس 155"))

    def test_health_missing_fields_and_unchanged_features(self):
        d = fixture()
        del d["seo"]
        del d["city"]
        d["sections"][0]["widgets"] = []
        health = {}
        raw = json.dumps(d, ensure_ascii=False)
        self.assertEqual(extract(raw, health=health), extract(raw))
        self.assertEqual(set(health["missing"]),
                         {"price_source", "city", "brand_model_raw", "mileage", "production_year"})
        self.assertEqual(health["json_keys"], ["sections", "share"])

    def test_health_negotiable_and_missing_district_are_not_schema_warnings(self):
        d = fixture(price="توافقی", mileage="۰")
        del d["seo"]["web_info"]["district_persian"]
        health = {}
        f = extract(json.dumps(d, ensure_ascii=False), health=health)
        self.assertEqual((f["price"], f["mileage"], f["district"]), (0, 0, ""))
        self.assertEqual(health["missing"], [])
        self.assertEqual(validate_pre_conditions(f), (False, "INVALID_PRICE_RANGE"))

    def test_arabic_digits(self):
        self.assertEqual(self.features(fixture(price="\u200f٢٨٥٬٠٠٠٬٠٠٠ تومان"))["price"], 285000000)


if __name__ == "__main__":
    unittest.main()
