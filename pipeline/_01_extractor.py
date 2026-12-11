import json
import re
from pipeline._02_cleaner import clean_engine_volume, clean_year, extract_last_update


def _number(value, unit=None):
    """Parse a nonnegative integer, not a range or installment expression."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if not isinstance(value, str):
        return None
    value = value.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
    value = re.sub(r"[\u200e\u200f\u061c]", "", value).strip()
    if unit and value.endswith(unit):
        value = value[:-len(unit)].strip()
    if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:[,٬][0-9]{3})+)", value):
        return None
    return int(value.replace(",", "").replace("٬", ""))


def extract_raw_cleaned_features(json_data, *, health=None):
    """Extract features; optional diagnostics never become database fields."""
    if health is not None:
        health.clear()
    json_data = json.loads(json_data)
    if health is not None:
        health["json_keys"] = sorted(json_data)[:30] if isinstance(json_data, dict) else []
        health["json_type"] = type(json_data).__name__
    we = json_data.get("webengage") or {}
    seo = json_data.get("seo") or {}
    schema = seo.get("post_seo_schema") or {}
    info = seo.get("web_info") or {}
    schema_info = schema.get("web_info") or {}
    city = json_data.get("city") or {}
    raw_dict = {
        "price": _number(we.get("price")) or 0,
        "city": we.get("city") or info.get("city_persian") or schema_info.get("city_persian") or city.get("name") or "",
        "district": we.get("district") or info.get("district_persian") or schema_info.get("district_persian") or "",
        "brand_model_raw": we.get("brand_model") or schema.get("model") or "",
        "title": json_data.get("share", {}).get("title", ""),
        "description": "",
        "publish_date_raw": ""
    }
    
    last_desc_title = None
    
    def process_w(w, s_name):
        nonlocal last_desc_title
        w_t = w.get("widget_type")
        d = w.get("data", {})

        if s_name == "TITLE" and w_t == "EXPANDABLE_SECTION":
            for inner in d.get("widget_list", []):
                if inner.get("widget_type") == "DESCRIPTION_ROW":
                    raw_dict["publish_date_raw"] = inner.get("data", {}).get("text", "")
        elif s_name == "DESCRIPTION" and w_t == "DESCRIPTION_ROW" and d.get("is_primary"):
            raw_dict["description"] = d.get("text", "")
        elif s_name == "LIST_DATA":
            if w_t == "GROUP_INFO_ROW":
                for item in d.get("items", []):
                    raw_dict[item.get("title", "")] = item.get("value", "")
            elif w_t == "UNEXPANDABLE_ROW":
                raw_dict[d.get("title", "")] = d.get("value", "")
                if d.get("title") == "برند و مدل" and not raw_dict["brand_model_raw"]:
                    log = (w.get("action_log") or {}).get("server_side_info") or {}
                    brand = (log.get("info") or {}).get("jli") or {}
                    values = (brand.get("brand_model") or {}).get("value") or []
                    raw_dict["brand_model_raw"] = (
                        values[0] if isinstance(values, list) and values
                        else d.get("value", "")
                    )
            elif w_t == "DESCRIPTION_ROW":
                last_desc_title = d.get("text", "")
            elif w_t == "WRAPPER_ROW" and last_desc_title:
                chips = [chip.get("text", "") for chip in d.get("chip_list", {}).get("chips", [])]
                raw_dict[last_desc_title] = " | ".join(chips)
                last_desc_title = None
            elif w_t == "SELECTOR_ROW":
                modal = d.get("action", {}).get("payload", {}).get("modal_page", {})
                if modal:
                    for modal_w in modal.get("widget_list", []): process_w(modal_w, "LIST_DATA")

    for section in json_data.get("sections", []):
        for widget in section.get("widgets", []):
            process_w(widget, section.get("section_name"))

    # The captured SEO prices are numerically in toman despite the IRR label.
    # Prefer displayed price and never turn an explicit negotiable price into a number.
    if not raw_dict["price"]:
        if "قیمت" in raw_dict:
            raw_dict["price"] = _number(raw_dict["قیمت"], unit="تومان") or 0
        else:
            raw_dict["price"] = _number((schema.get("offers") or {}).get("price")) or 0

    mileage = _number(raw_dict.get("کارکرد"), unit="کیلومتر")
    if mileage is None:
        odometer = schema.get("mileageFromOdometer") or {}
        if odometer.get("unitCode") == "KMT":
            # A schema-only zero can be a placeholder.
            mileage = _number(odometer.get("value")) or None

    if health is not None:
        # Distinguish an absent price source from an explicit negotiable/zero price.
        def present(value):
            return value is not None and (not isinstance(value, str) or bool(value.strip()))

        offers = schema.get("offers")
        price_source = any(present(value) for value in (
            we.get("price"), raw_dict.get("قیمت"),
            offers.get("price") if isinstance(offers, dict) else None
        ))
        missing = []
        if not price_source:
            missing.append("price_source")
        if not present(raw_dict["city"]):
            missing.append("city")
        if not present(raw_dict["brand_model_raw"]):
            missing.append("brand_model_raw")
        if mileage is None:
            missing.append("mileage")
        if not present(raw_dict["title"]):
            missing.append("title")
        if clean_year(raw_dict.get("مدل (سال تولید)")) is None:
            missing.append("production_year")
        health["missing"] = missing

    return {
        "title": raw_dict["title"],
        "description": raw_dict["description"] or schema.get("description") or "",
        "city": raw_dict["city"],
        "district": raw_dict["district"],
        "brand_model_raw": raw_dict["brand_model_raw"],
        "publish_date": extract_last_update(raw_dict.get("publish_date_raw")),
        "price": raw_dict["price"],
        
        "mileage": mileage,
        "production_year": clean_year(raw_dict.get("مدل (سال تولید)")),
        "engine_volume": clean_engine_volume(raw_dict.get("حجم موتور")),
        
        "color": raw_dict.get("رنگ", ""),
        "clutch_type": raw_dict.get("نوع کلاچ", ""),
        "brake_type": raw_dict.get("نوع ترمز", ""),
        "start_type": raw_dict.get("نوع استارت", ""),
        "engine_condition": raw_dict.get("وضعیت فنی موتور", ""),
        "body_condition": raw_dict.get("وضعیت بدنه", ""),
        "document_status": raw_dict.get("وضعیت سند و مدارک", "")
    }
