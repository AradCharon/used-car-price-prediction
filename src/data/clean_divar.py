from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
from load_data import load_divar, DIVAR_EXPECTED_COLUMNS
from standardize import (
    COLOR_MAP, TRANSMISSION_MAP, normalize_text, normalize_scalar,
    map_with_fallback, map_divar_body_status, to_iran_schema,
)

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim" / "divar"
BAMA_INTERIM = ROOT / "data" / "interim" / "bama"
OUTPUT = ROOT / "outputs" / "divar"
INTERIM.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

REFERENCE_YEAR = 2026
JALALI_OFFSET = 621
JALALI_MAX_YEAR = 1500
GREGORIAN_MIN_YEAR = 1900
MIN_VALID_YEAR = 1950
MILEAGE_CENSORING_VALUE = 500000
ZERO_KM_MAX_AGE = 3
MAX_KM_PER_YEAR = 150000
MIN_PLAUSIBLE_PRICE_TOMAN = 20000000
MIN_PLACEHOLDER_DIGITS = 6
ENGINE_CC_PATTERN = re.compile(r"(\d{3,4})\s*cc")
MIN_ENGINE_LITER = 0.6
MAX_ENGINE_LITER = 8.5
OUTLIER_Z_THRESHOLD = 4.0
OUTLIER_MIN_GROUP = 15
OUTLIER_MIN_SCALE = 0.08
CENSORED_YEAR_PATTERN = "قبل از"
COMMA_PATTERN = re.compile(r"[،,\-/()]")
VALID_GEARBOX = {normalize_scalar(key) for key in TRANSMISSION_MAP}
MISALIGNED_BODY_PATTERN = re.compile(normalize_scalar("ماه|تومان|اتوماتیک|دنده|نقدی|قسطی|توافقی|غیرقابل|سالم$"))

SELLING_METHOD_MAP = {
    "نقدی": "Cash",
    "نقدی و قسطی": "Cash and Installment",
    "قسطی": "Installment",
    "توافقی": "Negotiable",
    "غیرقابل نمایش": "Hidden",
    "نقدی، قابل معاوضه": "Cash",
}
FUEL_MAP = {
    "بنزینی": "Petrol",
    "دوگانه سوز شرکتی": "Dual Fuel (Factory)",
    "دوگانه سوز دستی": "Dual Fuel (Aftermarket)",
    "گازوئیل": "Diesel",
}
ENGINE_CONDITION_MAP = {
    "سالم": "Healthy",
    "سالم و پلمپ": "Healthy",
    "نیاز به تعمیر": "Needs Repair",
    "تعویض شده": "Replaced",
}
CHASSIS_MAP = {
    "سالم و پلمپ": "Intact",
    "سالم و بی خط و خش": "Intact",
    "ضربه خورده": "Damaged",
    "رنگ شده": "Painted",
}
BRAND_ALIASES = {
    "بی ام و": "BMW",
    "ب ام و": "BMW",
    "مرسدس بنز": "Mercedes-Benz",
    "سانگ یانگ": "SsangYong",
    "سایپا": "Saipa",
    "آریو": "Ario",
    "ایران خودرو": "Iran Khodro",
    "ریچ": "Rich",
    "tiba": "Tiba",
    "پراید": "Pride",
    "ام جی": "MG",
}

TEXT_COLUMNS = [
    "city", "model_year", "color", "mileage", "brand", "body_condition",
    "engine_condition", "chassis_condition", "third_party_insurance",
    "gearbox", "selling_method", "location", "title", "fuel_type",
    "front_chassis", "rear_chassis",
]

def count_values(series):
    return {str(key): int(value) for key, value in series.value_counts(dropna=False).items()}

def load_brand_map():
    path = BAMA_INTERIM / "bama_brand_map.csv"
    if not path.exists():
        raise FileNotFoundError(
            "data/interim/bama/bama_brand_map.csv is missing. Run src/data/clean_bama.py first."
        )
    brand_map = pd.read_csv(path)
    brand_map["brand"] = brand_map["brand"].map(normalize_scalar).str.lower()
    mapping = dict(zip(brand_map["brand"], brand_map["brand_en"]))
    for alias, english in BRAND_ALIASES.items():
        mapping.setdefault(normalize_scalar(alias).lower(), english)
    return mapping

def canonical_brand_names(brand_to_english):
    names = {}
    for persian, english in brand_to_english.items():
        names.setdefault(english, persian)
    return names

def match_brands(texts, brand_to_english):
    brands = sorted(brand_to_english, key=lambda item: (-len(item.split()), -len(item)))
    cleaned = {}
    for text in texts.dropna().unique():
        padded = " " + COMMA_PATTERN.sub(" ", text.lower()).replace("  ", " ") + " "
        padded = re.sub(r"\s+", " ", padded)
        found, remainder = pd.NA, pd.NA
        for brand in brands:
            token = f" {brand} "
            if token in padded:
                found = brand
                remainder = re.sub(r"\s+", " ", padded.replace(token, " ", 1)).strip()
                break
        cleaned[text] = (found, remainder)
    brand = texts.map(lambda value: cleaned[value][0] if value in cleaned else pd.NA)
    model = texts.map(lambda value: cleaned[value][1] if value in cleaned else pd.NA)
    return brand.astype("string"), model.astype("string")

def parse_numeric(series):
    text = normalize_text(series).str.replace("٬", "", regex=False).str.replace(",", "", regex=False)
    return pd.to_numeric(text, errors="coerce")

def convert_year(data, listing_year):
    text = data["model_year"]
    censored = text.str.contains(normalize_scalar(CENSORED_YEAR_PATTERN), na=False)
    year = pd.to_numeric(text.where(~censored), errors="coerce")
    calendar = pd.Series(pd.NA, index=data.index, dtype="object")
    calendar[year < JALALI_MAX_YEAR] = "jalali"
    calendar[year >= GREGORIAN_MIN_YEAR] = "gregorian"
    gregorian = pd.Series(
        np.where(calendar == "jalali", year + JALALI_OFFSET, np.where(calendar == "gregorian", year, np.nan)),
        index=data.index, dtype=float,
    )
    invalid = gregorian.notna() & ((gregorian < MIN_VALID_YEAR) | (gregorian > REFERENCE_YEAR))
    gregorian[invalid] = np.nan
    data["year_censored_old"] = censored
    data["year_calendar"] = calendar
    data["year_gregorian"] = gregorian
    data["year_jalali"] = gregorian - JALALI_OFFSET
    data["vehicle_age"] = REFERENCE_YEAR - gregorian
    data["age_at_listing"] = (listing_year - gregorian).clip(lower=0)
    return data, int(invalid.sum())

def flag_price_outliers(data):
    eligible = data["price_toman"].notna() & ~data["price_below_floor"]
    log_price = np.log10(data["price_toman"].where(eligible))
    key = (
        data["brand_en"].astype("string").fillna("") + "|" + data["scrape_wave"].astype("string")
        + "|" + data["year_gregorian"].astype("string").fillna("")
    )
    grouped = log_price.groupby(key)
    group_median = grouped.transform("median")
    group_count = grouped.transform("count")
    group_mad = log_price.sub(group_median).abs().groupby(key).transform("median")
    wave_key = data["scrape_wave"].astype("string")
    wave_median = log_price.groupby(wave_key).transform("median")
    wave_mad = log_price.sub(wave_median).abs().groupby(wave_key).transform("median")
    use_group = group_count >= OUTLIER_MIN_GROUP
    center = group_median.where(use_group, wave_median)
    mad = group_mad.where(use_group, wave_mad)
    scale = np.maximum(1.4826 * mad, OUTLIER_MIN_SCALE)
    robust_z = (log_price - center) / scale
    data["price_robust_z"] = robust_z
    data["is_price_outlier"] = (robust_z.abs() > OUTLIER_Z_THRESHOLD).fillna(False)
    return data

def build_exclusion_reason(data):
    reason = pd.Series("", index=data.index, dtype="object")
    conditions = [
        ("year_missing_or_censored", data["year_gregorian"].isna()),
        ("price_below_floor", data["price_below_floor"]),
        ("price_placeholder", data["price_placeholder"]),
        ("installment_only_price", data["price_type"] == "Installment"),
        ("negotiable_or_hidden_price", data["price_type"].isin(["Negotiable", "Hidden"])),
        ("missing_price", data["price_toman"].isna() & ~data["price_placeholder"] & ~data["price_below_floor"]),
        ("unknown_brand", data["brand_en"].isna()),
        ("misaligned_columns", data["misaligned"]),
    ]
    for label, mask in conditions:
        reason[mask] = label
    return reason

def clean_data(df, brand_to_english=None):
    data = df.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]
    brand_to_english = load_brand_map() if brand_to_english is None else brand_to_english

    rows_before = int(len(data))
    exact_duplicates = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()

    id_duplicate = data["id"].notna() & data["id"].duplicated(keep="first")
    id_duplicates = int(id_duplicate.sum())
    data = data.loc[~id_duplicate].copy()

    for column in TEXT_COLUMNS:
        data[column] = normalize_text(data[column])
    data["price"] = pd.to_numeric(data["price"], errors="coerce")
    data["listing_date"] = pd.to_datetime(data["time"], errors="coerce")
    data["scrape_wave"] = np.where(data["id"].isna(), "wave_2022", "wave_2024")
    listing_year = data["listing_date"].dt.year.fillna(data["listing_date"].dt.year.median())

    gearbox_valid = data["gearbox"].isna() | data["gearbox"].isin(VALID_GEARBOX)
    body_misaligned = data["body_condition"].str.contains(MISALIGNED_BODY_PATTERN, na=False) | data["brand"].eq(normalize_scalar("سالم"))
    data["misaligned"] = ~gearbox_valid | body_misaligned
    misaligned_count = int(data["misaligned"].sum())

    content_columns = [column for column in data.columns if column not in ("id", "title", "time", "listing_date")]
    content_duplicate = data.duplicated(subset=content_columns, keep="first")
    duplicate_rows = data.loc[data.duplicated(subset=content_columns, keep=False)].sort_values(content_columns).copy()
    content_duplicates = int(content_duplicate.sum())
    data = data.loc[~content_duplicate].copy()

    brand_fa, model_name = match_brands(data["brand"], brand_to_english)
    data["brand_text"] = data["brand"]
    data["brand_en"] = brand_fa.map(brand_to_english).astype("string")
    canonical = canonical_brand_names(brand_to_english)
    data["brand"] = data["brand_en"].map(canonical).astype("string")
    data["model"] = model_name
    cc_match = data["brand_text"].str.lower().str.extract(ENGINE_CC_PATTERN)[0]
    engine = (pd.to_numeric(cc_match, errors="coerce") / 1000).round(1)
    data["engine_liter"] = engine.where(engine.between(MIN_ENGINE_LITER, MAX_ENGINE_LITER))

    data, invalid_year_count = convert_year(data, listing_year)

    original_price = data["price"]
    digits = original_price.dropna().astype("int64").astype(str)
    placeholder = pd.Series(False, index=data.index)
    placeholder.loc[digits.index] = digits.map(lambda value: len(value) >= MIN_PLACEHOLDER_DIGITS and len(set(value)) == 1)
    data["price_placeholder"] = placeholder
    non_positive_price = int((original_price <= 0).sum())
    price = original_price.where(original_price > 0).where(~placeholder)
    data["price_type"] = map_with_fallback(data["selling_method"], SELLING_METHOD_MAP).where(
        data["selling_method"].isin([normalize_scalar(key) for key in SELLING_METHOD_MAP]), "Unspecified"
    ).astype("string")
    data.loc[data["price_type"].isin(["Negotiable", "Hidden"]), "price"] = np.nan
    price = price.where(~data["price_type"].isin(["Negotiable", "Hidden"]))
    data["price_below_floor"] = price.notna() & (price < MIN_PLAUSIBLE_PRICE_TOMAN)
    price_below_floor_count = int(data["price_below_floor"].sum())
    data["price_toman"] = price.where(~data["price_below_floor"])

    mileage = parse_numeric(data["mileage"])
    data["mileage_censored"] = mileage == MILEAGE_CENSORING_VALUE
    km_per_year_raw = mileage / data["age_at_listing"].clip(lower=1)
    too_intense = (km_per_year_raw > MAX_KM_PER_YEAR) & ~data["mileage_censored"]
    zero_suspect = (mileage == 0) & (data["age_at_listing"] > ZERO_KM_MAX_AGE)
    data["mileage_implausible"] = too_intense
    data["mileage_zero_suspect"] = zero_suspect
    data["mileage_km"] = mileage.where(~(too_intense | zero_suspect))
    data["km_per_year"] = data["mileage_km"] / data["age_at_listing"].clip(lower=1)

    data["body_color"] = map_with_fallback(data["color"], COLOR_MAP).astype("string")
    data["transmission"] = map_with_fallback(data["gearbox"].where(data["gearbox"].isin(VALID_GEARBOX)), TRANSMISSION_MAP).astype("string")
    clean_body = data["body_condition"].where(~body_misaligned)
    data["body_status"], data["body_damage_level"] = map_divar_body_status(clean_body)
    data["engine_condition_en"] = map_with_fallback(data["engine_condition"], ENGINE_CONDITION_MAP).where(
        data["engine_condition"].isin([normalize_scalar(key) for key in ENGINE_CONDITION_MAP])).astype("string")
    for source, target in [("chassis_condition", "chassis_condition_en"), ("front_chassis", "front_chassis_en"), ("rear_chassis", "rear_chassis_en")]:
        data[target] = map_with_fallback(data[source], CHASSIS_MAP).where(
            data[source].isin([normalize_scalar(key) for key in CHASSIS_MAP])).astype("string")
    data["fuel_type"] = map_with_fallback(data["fuel_type"], FUEL_MAP).where(
        data["fuel_type"].isin([normalize_scalar(key) for key in FUEL_MAP])).astype("string")
    insurance = data["third_party_insurance"].str.extract(r"^(\d+)")[0]
    data["insurance_months"] = pd.to_numeric(insurance, errors="coerce")

    data["city_slug"] = data["city"].astype("string").str.strip().str.lower()
    city_names = data.groupby("city_slug")["location"].agg(lambda values: values.mode().iloc[0] if not values.mode().empty else pd.NA)
    data["is_tehran"] = data["city_slug"] == "tehran"
    data["district"] = data["location"].where(data["is_tehran"])
    data["city"] = data["city_slug"].map(city_names).where(~data["is_tehran"], normalize_scalar("تهران"))
    data["city"] = data["city"].astype("string").str.strip()
    data["listing_url"] = pd.NA
    data["listing_id"] = data["id"]

    data = flag_price_outliers(data)
    data["exclusion_reason"] = build_exclusion_reason(data)
    data["is_modeling_eligible"] = data["exclusion_reason"] == ""
    data = data.reset_index(drop=True)

    unmapped = {
        "body_color": sorted(set(data["body_color"].dropna()) - set(COLOR_MAP.values())),
        "body_status_unmapped_rows": int((data["body_status"].isna() & data["body_condition"].notna() & ~data["misaligned"]).sum()),
        "brand_unmatched_share_pct": round(float(data["brand"].isna().mean() * 100), 2),
    }
    report = {
        "rows_before_cleaning": rows_before,
        "exact_duplicates_removed": exact_duplicates,
        "id_duplicates_removed": id_duplicates,
        "content_duplicates_removed": content_duplicates,
        "content_duplicate_definition": "identical on every column except id, title and time",
        "duplicate_rows_saved": int(len(duplicate_rows)),
        "rows_after_cleaning": int(len(data)),
        "scrape_wave_counts": count_values(data["scrape_wave"]),
        "misaligned_rows_flagged": misaligned_count,
        "year_calendar_counts": count_values(data["year_calendar"]),
        "year_censored_before_1366": int(data["year_censored_old"].sum()),
        "year_invalid_after_conversion": invalid_year_count,
        "price_non_positive_values": non_positive_price,
        "price_placeholder_values": int(data["price_placeholder"].sum()),
        "price_floor_toman": MIN_PLAUSIBLE_PRICE_TOMAN,
        "price_below_floor_set_to_missing": price_below_floor_count,
        "price_type_counts": count_values(data["price_type"]),
        "price_outliers_flagged": int(data["is_price_outlier"].sum()),
        "mileage_censored_at_500000": int(data["mileage_censored"].sum()),
        "mileage_per_year_set_to_missing": int(too_intense.sum()),
        "mileage_zero_suspect_set_to_missing": int(zero_suspect.sum()),
        "engine_liter_parsed_from_title": int(data["engine_liter"].notna().sum()),
        "unmapped_categories": unmapped,
        "exclusion_reason_counts": count_values(data["exclusion_reason"].replace("", "eligible")),
        "rows_modeling_eligible": int(data["is_modeling_eligible"].sum()),
    }
    return data, duplicate_rows, report

def build_standardized(cleaned):
    eligible = cleaned.loc[cleaned["is_modeling_eligible"]].copy()
    return to_iran_schema(eligible, "divar").reset_index(drop=True)

def build_outlier_report(cleaned):
    rows = []
    for column in ["price_toman", "mileage_km", "vehicle_age", "km_per_year"]:
        values = pd.to_numeric(cleaned.loc[cleaned["is_modeling_eligible"], column], errors="coerce").dropna()
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        rows.append({"feature": column, "lower_bound": lower, "upper_bound": upper,
                     "outlier_count": count, "outlier_percentage": round(count / len(values) * 100, 2)})
    return pd.DataFrame(rows)

def main():
    raw, source_path = load_divar()
    cleaned, duplicate_rows, report = clean_data(raw)
    standardized = build_standardized(cleaned)
    excluded = cleaned.loc[~cleaned["is_modeling_eligible"]].copy()

    cleaned.to_csv(INTERIM / "divar_cleaned.csv.gz", index=False)
    standardized.to_csv(INTERIM / "divar_standardized.csv.gz", index=False)
    excluded.to_csv(INTERIM / "divar_excluded_listings.csv.gz", index=False)
    duplicate_rows.to_csv(OUTPUT / "duplicate_rows.csv.gz", index=False)
    build_outlier_report(cleaned).to_csv(OUTPUT / "outlier_report.csv", index=False)
    (OUTPUT / "cleaning_report.json").write_text(
        json.dumps({"source_file": str(source_path), **report}, indent=4, ensure_ascii=False, default=str),
        encoding="utf-8"
    )
    print(json.dumps(report, indent=4, ensure_ascii=False, default=str))
    print(f"standardized shape: {standardized.shape}")

if __name__ == "__main__":
    main()
