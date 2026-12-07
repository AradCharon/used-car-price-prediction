from pathlib import Path
import json
import numpy as np
import pandas as pd
from load_data import load_bama, BAMA_EXPECTED_COLUMNS
from standardize import (
    COLOR_MAP, PRICE_TYPE_MAP, TRANSMISSION_MAP, BODY_STATUS_MAP,
    normalize_text, normalize_scalar, map_with_fallback, map_body_status,
    to_iran_schema,
)

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim" / "bama"
OUTPUT = ROOT / "outputs" / "bama"
INTERIM.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

TEXT_COLUMNS = [
    "brand", "model", "city", "transmission",
    "body_color", "inside_color", "body_status",
]
NUMERIC_COLUMNS = ["year", "mileage_km", "price", "engine_liter"]

REFERENCE_DATE = pd.Timestamp("2026-12-31")
REFERENCE_YEAR = REFERENCE_DATE.year
JALALI_OFFSET = 621
JALALI_MAX_YEAR = 1500
GREGORIAN_MIN_YEAR = 1900
MIN_VALID_YEAR = 1950
MAX_MILEAGE_KM = 1000000
MAX_KM_PER_YEAR = 150000
ZERO_KM_MAX_AGE = 3
MIN_PLAUSIBLE_PRICE_TOMAN = 100000000
ENGINE_CC_THRESHOLD = 10
MIN_ENGINE_LITER = 0.6
MAX_ENGINE_LITER = 8.5
OUTLIER_Z_THRESHOLD = 4.0
OUTLIER_MIN_GROUP = 15
OUTLIER_MIN_SCALE = 0.08
VOUCHER_KINDS = {
    "حواله": "purchase_order",
    "پیش فروش": "presale",
}
BRAND_SLUG_OVERRIDES = {
    "mercedesbenz": "Mercedes-Benz", "landrover": "Land Rover",
    "alfaromeo": "Alfa Romeo", "greatwall": "Great Wall",
    "lynkandco": "Lynk & Co", "ssangyong": "SsangYong",
    "tigardmotor": "Tigard Motor", "gacgonow": "GAC Gonow",
    "maxmotor": "Max Motor", "baic": "BAIC", "amg": "AMG",
}

def brand_from_slug(token):
    if pd.isna(token):
        return pd.NA
    token = str(token).lower()
    if token in BRAND_SLUG_OVERRIDES:
        return BRAND_SLUG_OVERRIDES[token]
    if len(token) <= 3:
        return token.upper()
    return token.title()

def parse_link(data):
    parts = data["link"].astype("string").str.extract(r"detail-([a-z0-9]+)-(.+)$")
    data["listing_id"] = parts[0]
    data["brand_en"] = parts[1].str.split("-").str[0].map(brand_from_slug)
    return data

def split_model(data):
    kind = pd.Series("car", index=data.index, dtype="object")
    for prefix, label in VOUCHER_KINDS.items():
        kind[data["model"].str.startswith(normalize_scalar(prefix), na=False)] = label
    data["listing_kind"] = kind

    parts = data["model"].str.split("،", n=1, expand=True)
    tail = parts[1] if parts.shape[1] > 1 else parts[0]
    tail = tail.fillna(parts[0]).str.strip()
    data["is_imported"] = tail.str.contains(normalize_scalar("(وارداتی)"), regex=False, na=False)
    tail = tail.str.replace(normalize_scalar("(وارداتی)"), "", regex=False)
    data["model_name"] = tail.str.replace(r"\s+", " ", regex=True).str.strip()
    return data

def convert_year(data):
    year = data["year"]
    calendar = pd.Series(pd.NA, index=data.index, dtype="object")
    calendar[year < JALALI_MAX_YEAR] = "jalali"
    calendar[year >= GREGORIAN_MIN_YEAR] = "gregorian"
    gregorian = np.where(calendar == "jalali", year + JALALI_OFFSET, np.where(calendar == "gregorian", year, np.nan))
    gregorian = pd.Series(gregorian, index=data.index, dtype=float)
    invalid = gregorian.notna() & ((gregorian < MIN_VALID_YEAR) | (gregorian > REFERENCE_YEAR))
    gregorian[invalid] = np.nan
    data["year_calendar"] = calendar
    data["year_gregorian"] = gregorian
    data["year_jalali"] = gregorian - JALALI_OFFSET
    data["vehicle_age"] = REFERENCE_YEAR - gregorian
    return data, int(invalid.sum()), int(year.isna().sum() + (calendar.isna() & year.notna()).sum())

def flag_price_outliers(data):
    eligible = (
        (data["listing_kind"] == "car")
        & (data["price_type"] == "Cash")
        & data["price_toman"].notna()
        & ~data["price_below_floor"]
    )
    log_price = np.log10(data["price_toman"].where(eligible))
    key = data["brand"].astype("string").fillna("") + "|" + data["model_name"].astype("string").fillna("")
    grouped = log_price.groupby(key)
    group_median = grouped.transform("median")
    group_count = grouped.transform("count")
    group_mad = log_price.sub(group_median).abs().groupby(key).transform("median")
    global_median = log_price.median()
    global_mad = (log_price - global_median).abs().median()

    use_group = group_count >= OUTLIER_MIN_GROUP
    center = group_median.where(use_group, global_median)
    mad = group_mad.where(use_group, global_mad)
    scale = np.maximum(1.4826 * mad, OUTLIER_MIN_SCALE)
    robust_z = (log_price - center) / scale
    data["price_robust_z"] = robust_z
    data["is_price_outlier"] = (robust_z.abs() > OUTLIER_Z_THRESHOLD).fillna(False)
    return data

def build_exclusion_reason(data):
    conditions = [
        ("implausible_price", data["price_below_floor"]),
        ("installment_price", data["price_type"] == "Installment"),
        ("negotiable_price", data["price_type"] == "Negotiable"),
        ("voucher_or_presale", data["listing_kind"] != "car"),
        ("invalid_year", data["year_gregorian"].isna()),
        ("missing_price", data["price_toman"].isna()),
    ]
    reason = pd.Series("", index=data.index, dtype="object")
    for label, mask in conditions:
        mask = mask.fillna(False).astype(bool)
        current = reason.loc[mask]
        reason.loc[mask] = current.where(current.eq(""), current + "|") + label
    return reason


def count_exclusion_reasons(series):
    counts = {}
    for value in series.fillna(""):
        if not value:
            counts["eligible"] = counts.get("eligible", 0) + 1
            continue
        for reason in str(value).split("|"):
            counts[reason] = counts.get(reason, 0) + 1
    return counts

def clean_data(df):
    data = df.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]

    for column in TEXT_COLUMNS:
        data[column] = normalize_text(data[column])
    data["link"] = data["link"].astype("string").str.strip()
    data["price_type"] = data["price_type"].astype("string").str.strip().str.lower()
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    rows_before = int(len(data))

    link_duplicates = int(data.duplicated(subset=["link"]).sum())
    data = data.drop_duplicates(subset=["link"], keep="first").copy()

    content_subset = [column for column in data.columns if column != "link"]
    duplicate_mask = data.duplicated(subset=content_subset, keep="first")
    duplicate_rows = data.loc[data.duplicated(subset=content_subset, keep=False)].sort_values(content_subset).copy()
    content_duplicates = int(duplicate_mask.sum())
    data = data.loc[~duplicate_mask].copy()

    data = parse_link(data)
    data = split_model(data)
    data, invalid_year_count, unparsed_year_count = convert_year(data)

    original_price = data["price"].copy()
    data["price_type"] = map_with_fallback(data["price_type"], PRICE_TYPE_MAP)
    non_positive_price = int((original_price <= 0).sum())
    data["price_toman"] = original_price.where(original_price > 0)
    data.loc[data["price_type"] == "Negotiable", "price_toman"] = np.nan
    data["price_below_floor"] = (
        data["price_toman"].notna()
        & (data["price_toman"] < MIN_PLAUSIBLE_PRICE_TOMAN)
        & (data["listing_kind"] == "car")
    )
    price_below_floor_count = int(data["price_below_floor"].sum())
    data.loc[data["price_below_floor"], "price_toman"] = np.nan

    mileage = data["mileage_km"]
    negative_mileage = int((mileage < 0).sum())
    km_per_year_raw = mileage / data["vehicle_age"].clip(lower=1)
    too_intense = km_per_year_raw > MAX_KM_PER_YEAR
    implausible_mileage = (mileage > MAX_MILEAGE_KM) | (mileage < 0) | too_intense
    zero_suspect = (mileage == 0) & (data["vehicle_age"] > ZERO_KM_MAX_AGE)
    data["mileage_implausible"] = implausible_mileage
    data["mileage_zero_suspect"] = zero_suspect
    data.loc[implausible_mileage | zero_suspect, "mileage_km"] = np.nan
    data["km_per_year"] = data["mileage_km"] / data["vehicle_age"].clip(lower=1)

    engine = data["engine_liter"]
    converted_from_cc = engine > ENGINE_CC_THRESHOLD
    engine = engine.where(~converted_from_cc, (engine / 1000).round(1))
    invalid_engine = engine.notna() & ((engine < MIN_ENGINE_LITER) | (engine > MAX_ENGINE_LITER))
    engine = engine.where(~invalid_engine)
    data["engine_converted_from_cc"] = converted_from_cc
    data["engine_liter"] = engine

    for column in ["body_color", "inside_color"]:
        data[column] = data[column].replace("-", pd.NA)
        data[column] = map_with_fallback(data[column], COLOR_MAP).astype("string")
    data["transmission"] = map_with_fallback(data["transmission"], TRANSMISSION_MAP).astype("string")
    data["body_status_raw"] = data["body_status"]
    data["body_status"], data["body_damage_level"] = map_body_status(data["body_status"])

    location = data["city"].str.split("/", n=1, expand=True)
    data["city"] = location[0].str.strip()
    data["district"] = location[1].str.strip() if location.shape[1] > 1 else pd.NA
    data["is_tehran"] = data["city"] == normalize_scalar("تهران")

    data = flag_price_outliers(data)
    data["exclusion_reason"] = build_exclusion_reason(data)
    data["is_modeling_eligible"] = data["exclusion_reason"] == ""

    data["brand_en"] = data["brand_en"].astype("string")
    data = data.reset_index(drop=True)

    unmapped = {
        "body_color": sorted(set(data["body_color"].dropna()) - set(COLOR_MAP.values())),
        "inside_color": sorted(set(data["inside_color"].dropna()) - set(COLOR_MAP.values())),
        "transmission": sorted(set(data["transmission"].dropna()) - set(TRANSMISSION_MAP.values())),
        "body_status_unmapped_rows": int(data["body_status"].isna().sum()),
    }

    report = {
        "rows_before_cleaning": rows_before,
        "link_duplicates_removed": link_duplicates,
        "content_duplicates_removed": content_duplicates,
        "content_duplicate_definition": "identical on every column except link",
        "duplicate_rows_saved": int(len(duplicate_rows)),
        "rows_after_cleaning": int(len(data)),
        "year_calendar_counts": data["year_calendar"].value_counts(dropna=False).to_dict(),
        "year_invalid_after_conversion": invalid_year_count,
        "year_unparsed": unparsed_year_count,
        "listing_kind_counts": data["listing_kind"].value_counts().to_dict(),
        "price_type_counts": data["price_type"].value_counts().to_dict(),
        "price_non_positive_values": non_positive_price,
        "price_unit_assumption": "toman",
        "price_floor_toman": MIN_PLAUSIBLE_PRICE_TOMAN,
        "price_below_floor_set_to_missing": price_below_floor_count,
        "price_outliers_flagged": int(data["is_price_outlier"].sum()),
        "mileage_negative": negative_mileage,
        "mileage_above_limit_set_to_missing": int((mileage > MAX_MILEAGE_KM).sum()),
        "mileage_per_year_rule": f"mileage_km / max(vehicle_age, 1) > {MAX_KM_PER_YEAR}",
        "mileage_per_year_set_to_missing": int((too_intense & ~(mileage > MAX_MILEAGE_KM)).sum()),
        "mileage_zero_suspect_set_to_missing": int(zero_suspect.sum()),
        "mileage_zero_kept_for_new_cars": int(((data["mileage_km"] == 0)).sum()),
        "engine_converted_from_cc": int(converted_from_cc.sum()),
        "engine_invalid_set_to_missing": int(invalid_engine.sum()),
        "engine_missing_after_cleaning": int(data["engine_liter"].isna().sum()),
        "unmapped_categories": unmapped,
        "exclusion_reason_counts": count_exclusion_reasons(data["exclusion_reason"]),
        "rows_modeling_eligible": int(data["is_modeling_eligible"].sum()),
        "missing_cells_after_cleaning": int(data.isna().sum().sum()),
    }

    return data, duplicate_rows, report

def build_standardized(cleaned):
    eligible = cleaned.loc[cleaned["is_modeling_eligible"]].copy()
    eligible["listing_url"] = eligible["link"]
    return to_iran_schema(eligible, "bama").reset_index(drop=True)

def build_outlier_report(cleaned):
    rows = []
    for column in ["price_toman", "mileage_km", "vehicle_age", "engine_liter", "km_per_year"]:
        values = pd.to_numeric(cleaned.loc[cleaned["is_modeling_eligible"], column], errors="coerce").dropna()
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        rows.append({
            "feature": column,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": count,
            "outlier_percentage": round(count / len(values) * 100, 2),
        })
    return pd.DataFrame(rows)

def main():
    raw, source_path = load_bama()
    cleaned, duplicate_rows, report = clean_data(raw)
    standardized = build_standardized(cleaned)
    excluded = cleaned.loc[~cleaned["is_modeling_eligible"]].copy()

    brand_map = (
        cleaned.dropna(subset=["brand", "brand_en"])
        .groupby(["brand", "brand_en"]).size().reset_index(name="listings")
        .sort_values("listings", ascending=False)
        .drop_duplicates("brand")
    )
    brand_map.to_csv(INTERIM / "bama_brand_map.csv", index=False)
    cleaned.to_csv(INTERIM / "bama_cleaned.csv", index=False)
    standardized.to_csv(INTERIM / "bama_standardized.csv", index=False)
    excluded.to_csv(INTERIM / "bama_excluded_listings.csv", index=False)
    duplicate_rows.to_csv(OUTPUT / "duplicate_rows.csv", index=False)
    build_outlier_report(cleaned).to_csv(OUTPUT / "outlier_report.csv", index=False)
    (OUTPUT / "cleaning_report.json").write_text(
        json.dumps(
            {"source_file": str(source_path), **report},
            indent=4,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4, ensure_ascii=False, default=str))
    print(f"standardized shape: {standardized.shape}")

if __name__ == "__main__":
    main()
