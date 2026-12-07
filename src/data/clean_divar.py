
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

from load_data import load_divar
from standardize import (
    COLOR_MAP,
    TRANSMISSION_MAP,
    normalize_text,
    normalize_scalar,
    map_with_fallback,
    map_divar_body_status,
    to_iran_schema,
)

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim" / "divar"
OUTPUT = ROOT / "outputs" / "divar"
INTERIM.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

REFERENCE_DATE = pd.Timestamp("2026-12-31")
REFERENCE_YEAR = REFERENCE_DATE.year
JALALI_OFFSET = 621
JALALI_MAX_YEAR = 1500
GREGORIAN_MIN_YEAR = 1900
MIN_VALID_YEAR = 1950
MILEAGE_CENSORING_VALUE = 500000
ZERO_KM_MAX_AGE = 3
MAX_KM_PER_YEAR = 150000
MIN_PLAUSIBLE_PRICE_TOMAN = 20000000
MIN_PLACEHOLDER_DIGITS = 6
ENGINE_CC_PATTERN = re.compile(r"(\d{3,4})\s*cc", flags=re.IGNORECASE)
MIN_ENGINE_LITER = 0.6
MAX_ENGINE_LITER = 8.5
OUTLIER_Z_THRESHOLD = 4.0
OUTLIER_MIN_GROUP = 15
OUTLIER_MIN_SCALE = 0.08
CENSORED_YEAR_PATTERN = "قبل از"
COMMA_PATTERN = re.compile(r"[،,\-/()]")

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
    "city",
    "model_year",
    "color",
    "mileage",
    "brand",
    "body_condition",
    "engine_condition",
    "chassis_condition",
    "third_party_insurance",
    "gearbox",
    "selling_method",
    "location",
    "title",
    "fuel_type",
    "front_chassis",
    "rear_chassis",
]


def count_values(series):
    return {
        str(key): int(value)
        for key, value in series.value_counts(dropna=False).items()
    }


def load_brand_map():
    path = ROOT / "data" / "interim" / "bama" / "bama_brand_map.csv"

    if not path.exists():
        raise FileNotFoundError(
            "Divar brand matching requires data/interim/bama/bama_brand_map.csv. "
            "Run clean_bama.py first or provide the existing Bama brand map."
        )

    brand_map = pd.read_csv(path)
    brand_map["brand"] = (
        brand_map["brand"]
        .map(normalize_scalar)
        .str.lower()
    )

    mapping = dict(zip(brand_map["brand"], brand_map["brand_en"]))

    for alias, english in BRAND_ALIASES.items():
        mapping.setdefault(normalize_scalar(alias).lower(), english)

    return mapping


def canonical_brand_names(brand_to_english):
    result = {}

    for persian, english in brand_to_english.items():
        result.setdefault(english, persian)

    return result


def match_brands(texts, brand_to_english):
    brands = sorted(
        brand_to_english,
        key=lambda value: (-len(value.split()), -len(value))
    )

    cache = {}

    for raw in texts.dropna().unique():
        padded = " " + COMMA_PATTERN.sub(" ", str(raw).lower()) + " "
        padded = re.sub(r"\s+", " ", padded)

        found, remainder = pd.NA, pd.NA

        for brand in brands:
            token = f" {brand} "

            if token in padded:
                found = brand
                remainder = re.sub(
                    r"\s+",
                    " ",
                    padded.replace(token, " ", 1)
                ).strip()
                break

        cache[raw] = (found, remainder)

    brand = texts.map(
        lambda value: cache[value][0] if value in cache else pd.NA
    )

    model = texts.map(
        lambda value: cache[value][1] if value in cache else pd.NA
    )

    return brand.astype("string"), model.astype("string")


def parse_numeric(series):
    text = normalize_text(series)

    text = (
        text.str.replace("٬", "", regex=False)
        .str.replace(",", "", regex=False)
    )

    return pd.to_numeric(text, errors="coerce")


def convert_year(data):
    year = parse_numeric(data["model_year"])

    listing_date = pd.to_datetime(
        data["time"],
        errors="coerce"
    )

    listing_year = listing_date.dt.year.fillna(REFERENCE_YEAR)

    censored = normalize_text(
        data["model_year"]
    ).str.contains(
        normalize_scalar(CENSORED_YEAR_PATTERN),
        na=False
    )

    year = year.where(~censored)

    calendar = pd.Series(
        pd.NA,
        index=data.index,
        dtype="object"
    )

    calendar.loc[year < JALALI_MAX_YEAR] = "jalali"
    calendar.loc[year >= GREGORIAN_MIN_YEAR] = "gregorian"

    gregorian = pd.Series(
        np.where(
            calendar.eq("jalali"),
            year + JALALI_OFFSET,
            np.where(
                calendar.eq("gregorian"),
                year,
                np.nan
            ),
        ),
        index=data.index,
        dtype="float64",
    )

    invalid = gregorian.notna() & (
        (gregorian < MIN_VALID_YEAR)
        | (gregorian > REFERENCE_YEAR)
    )

    gregorian.loc[invalid] = np.nan

    data["listing_date"] = listing_date
    data["year_censored_old"] = censored
    data["year_calendar"] = calendar
    data["year_gregorian"] = gregorian
    data["year_jalali"] = gregorian - JALALI_OFFSET

    data["age_at_listing"] = (
        listing_year - gregorian
    ).clip(lower=0)

    data["vehicle_age_reference"] = (
        REFERENCE_YEAR - gregorian
    ).clip(lower=0)

    # For historical Divar ads, vehicle age is measured at the listing date,
    # not at the machine's current execution date.
    data["vehicle_age"] = data["age_at_listing"]

    data["scrape_wave"] = listing_date.dt.year.map(
        lambda value: (
            f"wave_{int(value)}"
            if pd.notna(value)
            else "wave_unknown"
        )
    )

    return data, int(invalid.sum())


def flag_price_outliers(data):
    eligible = (
        data["price_toman"].notna()
        & ~data["price_below_floor"]
    )

    log_price = np.log10(
        data["price_toman"].where(eligible)
    )

    key = (
        data["brand_en"].astype("string").fillna("")
        + "|"
        + data["scrape_wave"].astype("string")
        + "|"
        + data["year_gregorian"].astype("string").fillna("")
    )

    grouped = log_price.groupby(key)

    group_median = grouped.transform("median")
    group_count = grouped.transform("count")

    group_mad = (
        log_price.sub(group_median)
        .abs()
        .groupby(key)
        .transform("median")
    )

    wave_key = data["scrape_wave"].astype("string")

    wave_median = log_price.groupby(wave_key).transform("median")

    wave_mad = (
        log_price.sub(wave_median)
        .abs()
        .groupby(wave_key)
        .transform("median")
    )

    use_group = group_count >= OUTLIER_MIN_GROUP

    center = group_median.where(use_group, wave_median)
    mad = group_mad.where(use_group, wave_mad)

    scale = np.maximum(
        1.4826 * mad,
        OUTLIER_MIN_SCALE
    )

    robust_z = (log_price - center) / scale

    data["price_robust_z"] = robust_z

    data["is_price_outlier"] = (
        robust_z.abs()
        .gt(OUTLIER_Z_THRESHOLD)
        .fillna(False)
    )

    return data


def build_exclusion_reasons(data):
    conditions = [
        (
            "year_missing_or_censored",
            data["year_gregorian"].isna()
        ),
        (
            "price_below_floor",
            data["price_below_floor"]
        ),
        (
            "price_placeholder",
            data["price_placeholder"]
        ),
        (
            "installment_only_price",
            data["price_type"].eq("Installment")
        ),
        (
            "cash_and_installment_price",
            data["price_type"].eq("Cash and Installment")
        ),
        (
            "negotiable_or_hidden_price",
            data["price_type"].isin(["Negotiable", "Hidden"])
        ),
        (
            "missing_price",
            data["price_toman"].isna()
            & ~data["price_placeholder"]
            & ~data["price_below_floor"]
        ),
        (
            "unknown_brand",
            data["brand_en"].isna()
        ),
        (
            "misaligned_columns",
            data["misaligned"]
        ),
    ]

    reason = pd.Series(
        "",
        index=data.index,
        dtype="string"
    )

    for label, mask in conditions:
        mask = mask.fillna(False).astype(bool)

        current = reason.loc[mask]

        reason.loc[mask] = (
            current.where(current.eq(""), current + "|")
            + label
        )

    return reason


def clean_data(df, brand_to_english=None):
    data = df.copy()

    data.columns = [
        str(column).strip().lower()
        for column in data.columns
    ]

    missing_columns = sorted(
        set([
            "city",
            "model_year",
            "color",
            "mileage",
            "brand",
            "body_condition",
            "price",
            "engine_condition",
            "chassis_condition",
            "third_party_insurance",
            "gearbox",
            "selling_method",
            "time",
            "location",
            "id",
            "title",
            "fuel_type",
            "front_chassis",
            "rear_chassis",
        ]) - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Divar dataset is missing required columns: {missing_columns}"
        )

    rows_before = int(len(data))

    for column in TEXT_COLUMNS:
        data[column] = normalize_text(data[column])

    data["id"] = normalize_text(data["id"])
    data["price"] = parse_numeric(data["price"])

    # Remove exact repeated rows and repeated non-null listing IDs only.
    exact_mask = data.duplicated(keep="first")

    exact_removed = data.loc[exact_mask].copy()
    exact_removed["duplicate_removal_reason"] = "exact_row_duplicate"

    data = data.loc[~exact_mask].copy()

    data["listing_date"] = pd.to_datetime(
        data["time"],
        errors="coerce"
    )

    data = data.sort_values(
        "listing_date",
        kind="stable",
        na_position="first"
    )

    id_mask = (
        data["id"].notna()
        & data["id"].duplicated(keep="last")
    )

    id_removed = data.loc[id_mask].copy()
    id_removed["duplicate_removal_reason"] = "repeated_listing_id"

    data = data.loc[~id_mask].copy()

    # Similar-looking records without an ID are not deleted: distinct cars can
    # share every observed attribute. They are only retained in an audit file.
    content_columns = [
        column
        for column in data.columns
        if column not in {"id", "title", "time", "listing_date"}
    ]

    candidate_mask = data.duplicated(
        subset=content_columns,
        keep=False
    )

    possible_duplicates = data.loc[candidate_mask].copy()

    brand_to_english = (
        load_brand_map()
        if brand_to_english is None
        else brand_to_english
    )

    brand_fa, model_name = match_brands(
        data["brand"],
        brand_to_english
    )

    data["brand_text"] = data["brand"]

    data["brand_en"] = (
        brand_fa.map(brand_to_english)
        .astype("string")
    )

    canonical = canonical_brand_names(brand_to_english)

    data["brand"] = (
        data["brand_en"].map(canonical)
        .astype("string")
    )

    data["model"] = model_name

    cc_match = data["brand_text"].str.extract(
        ENGINE_CC_PATTERN
    )[0]

    engine = (
        pd.to_numeric(cc_match, errors="coerce") / 1000
    ).round(1)

    data["engine_liter"] = engine.where(
        engine.between(
            MIN_ENGINE_LITER,
            MAX_ENGINE_LITER
        )
    )

    data, invalid_year_count = convert_year(data)

    original_price = data["price"]

    digits = (
        original_price.dropna()
        .astype("int64")
        .astype(str)
    )

    placeholder = pd.Series(
        False,
        index=data.index
    )

    placeholder.loc[digits.index] = digits.map(
        lambda value: (
            len(value) >= MIN_PLACEHOLDER_DIGITS
            and len(set(value)) == 1
        )
    )

    data["price_placeholder"] = placeholder

    data["price_type"] = map_with_fallback(
        data["selling_method"],
        SELLING_METHOD_MAP
    )

    known_types = {
        normalize_scalar(key)
        for key in SELLING_METHOD_MAP
    }

    data["price_type"] = (
        data["price_type"]
        .where(
            data["selling_method"].isin(known_types),
            "Unspecified"
        )
        .astype("string")
    )

    price = (
        original_price
        .where(original_price > 0)
        .where(~placeholder)
    )

    excluded_price_types = [
        "Installment",
        "Cash and Installment",
        "Negotiable",
        "Hidden"
    ]

    price = price.where(
        ~data["price_type"].isin(excluded_price_types)
    )

    data["price_below_floor"] = (
        price.notna()
        & price.lt(MIN_PLAUSIBLE_PRICE_TOMAN)
    )

    data["price_toman"] = price.where(
        ~data["price_below_floor"]
    )

    mileage = parse_numeric(data["mileage"])

    data["mileage_censored"] = mileage.eq(
        MILEAGE_CENSORING_VALUE
    )

    km_per_year_raw = (
        mileage
        / data["age_at_listing"].clip(lower=1)
    )

    too_intense = (
        km_per_year_raw.gt(MAX_KM_PER_YEAR)
        & ~data["mileage_censored"]
    )

    zero_suspect = (
        mileage.eq(0)
        & data["age_at_listing"].gt(ZERO_KM_MAX_AGE)
    )

    data["mileage_implausible"] = too_intense
    data["mileage_zero_suspect"] = zero_suspect

    data["mileage_km"] = mileage.where(
        ~(too_intense | zero_suspect)
    )

    data["km_per_year"] = (
        data["mileage_km"]
        / data["age_at_listing"].clip(lower=1)
    )

    data["body_color"] = map_with_fallback(
        data["color"],
        COLOR_MAP
    ).astype("string")

    gearbox_valid = (
        data["gearbox"].isna()
        | data["gearbox"].isin(
            {
                normalize_scalar(key)
                for key in TRANSMISSION_MAP
            }
        )
    )

    data["transmission"] = map_with_fallback(
        data["gearbox"].where(gearbox_valid),
        TRANSMISSION_MAP
    ).astype("string")

    # Missing values in both conditions are explicitly treated as False.
    body_misaligned = (
        data["body_condition"].str.contains(
            normalize_scalar(
                r"ماه|تومان|اتوماتیک|دنده|نقدی|قسطی|توافقی|غیرقابل|سالم$"
            ),
            regex=True,
            na=False,
        )
        | data["brand_text"].eq(
            normalize_scalar("سالم")
        ).fillna(False)
    )

    data["misaligned"] = (
        ~gearbox_valid
        | body_misaligned
    )

    clean_body = data["body_condition"].where(
        ~body_misaligned
    )

    data["body_status"], data["body_damage_level"] = (
        map_divar_body_status(clean_body)
    )

    data["engine_condition_en"] = (
        map_with_fallback(
            data["engine_condition"],
            ENGINE_CONDITION_MAP
        )
        .where(
            data["engine_condition"].isin(
                {
                    normalize_scalar(key)
                    for key in ENGINE_CONDITION_MAP
                }
            )
        )
        .astype("string")
    )

    for source, target in [
        ("chassis_condition", "chassis_condition_en"),
        ("front_chassis", "front_chassis_en"),
        ("rear_chassis", "rear_chassis_en"),
    ]:
        data[target] = (
            map_with_fallback(
                data[source],
                CHASSIS_MAP
            )
            .where(
                data[source].isin(
                    {
                        normalize_scalar(key)
                        for key in CHASSIS_MAP
                    }
                )
            )
            .astype("string")
        )

    data["fuel_type"] = (
        map_with_fallback(
            data["fuel_type"],
            FUEL_MAP
        )
        .where(
            data["fuel_type"].isin(
                {
                    normalize_scalar(key)
                    for key in FUEL_MAP
                }
            )
        )
        .astype("string")
    )

    insurance = (
        normalize_text(data["third_party_insurance"])
        .str.extract(r"^(\d+)")[0]
    )

    data["insurance_months"] = pd.to_numeric(
        insurance,
        errors="coerce"
    )

    data["city"] = (
        data["city"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    data["district"] = data["location"].where(
        data["city"].eq("tehran")
    )

    data["is_tehran"] = data["city"].eq("tehran")

    data["listing_url"] = pd.NA
    data["listing_id"] = data["id"]

    data = flag_price_outliers(data)

    data["exclusion_reason"] = build_exclusion_reasons(data)

    data["is_modeling_eligible"] = (
        data["exclusion_reason"].eq("")
    )

    data = data.reset_index(drop=True)

    removed = pd.concat(
        [exact_removed, id_removed],
        ignore_index=True
    )

    report = {
        "source_file_rows": rows_before,
        "exact_duplicates_removed": int(len(exact_removed)),
        "repeated_non_null_listing_ids_removed": int(len(id_removed)),
        "duplicate_removal_policy": (
            "Remove exact full-row duplicates and repeated non-null listing IDs "
            "(keep latest timestamp). Do not delete content-similar rows without IDs."
        ),
        "possible_content_duplicate_rows_retained_for_review": int(
            len(possible_duplicates)
        ),
        "rows_after_duplicate_handling": int(len(data)),
        "scrape_wave_counts": count_values(data["scrape_wave"]),
        "listing_date_missing": int(data["listing_date"].isna().sum()),
        "year_calendar_counts": count_values(data["year_calendar"]),
        "year_invalid_after_conversion": invalid_year_count,
        "year_censored_old": int(data["year_censored_old"].sum()),
        "price_type_counts": count_values(data["price_type"]),
        "price_placeholder_values": int(data["price_placeholder"].sum()),
        "price_below_floor_values": int(data["price_below_floor"].sum()),
        "cash_and_installment_excluded": int(
            data["price_type"].eq("Cash and Installment").sum()
        ),
        "price_outliers_flagged": int(data["is_price_outlier"].sum()),
        "mileage_censored_at_500000": int(
            data["mileage_censored"].sum()
        ),
        "mileage_per_year_set_to_missing": int(too_intense.sum()),
        "mileage_zero_suspect_set_to_missing": int(zero_suspect.sum()),
        "brand_unmatched_rows": int(data["brand_en"].isna().sum()),
        "misaligned_rows_flagged": int(data["misaligned"].sum()),
        "exclusion_reason_counts": count_values(
            data["exclusion_reason"].replace("", "eligible")
        ),
        "rows_modeling_eligible": int(
            data["is_modeling_eligible"].sum()
        ),
        "missing_cells_after_cleaning": int(
            data.isna().sum().sum()
        ),
        "age_policy": (
            "Divar vehicle_age is age at listing date; missing listing dates use "
            f"the fixed fallback reference date {REFERENCE_DATE.date()}."
        ),
    }

    return data, removed, possible_duplicates, report


def build_standardized(cleaned):
    eligible = cleaned.loc[
        cleaned["is_modeling_eligible"]
    ].copy()

    return to_iran_schema(
        eligible,
        "divar"
    ).reset_index(drop=True)


def build_outlier_report(cleaned):
    rows = []

    for column in [
        "price_toman",
        "mileage_km",
        "vehicle_age",
        "km_per_year"
    ]:
        values = pd.to_numeric(
            cleaned.loc[
                cleaned["is_modeling_eligible"],
                column
            ],
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        q1, q3 = values.quantile([0.25, 0.75])

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = int(
            (
                (values < lower)
                | (values > upper)
            ).sum()
        )

        rows.append({
            "feature": column,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": count,
            "outlier_percentage": round(
                count / len(values) * 100,
                2
            ),
        })

    return pd.DataFrame(rows)


def main():
    raw, source_path = load_divar()

    cleaned, removed, possible_duplicates, report = clean_data(raw)

    standardized = build_standardized(cleaned)

    excluded = cleaned.loc[
        ~cleaned["is_modeling_eligible"]
    ].copy()

    cleaned.to_csv(
        INTERIM / "divar_cleaned.csv.gz",
        index=False
    )

    standardized.to_csv(
        INTERIM / "divar_standardized.csv.gz",
        index=False
    )

    excluded.to_csv(
        INTERIM / "divar_excluded_listings.csv.gz",
        index=False
    )

    removed.to_csv(
        OUTPUT / "duplicate_rows_removed.csv.gz",
        index=False
    )

    possible_duplicates.to_csv(
        OUTPUT / "possible_content_duplicates_retained.csv.gz",
        index=False
    )

    build_outlier_report(cleaned).to_csv(
        OUTPUT / "outlier_report.csv",
        index=False
    )

    (OUTPUT / "cleaning_report.json").write_text(
        json.dumps(
            {
                "source_file": str(source_path),
                **report
            },
            indent=4,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            default=str
        )
    )

    print(f"standardized shape: {standardized.shape}")


if __name__ == "__main__":
    main()
