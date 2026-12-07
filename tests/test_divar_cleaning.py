import pandas as pd

from clean_divar import clean_data, build_exclusion_reasons


def make_row(**overrides):
    row = {
        "city": "tehran",
        "model_year": "۱۳۹۹",
        "color": "سفید",
        "mileage": "۵۰٬۰۰۰",
        "brand": "پژو ۲۰۶",
        "body_condition": "سالم و بی خط و خش",
        "price": "300000000",
        "engine_condition": "سالم",
        "chassis_condition": "سالم و پلمپ",
        "third_party_insurance": "۶ ماه",
        "gearbox": "دنده ای",
        "selling_method": "نقدی",
        "time": "2024-06-11",
        "location": "تهران",
        "id": None,
        "title": None,
        "fuel_type": "بنزینی",
        "front_chassis": None,
        "rear_chassis": None,
    }
    row.update(overrides)
    return row


BRAND_MAP = {"پژو": "Peugeot"}


def test_cash_and_installment_is_not_modeling_eligible():
    data, _, _, _ = clean_data(
        pd.DataFrame([make_row(selling_method="نقدی و قسطی")]),
        brand_to_english=BRAND_MAP,
    )
    row = data.iloc[0]
    assert row["price_type"] == "Cash and Installment"
    assert not row["is_modeling_eligible"]
    assert "cash_and_installment_price" in row["exclusion_reason"]


def test_multiple_exclusion_reasons_are_preserved():
    frame = pd.DataFrame({
        "year_gregorian": [pd.NA],
        "price_below_floor": [False],
        "price_placeholder": [True],
        "price_type": ["Cash and Installment"],
        "price_toman": [pd.NA],
        "brand_en": [pd.NA],
        "misaligned": [True],
    })
    reasons = build_exclusion_reasons(frame).iloc[0].split("|")
    assert "year_missing_or_censored" in reasons
    assert "price_placeholder" in reasons
    assert "cash_and_installment_price" in reasons
    assert "unknown_brand" in reasons
    assert "misaligned_columns" in reasons


def test_similar_rows_without_ids_are_retained():
    rows = [
        make_row(time="2024-06-10"),
        make_row(time="2024-06-11"),
    ]
    cleaned, removed, possible, _ = clean_data(
        pd.DataFrame(rows), brand_to_english=BRAND_MAP
    )
    assert len(cleaned) == 2
    assert len(removed) == 0
    assert len(possible) == 2


def test_repeated_listing_id_keeps_latest_timestamp():
    rows = [
        make_row(id="listing-1", time="2024-06-10", price="250000000"),
        make_row(id="listing-1", time="2024-06-11", price="260000000"),
    ]
    cleaned, removed, _, _ = clean_data(
        pd.DataFrame(rows), brand_to_english=BRAND_MAP
    )
    assert len(cleaned) == 1
    assert len(removed) == 1
    assert cleaned.iloc[0]["price_toman"] == 260000000
