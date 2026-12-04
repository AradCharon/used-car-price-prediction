import re
import numpy as np
import pandas as pd

CHARACTER_MAP = {
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه",
    "ؤ": "و", "أ": "ا", "إ": "ا",
    "\u200c": " ", "\u200f": "", "\u200e": "", "\u00a0": " ", "\u0640": "",
}
DIGIT_MAP = {
    **{ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")},
    **{ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")},
}
TRANSLATION_TABLE = {
    **{ord(key): value for key, value in CHARACTER_MAP.items()},
    **DIGIT_MAP,
}
DIACRITICS = re.compile("[\u064B-\u0652\u0670]")
WHITESPACE = re.compile(r"\s+")

IRAN_SCHEMA = [
    "source", "listing_id", "listing_url", "brand", "brand_en", "model",
    "is_imported", "year_gregorian", "year_jalali", "year_calendar",
    "vehicle_age", "mileage_km", "km_per_year", "city", "district",
    "is_tehran", "price_toman", "price_type", "transmission",
    "body_color", "inside_color", "body_status", "body_damage_level",
    "engine_liter", "fuel_type", "listing_date",
]

TRANSMISSION_MAP = {
    "دنده ای": "Manual",
    "اتوماتیک": "Automatic",
}

PRICE_TYPE_MAP = {
    "lumpsum": "Cash",
    "installment": "Installment",
    "negotiable": "Negotiable",
}

COLOR_MAP = {
    "سفید": "White", "مشکی": "Black", "خاکستری": "Gray",
    "نقره ای": "Silver", "نوک مدادی": "Pencil Gray", "آبی": "Blue",
    "سفید صدفی": "Pearl White", "تیتانیوم": "Titanium",
    "سرمه ای": "Navy", "قهوه ای": "Brown", "بژ": "Beige",
    "قرمز": "Red", "طوسی": "Light Gray", "کربن بلک": "Carbon Black",
    "یشمی": "Jade", "ذغالی": "Charcoal", "آلبالویی": "Dark Cherry",
    "سبز": "Green", "بادمجانی": "Aubergine", "نقرآبی": "Silver Blue",
    "دلفینی": "Dolphin Gray", "کرم": "Cream", "زرد": "Yellow",
    "سربی": "Lead Gray", "اخرائی": "Ochre", "اطلسی": "Satin",
    "امبر بلک": "Amber Black", "برنز": "Bronze", "بنفش": "Purple",
    "تارتوفو": "Tartufo", "خاکی": "Khaki", "زرشکی": "Crimson",
    "زیتونی": "Olive", "شتری": "Camel", "صورتی": "Pink",
    "طلائی": "Gold", "طلایی": "Gold", "عدسی": "Lentil", "عنابی": "Jujube Red",
    "مارون": "Maroon", "مسی": "Copper", "موکا": "Mocha",
    "نارنجی": "Orange", "پوست پیازی": "Onion Skin",
    "گیلاسی": "Cherry", "یاسی": "Lilac",
}

BODY_STATUS_MAP = {
    "بدون رنگ": ("No Paint", 0),
    "خط و خش جزئی": ("Minor Scratches", 1),
    "صافکاری بدون رنگ": ("Dent Repair Without Paint", 1),
    "یک لکه رنگ": ("One Painted Spot", 2),
    "دو لکه رنگ": ("Two Painted Spots", 2),
    "چند لکه رنگ": ("Several Painted Spots", 3),
    "گلگیر رنگ": ("Fender Painted", 2),
    "کاپوت رنگ": ("Hood Painted", 2),
    "یک درب رنگ": ("One Door Painted", 2),
    "دو درب رنگ": ("Two Doors Painted", 3),
    "دور رنگ": ("Painted Around", 4),
    "کامل رنگ": ("Fully Repainted", 5),
    "گلگیر تعویض": ("Fender Replaced", 4),
    "کاپوت تعویض": ("Hood Replaced", 4),
    "درب تعویض": ("Door Replaced", 4),
    "اتاق تعویض": ("Cabin Replaced", 6),
    "تصادفی": ("Accident", 6),
    "سوخته": ("Burnt", 7),
    "اوراقی": ("Scrap", 7),
}

DIVAR_BODY_RULES = [
    (r"^سالم و بی خط و خش$", "No Paint", 0),
    (r"^خط و خش جزیی$", "Minor Scratches", 1),
    (r"^صافکاری بی رنگ", "Dent Repair Without Paint", 1),
    (r"^رنگ شدگی،? در 1 ناحیه$", "One Painted Spot", 2),
    (r"^رنگ شدگی،? در 2 ناحیه$", "Two Painted Spots", 2),
    (r"^رنگ شدگی،? در (3|4|5|6|7|8|9|10) ناحیه$", "Several Painted Spots", 3),
    (r"^رنگ شدگی،? در چند ناحیه$", "Several Painted Spots", 3),
    (r"^رنگ شدگی$", "Painted (Unspecified Areas)", 3),
    (r"^دوررنگ$", "Painted Around", 4),
    (r"^تمام رنگ$", "Fully Repainted", 5),
    (r"^تصادفی$", "Accident", 6),
    (r"^اوراقی$", "Scrap", 7),
]

def normalize_scalar(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return value
    text = str(value).translate(TRANSLATION_TABLE)
    text = DIACRITICS.sub("", text)
    return WHITESPACE.sub(" ", text).strip()

def normalize_text(series):
    result = series.astype("string")
    result = result.str.translate(TRANSLATION_TABLE)
    result = result.str.replace(DIACRITICS, "", regex=True)
    result = result.str.replace(WHITESPACE, " ", regex=True).str.strip()
    return result.replace("", pd.NA)

def normalized_mapping(mapping):
    return {normalize_scalar(key): value for key, value in mapping.items()}

def map_with_fallback(series, mapping):
    lookup = normalized_mapping(mapping)
    mapped = series.map(lookup)
    return mapped.where(mapped.notna(), series)

def map_body_status(series):
    lookup = normalized_mapping(BODY_STATUS_MAP)
    english = series.map(lambda value: lookup[value][0] if value in lookup else pd.NA)
    level = series.map(lambda value: lookup[value][1] if value in lookup else np.nan)
    return english.astype("string"), pd.to_numeric(level, errors="coerce")

def canonicalize_case(series):
    values = series.astype("string").str.strip()
    keys = values.str.lower()
    counts = pd.DataFrame({"key": keys, "value": values}).dropna()
    canonical = (
        counts.groupby(["key", "value"]).size().reset_index(name="count")
        .sort_values(["key", "count", "value"], ascending=[True, False, True])
        .drop_duplicates("key")
        .set_index("key")["value"]
    )
    return keys.map(canonical)

def to_iran_schema(df, source):
    data = df.copy()
    data["source"] = source
    for column in IRAN_SCHEMA:
        if column not in data.columns:
            data[column] = np.nan
    return data[IRAN_SCHEMA]

def map_divar_body_status(series):
    compiled = [(re.compile(normalize_scalar(pattern)), label, level) for pattern, label, level in DIVAR_BODY_RULES]
    cache = {}
    for value in series.dropna().unique():
        cache[value] = (pd.NA, np.nan)
        for pattern, label, level in compiled:
            if pattern.search(value):
                cache[value] = (label, level)
                break
    english = series.map(lambda value: cache[value][0] if value in cache else pd.NA)
    level = series.map(lambda value: cache[value][1] if value in cache else np.nan)
    return english.astype("string"), pd.to_numeric(level, errors="coerce")
