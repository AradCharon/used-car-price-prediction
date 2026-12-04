from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim" / "cardekho"
PROCESSED = ROOT / "data" / "processed" / "cardekho"

LUXURY_BRANDS = {
    "mercedes-benz", "mercedes-amg", "bmw", "audi", "jaguar", "land rover",
    "porsche", "volvo", "lexus", "mini", "bentley",
    "ferrari", "maserati", "rolls-royce",
}

PREMIUM_BRANDS = {
    "toyota", "honda", "hyundai", "kia", "mg",
    "jeep", "skoda", "volkswagen", "isuzu",
}

def get_brand_tier(brand):
    key = str(brand).strip().lower()
    if key in LUXURY_BRANDS:
        return "luxury"
    if key in PREMIUM_BRANDS:
        return "premium"
    return "economy"

def engineer_features(df):
    data = df.copy()

    data["km_per_year"] = data["km_driven"] / data["vehicle_age"].clip(lower=1)
    data["km_driven_log"] = np.log1p(data["km_driven"])
    data["power_per_engine"] = (
        data["max_power"] / data["engine"].replace(0, np.nan) * 1000
    )
    data["brand_tier"] = data["brand"].map(get_brand_tier)

    return data

def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cleaned = pd.read_csv(INTERIM / "cardekho_cleaned.csv")
    engineered = engineer_features(cleaned)
    engineered.to_csv(PROCESSED / "cardekho_pre_split.csv", index=False)
    print(f"Pre-split dataset shape: {engineered.shape}")

if __name__ == "__main__":
    main()
