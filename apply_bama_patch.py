from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "src" / "data" / "clean_bama.py"

NEW_FUNCTIONS = r'''def build_exclusion_reason(data):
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

'''

def main():
    if not TARGET.exists():
        raise FileNotFoundError(f"Could not find {TARGET}")
    source = TARGET.read_text(encoding="utf-8")
    if "def count_exclusion_reasons(series):" in source:
        print("Bama exclusion-reason patch is already applied.")
        return

    start = source.find("def build_exclusion_reason(data):")
    end = source.find("def clean_data(df):", start)
    if start < 0 or end < 0:
        raise RuntimeError(
            "Could not locate the expected build_exclusion_reason/clean_data block. "
            "No file was changed."
        )
    source = source[:start] + NEW_FUNCTIONS + source[end:]

    source = source.replace(
        '"exclusion_reason_counts": data["exclusion_reason"].replace("", "eligible").value_counts().to_dict(),',
        '"exclusion_reason_counts": count_exclusion_reasons(data["exclusion_reason"]),',
    )
    source = source.replace(
        "REFERENCE_YEAR = 2026",
        'REFERENCE_DATE = pd.Timestamp("2026-12-31")\nREFERENCE_YEAR = REFERENCE_DATE.year',
    )
    TARGET.write_text(source, encoding="utf-8")
    print("Applied Bama multi-reason exclusion and fixed-reference-date patch.")

if __name__ == "__main__":
    main()
