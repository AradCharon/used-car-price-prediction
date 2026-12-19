from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy import stats

TARGET = "price_toman"
STANDARDIZED_PATHS = {
    "bama": Path("data/interim/bama/bama_standardized.csv"),
    "divar": Path("data/interim/divar/divar_standardized.csv.gz"),
}

def find_project_root(start: Path | str | None = None) -> Path:
    current = Path(start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "src" / "analysis" / "research_analysis.py").is_file():
            return candidate
    raise FileNotFoundError("Could not locate the project root (src/analysis/research_analysis.py).")

def load_standardized(source: str, root: Path | str | None = None):
    source = str(source).strip().lower()
    if source not in STANDARDIZED_PATHS:
        raise ValueError(f"Unsupported Iranian dataset: {source!r}. Expected 'bama' or 'divar'.")
    project_root = Path(root).resolve() if root else find_project_root()
    path = project_root / STANDARDIZED_PATHS[source]
    if not path.is_file():
        raise FileNotFoundError(
            f"Standardized {source} data was not found at {path}. "
            f"Run the corresponding cleaning/standardization script first or restore the supplied interim file."
        )
    frame = pd.read_csv(path, low_memory=False)
    if "listing_date" in frame.columns:
        frame["listing_date"] = pd.to_datetime(frame["listing_date"], errors="coerce")
    for column in ["price_toman", "vehicle_age", "mileage_km", "km_per_year", "engine_liter", "body_damage_level"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame, path

def eligible_cash_sample(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    if TARGET not in data.columns:
        raise KeyError(f"Required target column {TARGET!r} is missing.")
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    mask = data[TARGET].gt(0)
    if "price_type" in data.columns:
        # Divar's Unspecified listings are retained as the default asking-price class;
        # Bama's analysis is restricted to explicit cash listings.
        allowed = {"Cash", "Unspecified"}
        mask &= data["price_type"].isin(allowed)
    if "vehicle_age" in data.columns:
        mask &= pd.to_numeric(data["vehicle_age"], errors="coerce").notna()
    data = data.loc[mask].copy()
    data["log_price"] = np.log(data[TARGET])
    return data.reset_index(drop=True)

def missing_table(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame({
        "missing_count": frame.isna().sum(),
        "missing_percentage": frame.isna().mean().mul(100),
    })
    return result.sort_values("missing_percentage", ascending=False)

def numeric_summary(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.select_dtypes(include=[np.number])
    if numeric.empty:
        return pd.DataFrame()
    summary = numeric.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
    summary["missing_count"] = numeric.isna().sum()
    summary["skewness"] = numeric.skew(numeric_only=True)
    return summary

def robust_outlier_table(frame: pd.DataFrame, threshold: float = 3.5) -> pd.DataFrame:
    rows = []
    for column in frame.select_dtypes(include=[np.number]).columns:
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if len(values) < 10:
            continue
        median = float(values.median())
        mad = float((values - median).abs().median())
        if not np.isfinite(mad) or mad == 0:
            continue
        robust_z = 0.67448975 * (values - median) / mad
        flagged = robust_z.abs().gt(threshold)
        rows.append({
            "feature": column,
            "n": int(len(values)),
            "median": median,
            "mad": mad,
            "threshold": threshold,
            "outlier_count": int(flagged.sum()),
            "outlier_percentage": float(flagged.mean() * 100),
            "minimum_flagged": float(values.loc[flagged].min()) if flagged.any() else np.nan,
            "maximum_flagged": float(values.loc[flagged].max()) if flagged.any() else np.nan,
        })
    return pd.DataFrame(rows).sort_values("outlier_percentage", ascending=False) if rows else pd.DataFrame(
        columns=["feature", "n", "median", "mad", "threshold", "outlier_count", "outlier_percentage", "minimum_flagged", "maximum_flagged"]
    )

def benjamini_hochberg(p_values) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    p = values[valid]
    if p.size == 0:
        return adjusted
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * p.size / np.arange(1, p.size + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    restored = np.empty_like(q)
    restored[order] = q
    adjusted[valid] = restored
    return adjusted

def cliffs_delta(x, y) -> float:
    a = pd.Series(x).dropna().to_numpy()
    b = pd.Series(y).dropna().to_numpy()
    if len(a) == 0 or len(b) == 0:
        return np.nan
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (len(a) * len(b)) - 1)

def psi(reference, comparison, bins: int = 10, epsilon: float = 1e-6) -> float:
    ref = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(pd.Series(comparison), errors="coerce").dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        low, high = float(np.min(ref)), float(np.max(ref))
        if low == high:
            return 0.0 if np.all(cur == low) else np.nan
        edges = np.linspace(low, high, min(bins, 5) + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=edges)[0].astype(float)
    ref_pct = np.clip(ref_counts / ref_counts.sum(), epsilon, None)
    cur_pct = np.clip(cur_counts / cur_counts.sum(), epsilon, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

def categorical_psi(reference, comparison, epsilon: float = 1e-6) -> float:
    ref = pd.Series(reference).fillna("__MISSING__").astype(str)
    cur = pd.Series(comparison).fillna("__MISSING__").astype(str)
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    if not categories:
        return np.nan
    ref_pct = np.array([(ref == category).mean() for category in categories], dtype=float)
    cur_pct = np.array([(cur == category).mean() for category in categories], dtype=float)
    ref_pct = np.clip(ref_pct, epsilon, None)
    cur_pct = np.clip(cur_pct, epsilon, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

def bootstrap_median(values, n_bootstrap: int = 1000, confidence: float = .95, random_state: int = 42):
    data = pd.Series(values).dropna().to_numpy()
    if len(data) == 0:
        return {"median": np.nan, "lower": np.nan, "upper": np.nan}
    rng = np.random.default_rng(random_state)
    samples = rng.choice(data, size=(n_bootstrap, len(data)), replace=True)
    medians = np.median(samples, axis=1)
    alpha = (1 - confidence) / 2
    return {
        "median": float(np.median(data)),
        "lower": float(np.quantile(medians, alpha)),
        "upper": float(np.quantile(medians, 1 - alpha)),
    }

def safe_group_medians(frame: pd.DataFrame, group_columns, min_count: int = 30) -> pd.DataFrame:
    columns = list(group_columns)
    grouped = frame.groupby(columns, dropna=False)[TARGET]
    result = grouped.agg(count="count", median="median", mean="mean").reset_index()
    return result.loc[result["count"].ge(min_count)].sort_values(["median", "count"], ascending=[False, False]).reset_index(drop=True)

def normalize_model(value) -> str:
    if pd.isna(value):
        return ""
    value = str(value).strip().lower()
    value = re.sub(r"[‌‏‎]", " ", value)
    return re.sub(r"\s+", " ", value)

def spearman_table(frame: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    rows = []
    if target not in frame.columns:
        return pd.DataFrame(columns=["feature", "n", "spearman_rho", "p_value", "q_value"])
    y = pd.to_numeric(frame[target], errors="coerce")
    target_derived = {target, "log_price"}
    for column in frame.select_dtypes(include=[np.number]).columns:
        if column in target_derived:
            continue
        x = pd.to_numeric(frame[column], errors="coerce")
        valid = x.notna() & y.notna()
        if valid.sum() < 30 or x.loc[valid].nunique() < 2:
            continue
        rho, p_value = stats.spearmanr(x.loc[valid], y.loc[valid])
        rows.append({"feature": column, "n": int(valid.sum()), "spearman_rho": float(rho), "p_value": float(p_value)})
    result = pd.DataFrame(rows)
    if not result.empty:
        result["q_value"] = benjamini_hochberg(result["p_value"])
        result = result.sort_values("spearman_rho", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    return result

def save_table(frame: pd.DataFrame, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
