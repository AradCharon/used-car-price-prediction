import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "analysis"))
from research_analysis import benjamini_hochberg, cliffs_delta, eligible_cash_sample, psi

def test_benjamini_hochberg_is_bounded_and_monotone_in_rank():
    p = np.array([0.01, 0.04, 0.03, np.nan])
    q = benjamini_hochberg(p)
    assert np.isnan(q[-1])
    assert np.all((q[:3] >= 0) & (q[:3] <= 1))
    assert q[0] <= q[2] <= q[1]

def test_cliffs_delta_identical_samples_is_zero():
    values = [1, 2, 3, 4]
    assert abs(cliffs_delta(values, values)) < 1e-12

def test_psi_identical_distributions_is_near_zero():
    values = np.arange(100, dtype=float)
    assert psi(values, values) < 1e-10

def test_eligible_cash_sample_filters_invalid_prices():
    frame = pd.DataFrame({
        "price_toman": [100, 0, 300],
        "price_type": ["Cash", "Cash", "Installment"],
        "vehicle_age": [2, 3, 4],
    })
    result = eligible_cash_sample(frame)
    assert len(result) == 1
    assert result.iloc[0]["price_toman"] == 100


def test_spearman_excludes_log_transformed_target():
    from research_analysis import spearman_table
    frame = pd.DataFrame({
        "price_toman": np.arange(1, 101, dtype=float),
        "log_price": np.log(np.arange(1, 101, dtype=float)),
        "vehicle_age": np.arange(100, 0, -1, dtype=float),
    })
    result = spearman_table(frame)
    assert "log_price" not in set(result["feature"])
    assert "vehicle_age" in set(result["feature"])
