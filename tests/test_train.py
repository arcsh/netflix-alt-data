"""Tests for walk-forward training."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.train import walk_forward_cv, get_feature_columns, _ensemble_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _synthetic_features(n: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n):
        rev = 5000 + i * 100 + rng.normal(0, 50)
        rows.append({
            "quarter": f"202{i // 4 + 1}Q{(i % 4) + 1}",
            "quarter_end_date": f"202{i // 4 + 1}-{(i % 4 + 1) * 3:02d}-28",
            "earnings_date": f"202{i // 4 + 1}-{(i % 4 + 1) * 3 + 1:02d}-15",
            "nflx_search_mean": float(rng.uniform(20, 80)),
            "quarter_num": (i % 4) + 1,
            "year": 2020 + i // 4,
            "revenue_usd_m": rev,
            "revenue_lag_1q": rev - 100 if i else np.nan,
            "net_subscriber_adds_m": float(rng.uniform(2, 10)),
        })
    return pd.DataFrame(rows)


def test_ensemble_importance_combines_ridge_and_gbt():
    names = ["a", "b", "c"]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    X = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]] * 3, dtype=float)
    y = np.array([1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6], dtype=float)
    ridge.fit(X, y)

    class FakeGbt:
        def get_feature_importance(self):
            return {"a": 0.1, "b": 0.3, "c": 0.6}

    imp = _ensemble_importance(ridge, FakeGbt(), names)
    assert set(imp.keys()) == set(names)
    assert sum(imp.values()) > 0


def test_walk_forward_cv_returns_metrics():
    df = _synthetic_features(12)
    result = walk_forward_cv(df, "revenue_usd_m", min_train=6, use_ensemble=False)
    assert result["metrics"]["n_folds"] == 6
    assert len(result["predictions"]) == len(result["actuals"])
    assert "confidence_lower" in result
    assert len(result["confidence_lower"]) == 6


def test_get_feature_columns_excludes_targets():
    df = _synthetic_features(4)
    cols = get_feature_columns(df)
    assert "revenue_usd_m" not in cols
    assert "quarter" not in cols
    assert "nflx_search_mean" in cols


def test_walk_forward_ci_not_constant_multiple():
    df = _synthetic_features(10)
    result = walk_forward_cv(df, "revenue_usd_m", min_train=5, use_ensemble=False)
    lo = result["confidence_lower"]
    hi = result["confidence_upper"]
    # Residual bands should not be exactly pred * 0.9 for every fold
    ratios = [lo[i] / result["predictions"][i] for i in range(len(lo)) if result["predictions"][i]]
    assert len(set(round(r, 2) for r in ratios)) > 1 or len(lo) <= 1
