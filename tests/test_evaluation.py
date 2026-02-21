"""Tests for ablation evaluation and feature coverage."""

import numpy as np
import pandas as pd
import pytest

from pipeline.evaluation import (
    alt_data_feature_columns,
    baseline_feature_columns,
    feature_coverage_report,
    run_ablation_cv,
)


def _feature_df(n: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        rev = 5000 + i * 120 + rng.normal(0, 40)
        rows.append({
            "quarter": f"202{i // 4 + 1}Q{(i % 4) + 1}",
            "quarter_end_date": f"202{i // 4 + 1}-{(i % 4 + 1) * 3:02d}-28",
            "earnings_date": f"202{i // 4 + 1}-{(i % 4 + 1) * 3 + 1:02d}-15",
            "nflx_search_mean": float(rng.uniform(10, 90)),
            "nflx_wiki_pageviews": float(rng.integers(1000, 50000)),
            "title_avg_imdb": float(rng.uniform(6, 9)),
            "quarter_num": (i % 4) + 1,
            "year": 2020 + i // 4,
            "revenue_usd_m": rev,
            "revenue_lag_1q": rev - 100 if i else np.nan,
            "revenue_lag_4q": rev - 400 if i >= 4 else np.nan,
            "nflx_stock_close_mean": float(rng.uniform(300, 700)),
            "nflx_consensus_revenue": rev + rng.normal(0, 50),
            "consensus_divergence": float(rng.normal(0, 100)),
        })
    return pd.DataFrame(rows).fillna(0)


def test_alt_and_baseline_feature_columns_disjoint():
    df = _feature_df(6)
    alt = set(alt_data_feature_columns(df))
    base = set(baseline_feature_columns(df))
    assert alt
    assert base
    assert alt.isdisjoint(base)


def test_feature_coverage_report():
    df = _feature_df(8)
    report = feature_coverage_report(df)
    assert report["total_quarters"] == 8
    assert report["quarters_with_any_alt_signal"] >= 1
    assert "nflx_search_mean" in report["alt_columns"]


def test_active_alt_feature_columns_filters_sparse():
    from pipeline.evaluation import active_alt_feature_columns

    df = pd.DataFrame({
        "nflx_search_mean": [10.0] * 10,
        "nflx_review_count": [0.0] * 9 + [5.0],
        "year": list(range(10)),
        "quarter_num": [1] * 10,
    })
    active = active_alt_feature_columns(df, min_coverage_pct=20.0)
    assert "nflx_search_mean" in active
    assert "nflx_review_count" not in active


def test_run_ablation_cv_returns_three_variants():
    df = _feature_df(12)
    ablation = run_ablation_cv(df, "revenue_usd_m", min_train=6, ensemble_weights={"gbt": 0.5, "ridge": 0.5})
    assert "alt_only" in ablation
    assert "baseline" in ablation
    assert "full" in ablation
    assert ablation["summary"]["primary_metric"] == "alt_only"
    assert ablation["alt_only"]["metrics"]["n_folds"] >= 1
    assert "full_dir_pct" in ablation["summary"]
    assert "alt_only_rmse_usd_m" in ablation["summary"]


def test_run_ablation_cv_requires_alt_columns():
    df = pd.DataFrame({
        "quarter": ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2"],
        "quarter_end_date": ["2023-03-31"] * 6,
        "earnings_date": ["2023-04-18"] * 6,
        "year": [2023, 2023, 2023, 2023, 2024, 2024],
        "quarter_num": [1, 2, 3, 4, 1, 2],
        "revenue_lag_1q": [7000, 7100, 7200, 7300, 7400, 7500],
        "revenue_usd_m": [7100, 7200, 7300, 7400, 7500, 7600],
    })
    with pytest.raises(ValueError, match="No alt-data"):
        run_ablation_cv(df, "revenue_usd_m", min_train=4)
