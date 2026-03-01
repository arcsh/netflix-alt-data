"""Inactive alt columns should be pruned."""

import pandas as pd

from pipeline.features import prune_inactive_alt_columns


def test_prune_drops_all_zero_alt_columns():
    df = pd.DataFrame({
        "quarter": ["2023Q1", "2023Q2"],
        "nflx_search_mean": [10.0, 12.0],
        "nflx_hiring_signal": [0.0, 0.0],
        "revenue_lag_1q": [7000, 7200],
        "year": [2023, 2023],
        "quarter_num": [1, 2],
    })
    out = prune_inactive_alt_columns(df)
    assert "nflx_search_mean" in out.columns
    assert "nflx_hiring_signal" not in out.columns
    assert "revenue_lag_1q" in out.columns
