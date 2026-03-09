import pytest
import pandas as pd
import numpy as np
from pipeline.features import (
    validate_no_leakage,
    compute_mention_velocity,
    compute_sentiment_momentum,
    _safe_log_ratio
)

def test_validate_no_leakage_passes():
    """Test that valid features dataframe passes leakage check."""
    df = pd.DataFrame({
        "quarter": ["2023Q1"],
        "quarter_end_date": ["2023-03-31"],
        "earnings_date": ["2023-04-18"]
    })
    
    try:
        validate_no_leakage(df)
    except SystemExit:
        pytest.fail("validate_no_leakage raised SystemExit unexpectedly!")

def test_validate_no_leakage_fails():
    """Test that a leakage violation properly raises SystemExit."""
    df = pd.DataFrame({
        "quarter": ["2023Q1"],
        "quarter_end_date": ["2023-03-31"],
        "earnings_date": ["2023-03-30"] # Leakage: earnings before quarter end
    })
    
    with pytest.raises(SystemExit):
        validate_no_leakage(df)

def test_compute_mention_velocity():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=5),
        "entity": ["Netflix"] * 5,
        "metric_name": ["mention_count"] * 5,
        "value": [10, 10, 10, 20, 20]
    })
    result = compute_mention_velocity(df, window=3)
    assert not result.empty
    assert "mention_velocity" in result.columns
    # Check that velocity spiked
    assert result.iloc[-2]["mention_velocity"] > 0

def test_compute_sentiment_momentum():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=10),
        "entity": ["Netflix"] * 10,
        "metric_name": ["sentiment_score"] * 10,
        "value": np.random.uniform(0, 1, 10)
    })
    result = compute_sentiment_momentum(df)
    assert not result.empty
    assert "sentiment_momentum" in result.columns

def test_safe_log_ratio():
    assert _safe_log_ratio(10, 1) == pytest.approx(np.log(10))
    assert _safe_log_ratio(10, 0, epsilon=1) == pytest.approx(np.log(10))


def test_add_lag_and_market_features():
    from pipeline.features import add_lag_and_market_features

    df = pd.DataFrame({
        "quarter": ["2023Q1", "2023Q2", "2023Q3"],
        "revenue_usd_m": [7000, 7200, 7400],
        "nflx_consensus_revenue": [7100, 7300, 7500],
    })
    stock = {"2023Q1": 300.0, "2023Q2": 310.0, "2023Q3": 320.0}
    out = add_lag_and_market_features(df, stock)
    assert out.loc[1, "revenue_lag_1q"] == 7000
    assert out.loc[2, "consensus_divergence"] == 7200 - 7500
    assert out.loc[0, "nflx_stock_close_mean"] == 300.0
