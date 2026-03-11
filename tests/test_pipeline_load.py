"""Tests for skip-collect normalization path."""

from pathlib import Path

import pandas as pd
import pytest

from pipeline.normalization import normalize_signals


def test_normalize_signals_adds_value_norm():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=10, freq="D", tz="UTC"),
        "source": ["google_trends"] * 10,
        "entity": ["NFLX"] * 10,
        "metric_name": ["search_volume"] * 10,
        "value": [float(i) for i in range(10, 20)],
    })
    out = normalize_signals(df)
    assert "value_norm" in out.columns
    assert out["value_norm"].notna().all()


def test_cached_signals_without_value_norm_get_normalized(tmp_path, monkeypatch):
    """Simulate --skip-collect load path: raw parquet without value_norm."""
    raw = pd.DataFrame({
        "timestamp": pd.to_datetime(["2023-01-01", "2023-01-02"], utc=True),
        "source": ["wikipedia", "wikipedia"],
        "entity": ["Netflix", "Netflix"],
        "metric_name": ["wiki_pageviews", "wiki_pageviews"],
        "value": [1000.0, 1200.0],
    })
    path = tmp_path / "all_signals.parquet"
    raw.to_parquet(path, index=False)
    loaded = pd.read_parquet(path)
    assert "value_norm" not in loaded.columns
    normalized = normalize_signals(loaded)
    assert "value_norm" in normalized.columns
