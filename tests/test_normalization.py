"""Tests for signal normalization."""

import pandas as pd
import numpy as np

from pipeline.normalization import normalize_signals, canonicalize_entities


def test_canonicalize_entities():
    df = pd.DataFrame({"entity": ["netflix", "Squid Game", "NFLX"]})
    out = canonicalize_entities(df.copy())
    assert out.iloc[0]["entity"] == "NFLX"
    assert out.iloc[1]["entity"] == "Squid Game"


def test_normalize_signals_adds_value_norm():
    ts = pd.date_range("2023-01-01", periods=30, freq="D", tz="UTC")
    df = pd.DataFrame({
        "timestamp": ts,
        "source": "google_trends",
        "entity": "Netflix",
        "metric_name": "search_volume",
        "value": np.linspace(10, 40, 30),
    })
    out = normalize_signals(df)
    assert "value_norm" in out.columns
    assert out["timestamp"].dt.tz is not None
