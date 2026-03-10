"""Tests for schema drift detection."""

import pandas as pd

from pipeline.schema_drift import SchemaDriftDetector


def test_schema_drift_passes_valid_google_trends():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-01"], utc=True),
        "source": ["google_trends"],
        "entity": ["Netflix"],
        "metric_name": ["search_volume"],
        "value": [42.0],
    })
    warnings = SchemaDriftDetector().check("google_trends", df)
    assert warnings == []


def test_schema_drift_flags_missing_metric():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-01"], utc=True),
        "source": ["google_trends"],
        "entity": ["Netflix"],
        "metric_name": ["wrong_metric"],
        "value": [42.0],
    })
    warnings = SchemaDriftDetector().check("google_trends", df)
    assert any("Missing expected metrics" in w for w in warnings)


def test_schema_drift_flags_out_of_range():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-01"], utc=True),
        "source": ["google_trends"],
        "entity": ["Netflix"],
        "metric_name": ["search_volume"],
        "value": [150.0],
    })
    warnings = SchemaDriftDetector().check("google_trends", df)
    assert any("outside expected range" in w for w in warnings)
