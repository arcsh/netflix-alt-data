"""Tests for post-collection validation."""

import pandas as pd

from pipeline.collection_validate import infer_collection_stats, validate_collection


def test_infer_collection_stats_from_signals():
    signals = pd.DataFrame({
        "source": ["wikipedia", "google_trends", "wikipedia"],
        "value": [1, 2, 3],
    })
    stats = infer_collection_stats(signals, attempted=5)
    assert stats["succeeded"] == 2
    assert stats["attempted"] == 5
    assert stats["sources"]["wikipedia"]["records"] == 2


def test_validate_collection_warns_on_partial_recommended_source():
    gt = pd.DataFrame({
        "quarter": ["2019Q1"],
        "quarter_start_date": [pd.Timestamp("2019-01-01")],
        "quarter_end_date": [pd.Timestamp("2019-03-31")],
        "earnings_date": [pd.Timestamp("2019-04-16")],
    })
    req_ts = pd.date_range("2019-01-01", periods=10, freq="D", tz="UTC")
    partial_ts = pd.date_range("2023-01-01", periods=10, freq="D", tz="UTC")
    signals = pd.DataFrame({
        "timestamp": list(req_ts) + list(req_ts) + list(partial_ts),
        "source": ["wikipedia"] * 10 + ["google_trends"] * 10 + ["app_reviews"] * 10,
        "entity": ["Netflix"] * 30,
        "metric_name": ["pageviews"] * 10 + ["search_volume"] * 10 + ["review_count"] * 10,
        "value": [100.0] * 30,
    })
    errors = validate_collection(
        signals,
        succeeded_sources={"wikipedia", "google_trends", "app_reviews"},
        ground_truth=gt,
    )
    assert errors == []


def test_validate_collection_passes_with_required_sources():
    gt = pd.DataFrame({
        "quarter": ["2019Q1"],
        "quarter_start_date": [pd.Timestamp("2019-01-01")],
        "quarter_end_date": [pd.Timestamp("2019-03-31")],
        "earnings_date": [pd.Timestamp("2019-04-16")],
    })
    signals = pd.DataFrame({
        "timestamp": pd.date_range("2019-01-01", periods=30, freq="D", tz="UTC"),
        "source": ["wikipedia"] * 15 + ["google_trends"] * 15,
        "entity": ["Netflix"] * 30,
        "metric_name": ["wiki_pageviews"] * 15 + ["search_volume"] * 15,
        "value": [100.0] * 30,
    })
    errors = validate_collection(
        signals,
        succeeded_sources={"wikipedia", "google_trends"},
        ground_truth=gt,
    )
    assert errors == []


def test_validate_collection_fails_without_trends():
    signals = pd.DataFrame({
        "timestamp": pd.date_range("2019-01-01", periods=5, freq="D", tz="UTC"),
        "source": ["wikipedia"] * 5,
        "entity": ["Netflix"] * 5,
        "metric_name": ["wiki_pageviews"] * 5,
        "value": [100.0] * 5,
    })
    errors = validate_collection(signals, succeeded_sources={"wikipedia"})
    assert any("google_trends" in e for e in errors)
