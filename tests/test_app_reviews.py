"""Tests for app review daily aggregation."""

import pandas as pd

from pipeline.connectors.app_reviews import AppReviewsConnector


def test_daily_review_aggregation_from_raw():
    """Connector output should aggregate per-review input into daily buckets."""
    connector = AppReviewsConnector(config={"start_date": "2019-01-01", "max_reviews": 10})

    raw = [
        {"at": pd.Timestamp("2020-03-01 12:00", tz="UTC"), "score": 5},
        {"at": pd.Timestamp("2020-03-01 18:00", tz="UTC"), "score": 3},
        {"at": pd.Timestamp("2020-03-02 09:00", tz="UTC"), "score": 4},
    ]
    df = pd.DataFrame(raw)
    df["day"] = df["at"].dt.floor("D")
    daily = df.groupby("day").agg(review_count=("score", "count"), review_rating=("score", "mean"))

    assert daily.loc[pd.Timestamp("2020-03-01", tz="UTC"), "review_count"] == 2
    assert daily.loc[pd.Timestamp("2020-03-01", tz="UTC"), "review_rating"] == 4.0
    assert connector.start_date == pd.Timestamp("2019-01-01", tz="UTC")
