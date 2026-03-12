"""Tests for honest model scoring."""

from pipeline.scoring import evaluate_model_score, source_footprint
import pandas as pd


def test_evaluate_model_score_good_forecast():
    cv = {
        "metrics": {
            "mape_pct": 10.0,
            "directional_accuracy_pct": 80.0,
            "n_folds": 11,
        }
    }
    score = evaluate_model_score(cv, {"attempted": 7, "succeeded": 7})
    assert score["total"] > 50
    assert "forecast_accuracy" in score["dimensions"]
    assert score["dimensions"]["data_reliability"]["score"] == 25.0


def test_evaluate_model_score_poor_forecast():
    cv = {"metrics": {"mape_pct": 40.0, "directional_accuracy_pct": 20.0, "n_folds": 5}}
    score = evaluate_model_score(cv)
    assert score["total"] < 50


def test_source_footprint():
    df = pd.DataFrame({
        "source": ["google_trends", "google_trends", "wikipedia"],
        "value": [1, 2, 3],
    })
    fp = source_footprint(df)
    assert fp["google_trends"] == 2
    assert fp["wikipedia"] == 1
