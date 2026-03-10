"""Tests for docs publishing."""

import json
from pathlib import Path

from pipeline.publish import publish_docs
from pipeline.scoring import evaluate_model_score


def test_publish_docs_writes_metrics(tmp_path, monkeypatch):
    root = tmp_path
    docs = root / "docs"
    results = root / "results"
    docs.mkdir()
    results.mkdir()

    monkeypatch.setattr("pipeline.publish.get_project_root", lambda: root)

    cv = {
        "target": "revenue_usd_m",
        "metrics": {
            "mape_pct": 12.0,
            "directional_accuracy_pct": 70.0,
            "rmse_usd_m": 500.0,
            "mae_usd_m": 400.0,
            "n_folds": 10,
        },
    }
    stats = {"attempted": 7, "succeeded": 5}
    signals = __import__("pandas").DataFrame({
        "source": ["google_trends", "wikipedia"],
        "value": [1, 2],
    })

    path = publish_docs(cv, stats, signals)
    assert path.exists()
    payload = json.loads(path.read_text())
    assert payload["mape_pct"] == 12.0
    assert payload["primary_metric"] == "alt_only"
    assert payload["source_footprint"]["google_trends"] == 1
    assert (results / "model_score.json").exists()


def test_publish_docs_writes_limitations(tmp_path, monkeypatch):
    root = tmp_path
    docs = root / "docs"
    results = root / "results"
    docs.mkdir()
    results.mkdir()
    monkeypatch.setattr("pipeline.publish.get_project_root", lambda: root)

    cv = {
        "target": "revenue_usd_m",
        "metrics": {
            "mape_pct": 18.0,
            "directional_accuracy_pct": 60.0,
            "rmse_usd_m": 500.0,
            "mae_usd_m": 400.0,
            "n_folds": 8,
        },
        "ablation_summary": {
            "alt_only_mape_pct": 18.0,
            "baseline_mape_pct": 10.0,
            "full_mape_pct": 12.0,
        },
        "feature_coverage": {"avg_coverage_pct": 35.0, "total_quarters": 23},
    }
    path = publish_docs(cv, {"attempted": 5, "succeeded": 4}, None)
    payload = json.loads(path.read_text())
    assert payload["limitations"]
    assert any("baseline" in x.lower() for x in payload["limitations"])


def test_evaluate_model_score_without_collection_stats():
    cv = {"metrics": {"mape_pct": 15.0, "directional_accuracy_pct": 75.0, "n_folds": 8}}
    score = evaluate_model_score(cv)
    assert score["dimensions"]["data_reliability"]["score"] == 0.0
