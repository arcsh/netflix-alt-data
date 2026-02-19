"""End-to-end smoke test mirroring CI (no live collection)."""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from pipeline.utils import get_project_root


@pytest.fixture
def seeded_pipeline(tmp_path, monkeypatch):
    """Run pipeline in isolated tree with CI fixture."""
    root = tmp_path
    for sub in ("data/raw", "data/processed", "results", "docs", "models"):
        (root / sub).mkdir(parents=True)

    fixture = get_project_root() / "tests" / "fixtures" / "sample_signals.parquet"
    if not fixture.exists():
        pytest.skip("CI fixture missing")

    shutil.copy(fixture, root / "data" / "raw" / "all_signals.parquet")
    # copy static site sources
    for name in ("index.html", "script.js", "styles.css"):
        src = get_project_root() / "docs" / name
        if src.exists():
            shutil.copy(src, root / "docs" / name)

    monkeypatch.setattr("pipeline.utils.get_project_root", lambda: root)
    monkeypatch.setattr("pipeline.publish.get_project_root", lambda: root)
    monkeypatch.setattr("pipeline.train.get_project_root", lambda: root)
    monkeypatch.setattr("pipeline.features.get_project_root", lambda: root)
    monkeypatch.setattr("pipeline.collection_validate.get_project_root", lambda: root)

    gt_src = get_project_root() / "data" / "ground_truth" / "nflx_revenue.csv"
    gt_dst = root / "data" / "ground_truth" / "nflx_revenue.csv"
    gt_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(gt_src, gt_dst)

    cfg_src = get_project_root() / "config"
    cfg_dst = root / "config"
    cfg_dst.mkdir(parents=True, exist_ok=True)
    for f in cfg_src.glob("*.yaml"):
        shutil.copy(f, cfg_dst / f.name)

    import run_pipeline

    monkeypatch.setattr(run_pipeline, "ensure_dirs", lambda: None)
    monkeypatch.setattr(
        "sys.argv",
        ["run_pipeline.py", "--skip-collect"],
    )

    return root


def test_pipeline_skip_collect_produces_artifacts(seeded_pipeline):
    import run_pipeline

    run_pipeline.main()

    root = seeded_pipeline
    assert (root / "results" / "cv_results.json").exists()
    assert (root / "results" / "model_score.json").exists()
    assert (root / "results" / "feature_coverage.json").exists()
    assert (root / "data" / "processed" / "features.parquet").exists()
    assert (root / "docs" / "metrics.json").exists()
    assert (root / "docs" / "predicted_vs_actual_revenue_usd_m.png").exists()
    assert (root / "results" / "alerts.json").exists()

    alerts = json.loads((root / "results" / "alerts.json").read_text())
    assert "alerts" in alerts
    assert "summary" in alerts

    metrics = json.loads((root / "docs" / "metrics.json").read_text())
    assert metrics["primary_metric"] == "alt_only"
    ab = metrics["ablation_summary"]
    assert "full_dir_pct" in ab
    assert "baseline_mape_pct" in ab
    assert "limitations" in metrics and len(metrics["limitations"]) >= 1

    features = pd.read_parquet(root / "data" / "processed" / "features.parquet")
    dead = ["nflx_hiring_signal", "nflx_web_traffic", "nflx_torrent_demand"]
    for col in dead:
        assert col not in features.columns, f"inactive column still present: {col}"
