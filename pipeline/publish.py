"""Publish pipeline artifacts to the GitHub Pages docs directory."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pipeline.scoring import evaluate_model_score, source_footprint
from pipeline.utils import get_project_root


def build_limitations(
    metrics: dict,
    ablation: dict,
    coverage: dict,
    collection_stats: dict | None,
) -> list[str]:
    """Auto-generated honest limitations for docs and dashboards."""
    notes: list[str] = []

    n_folds = int(metrics.get("n_folds") or 0)
    if n_folds < 10:
        notes.append(f"Small walk-forward sample ({n_folds} folds) — high variance on MAPE.")

    alt_mape = ablation.get("alt_only_mape_pct")
    base_mape = ablation.get("baseline_mape_pct")
    if alt_mape is not None and base_mape is not None and base_mape < alt_mape:
        notes.append(
            f"Autoregressive baseline MAPE ({base_mape:.1f}%) beats alt-only ({alt_mape:.1f}%) — "
            "alt signals are supplementary, not dominant."
        )

    dir_acc = float(metrics.get("directional_accuracy_pct") or 0)
    if dir_acc < 65:
        notes.append(f"Directional accuracy {dir_acc:.0f}% is below the 65% research target.")

    avg_cov = float(coverage.get("avg_coverage_pct") or 0)
    if avg_cov < 50:
        notes.append(f"Sparse alt-feature coverage ({avg_cov:.0f}% avg non-zero quarters).")

    if collection_stats:
        attempted = collection_stats.get("attempted", 0)
        succeeded = collection_stats.get("succeeded", 0)
        if attempted and succeeded < attempted:
            notes.append(f"Collection succeeded for {succeeded}/{attempted} configured sources.")

    notes.append("N≈23 quarterly observations — correlation ≠ causation; not for trading.")
    return notes


def publish_docs(
    cv_results: dict,
    collection_stats: dict | None = None,
    signals_df=None,
) -> Path:
    """
    Copy charts + write metrics.json for the static docs site.
    Primary metrics = alt_only walk-forward CV (see ablation_summary).
    """
    root = get_project_root()
    docs = root / "docs"
    results = root / "results"
    docs.mkdir(parents=True, exist_ok=True)

    score = evaluate_model_score(cv_results, collection_stats)
    metrics = cv_results.get("metrics", {})
    footprint = source_footprint(signals_df)
    ablation = cv_results.get("ablation_summary", {})
    coverage = cv_results.get("feature_coverage", {})

    payload = {
        "mape_pct": metrics.get("mape_pct"),
        "directional_accuracy_pct": metrics.get("directional_accuracy_pct"),
        "rmse_usd_m": metrics.get("rmse_usd_m"),
        "mae_usd_m": metrics.get("mae_usd_m"),
        "n_folds": metrics.get("n_folds"),
        "model_score": score,
        "source_footprint": footprint,
        "collection_stats": collection_stats or {},
        "target": cv_results.get("target", "revenue_usd_m"),
        "primary_metric": "alt_only",
        "ablation_summary": ablation,
        "feature_coverage": coverage,
        "limitations": build_limitations(metrics, ablation, coverage, collection_stats),
    }

    with open(docs / "metrics.json", "w") as f:
        json.dump(payload, f, indent=2)

    with open(results / "model_score.json", "w") as f:
        json.dump(score, f, indent=2)

    with open(results / "score.json", "w") as f:
        json.dump(score, f, indent=2)

    for name in (
        "predicted_vs_actual_revenue_usd_m.png",
        "feature_importance_revenue_usd_m.png",
        "backtest_scorecard.png",
        "predicted_vs_actual.png",
        "feature_importance.png",
    ):
        src = results / name
        if src.exists():
            shutil.copy2(src, docs / name)

    return docs / "metrics.json"
