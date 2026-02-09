"""
Honest model evaluation — derived only from measured walk-forward CV metrics
and optional live collection statistics. No simulated subscores.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def evaluate_model_score(
    cv_results: dict,
    collection_stats: Optional[dict] = None,
) -> dict:
    """
    Score the pipeline using only reproducible measurements.

    Forecast dimension (max 75): MAPE and directional accuracy vs documented targets.
    Reliability dimension (max 25): share of configured sources that returned data.
    """
    metrics = cv_results.get("metrics", {})
    mape = float(metrics.get("mape_pct", 100.0))
    dir_acc = float(metrics.get("directional_accuracy_pct", 0.0))
    n_folds = int(metrics.get("n_folds", 0))

    # MAPE: 0% -> 40 pts, 20% -> 0 pts (linear)
    mape_pts = max(0.0, min(40.0, 40.0 * (1.0 - mape / 20.0)))
    # Directional accuracy: 65% -> 35 pts floor, 100% -> 35 pts
    dir_pts = max(0.0, min(35.0, 35.0 * dir_acc / 100.0))
    forecast_score = round(mape_pts + dir_pts, 1)

    reliability_score = 0.0
    if collection_stats:
        attempted = max(collection_stats.get("attempted", 0), 1)
        succeeded = collection_stats.get("succeeded", 0)
        reliability_score = round(25.0 * succeeded / attempted, 1)

    total = round(forecast_score + reliability_score, 1)

    if total >= 75 and mape <= 20 and dir_acc >= 65:
        grade = "Meets research targets"
    elif total >= 50:
        grade = "Partial — useful baseline, room to improve"
    else:
        grade = "Below targets — review features and data coverage"

    return {
        "total": total,
        "grade": grade,
        "dimensions": {
            "forecast_accuracy": {
                "score": forecast_score,
                "max": 75,
                "mape_pct": mape,
                "directional_accuracy_pct": dir_acc,
                "n_folds": n_folds,
            },
            "data_reliability": {
                "score": reliability_score,
                "max": 25,
                "sources_attempted": (collection_stats or {}).get("attempted"),
                "sources_succeeded": (collection_stats or {}).get("succeeded"),
            },
        },
        "targets": {
            "mape_pct_max": 20,
            "directional_accuracy_pct_min": 65,
        },
    }


def source_footprint(signals_df) -> Dict[str, int]:
    """Record counts per source for reporting."""
    if signals_df is None or getattr(signals_df, "empty", True):
        return {}
    return signals_df.groupby("source").size().to_dict()
