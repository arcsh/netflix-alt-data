"""
Walk-forward ablation + feature coverage reporting.

Separates alt-data signal from autoregressive/market baselines so metrics
are not inflated by revenue lags alone.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from pipeline.train import TARGET_COLS, get_feature_columns, walk_forward_cv
from pipeline.utils import load_config

# Known pre-earnings fundamentals / market anchors — not alt-data
BASELINE_FEATURES = {
    "year",
    "quarter_num",
    "revenue_lag_1q",
    "revenue_lag_4q",
    "consensus_divergence",
    "nflx_stock_close_mean",
    "nflx_consensus_revenue",
    "nflx_consensus_eps",
}

ALT_DATA_PREFIXES = ("nflx_", "title_")


def alt_data_feature_columns(df: pd.DataFrame) -> List[str]:
    """All model features except autoregressive / market baseline columns."""
    return [c for c in get_feature_columns(df) if c not in BASELINE_FEATURES]


def baseline_feature_columns(df: pd.DataFrame) -> List[str]:
    cols = get_feature_columns(df)
    return [c for c in cols if c in BASELINE_FEATURES]


def active_alt_feature_columns(
    df: pd.DataFrame,
    min_coverage_pct: float = 20.0,
) -> List[str]:
    """Alt columns with enough non-zero quarters to be usable in CV."""
    alt_cols = alt_data_feature_columns(df)
    if not alt_cols:
        return []
    active = []
    for col in alt_cols:
        nz = int((df[col].fillna(0) != 0).sum())
        pct = 100.0 * nz / len(df) if len(df) else 0.0
        if pct >= min_coverage_pct:
            active.append(col)
    if not active:
        active = [c for c in alt_cols if df[c].fillna(0).abs().sum() > 0]
    return active


def feature_coverage_report(features_df: pd.DataFrame) -> dict:
    """Non-zero quarter counts per alt-data column."""
    alt_cols = alt_data_feature_columns(features_df)
    total = len(features_df)
    columns = {}
    for col in alt_cols:
        nz = int((features_df[col].fillna(0) != 0).sum())
        columns[col] = {
            "non_zero_quarters": nz,
            "total_quarters": total,
            "coverage_pct": round(100.0 * nz / total, 1) if total else 0.0,
        }
    avg_cov = (
        sum(c["coverage_pct"] for c in columns.values()) / len(columns)
        if columns
        else 0.0
    )
    return {
        "alt_columns": columns,
        "avg_coverage_pct": round(avg_cov, 1),
        "quarters_with_any_alt_signal": int(
            (features_df[alt_cols].fillna(0).abs().sum(axis=1) > 0).sum()
        )
        if alt_cols
        else 0,
        "total_quarters": total,
    }


def run_ablation_cv(
    df: pd.DataFrame,
    target_col: str,
    min_train: int = 8,
    ensemble_weights: dict | None = None,
) -> Dict[str, dict]:
    """
    Run three walk-forward evaluations:
      - alt_only: alternative data signals only (primary research metric)
      - baseline: lags + market + temporal anchors
      - full: alt + baseline (operational forecast)
    """
    all_cols = get_feature_columns(df)
    settings = load_config("settings.yaml")
    min_cov = float(settings.get("cv", {}).get("min_alt_coverage_pct", 20.0))
    alt_cols = active_alt_feature_columns(df, min_cov)
    base_cols = baseline_feature_columns(df)

    if not alt_cols:
        raise ValueError("No alt-data feature columns found")

    results = {}

    results["alt_only"] = walk_forward_cv(
        df,
        target_col,
        min_train,
        use_ensemble=True,
        ensemble_weights=ensemble_weights,
        feature_cols=alt_cols,
    )
    results["alt_only"]["model_variant"] = "alt_only"
    results["alt_only"]["feature_count"] = len(alt_cols)

    if base_cols:
        results["baseline"] = walk_forward_cv(
            df,
            target_col,
            min_train,
            use_ensemble=True,
            ensemble_weights=ensemble_weights,
            feature_cols=base_cols,
        )
        results["baseline"]["model_variant"] = "baseline"
        results["baseline"]["feature_count"] = len(base_cols)

    results["full"] = walk_forward_cv(
        df,
        target_col,
        min_train,
        use_ensemble=True,
        ensemble_weights=ensemble_weights,
        feature_cols=all_cols,
    )
    results["full"]["model_variant"] = "full"
    results["full"]["feature_count"] = len(all_cols)

    alt_mape = results["alt_only"]["metrics"]["mape_pct"]
    base_mape = results.get("baseline", {}).get("metrics", {}).get("mape_pct")
    full_mape = results["full"]["metrics"]["mape_pct"]

    alt_dir = results["alt_only"]["metrics"]["directional_accuracy_pct"]
    base_dir = results.get("baseline", {}).get("metrics", {}).get("directional_accuracy_pct")
    full_dir = results["full"]["metrics"]["directional_accuracy_pct"]

    results["summary"] = {
        "primary_metric": "alt_only",
        "alt_feature_count": len(alt_cols),
        "min_alt_coverage_pct": min_cov,
        "alt_only_mape_pct": alt_mape,
        "baseline_mape_pct": base_mape,
        "full_mape_pct": full_mape,
        "alt_only_dir_pct": alt_dir,
        "baseline_dir_pct": base_dir,
        "full_dir_pct": full_dir,
        "alt_only_rmse_usd_m": results["alt_only"]["metrics"]["rmse_usd_m"],
        "full_rmse_usd_m": results["full"]["metrics"]["rmse_usd_m"],
        "alt_vs_baseline_mape_delta": round(base_mape - alt_mape, 2) if base_mape is not None else None,
        "full_vs_alt_mape_delta": round(alt_mape - full_mape, 2),
    }

    return results
