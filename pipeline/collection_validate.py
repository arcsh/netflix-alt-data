"""
Post-collection validation — ensure signals cover the evaluation window.
"""

from __future__ import annotations

import logging
from typing import List

import pandas as pd

from pipeline.utils import get_project_root, load_config

logger = logging.getLogger("alt_data")

REQUIRED_SOURCES = {"wikipedia", "google_trends"}
RECOMMENDED_SOURCES = {"app_reviews", "sec_edgar", "earnings_estimates"}


def infer_collection_stats(
    signals: pd.DataFrame,
    attempted: int,
) -> dict:
    """Derive collection stats from cached/live signals (authoritative for --skip-collect)."""
    sources = sorted(signals["source"].unique())
    return {
        "attempted": attempted,
        "succeeded": len(sources),
        "sources": {
            s: {"status": "ok", "records": int((signals["source"] == s).sum())}
            for s in sources
        },
    }


def validate_collection(
    signals: pd.DataFrame,
    succeeded_sources: set[str],
    ground_truth: pd.DataFrame | None = None,
) -> List[str]:
    """
    Return list of validation errors. Empty list = pass.
    """
    errors: List[str] = []
    settings = load_config("settings.yaml")
    start = pd.Timestamp(settings.get("collection", {}).get("start_date", "2019-01-01"), tz="UTC")

    if signals is None or signals.empty:
        return ["No signals collected"]

    missing_required = REQUIRED_SOURCES - succeeded_sources
    if missing_required:
        errors.append(f"Missing required sources: {sorted(missing_required)}")

    missing_recommended = RECOMMENDED_SOURCES - succeeded_sources
    if missing_recommended:
        logger.warning(f"Missing recommended sources: {sorted(missing_recommended)}")

    gt = ground_truth
    if gt is None:
        gt = pd.read_csv(
            get_project_root() / "data" / "ground_truth" / "nflx_revenue.csv",
            parse_dates=["quarter_start_date", "quarter_end_date", "earnings_date"],
        )

    eval_start = pd.Timestamp(gt["quarter_start_date"].min(), tz="UTC")
    eval_end = pd.Timestamp(gt["earnings_date"].max(), tz="UTC")

    for source in succeeded_sources:
        src_df = signals[signals["source"] == source]
        if src_df.empty:
            errors.append(f"Source {source} succeeded but returned 0 rows")
            continue
        src_min, src_max = src_df["timestamp"].min(), src_df["timestamp"].max()
        strict = source in REQUIRED_SOURCES
        if src_min > eval_start + pd.Timedelta(days=90):
            msg = (
                f"{source}: earliest signal {src_min.date()} after eval start {eval_start.date()}"
            )
            if strict:
                errors.append(msg)
            else:
                logger.warning(f"{msg} (recommended source — partial history OK)")
        if src_max < eval_end - pd.Timedelta(days=180):
            logger.warning(
                f"{source}: latest signal {src_max.date()} may be stale vs eval end {eval_end.date()}"
            )

    if signals["timestamp"].min() > start + pd.Timedelta(days=365):
        errors.append(
            f"Combined signals start {signals['timestamp'].min().date()} — need history from {start.date()}"
        )

    return errors
