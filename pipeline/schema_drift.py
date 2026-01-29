"""
Schema Drift Detector ().

Monitors each connector's output schema against expected baselines.
Alerts when a source's schema changes unexpectedly.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger("alt_data")

# Expected schemas per connector
EXPECTED_SCHEMAS = {
    "google_trends": {
        "required_metrics": ["search_volume"],
        "value_range": (0, 100),
        "entity_pattern": "string",
    },
    "wikipedia": {
        "required_metrics": ["wiki_pageviews"],
        "value_range": None,
    },
    "reddit": {
        "required_metrics": ["mention_count", "sentiment_score", "comment_count"],
        "value_range": None,  # varies by metric
    },
    "twitter": {
        "required_metrics": ["mention_velocity", "retweet_count"],
        "value_range": None,
    },
    "app_reviews": {
        "required_metrics": ["review_count", "review_rating"],
        "value_range": None,
    },
    "similarweb": {
        "required_metrics": ["monthly_visits"],
        "value_range": None,
    },
    "torrent": {
        "required_metrics": ["torrent_seeders"],
        "value_range": None,
    },
    "linkedin": {
        "required_metrics": ["total_job_postings"],
        "value_range": None,
    },
    "sec_edgar": {
        "required_metrics": ["filing_10q", "reported_revenue"],
        "value_range": None,
    },
    "imdb_rt": {
        "required_metrics": ["imdb_rating", "imdb_votes"],
        "value_range": None,
    },
    "earnings_estimates": {
        "required_metrics": ["consensus_eps"],
        "value_range": None,
    },
}


class SchemaDriftDetector:
    """Detects unexpected schema changes in connector output."""

    def __init__(self, baseline_path: Optional[Path] = None):
        self.baseline_path = baseline_path
        self.drift_log = []

    def check(self, source: str, df: pd.DataFrame) -> list:
        """
        Check a connector's output for schema drift.

        Returns list of drift warnings (empty = no drift).
        """
        warnings = []

        if source not in EXPECTED_SCHEMAS:
            warnings.append(f"[{source}] Unknown source — no baseline schema")
            return warnings

        expected = EXPECTED_SCHEMAS[source]

        # Check required columns
        required_cols = {"timestamp", "source", "metric_name", "value", "entity"}
        actual_cols = set(df.columns)
        missing = required_cols - actual_cols
        if missing:
            warnings.append(f"[{source}] Missing required columns: {missing}")

        # Check required metrics
        if "metric_name" in df.columns:
            actual_metrics = set(df["metric_name"].unique())
            expected_metrics = set(expected.get("required_metrics", []))
            missing_metrics = expected_metrics - actual_metrics
            if missing_metrics:
                warnings.append(f"[{source}] Missing expected metrics: {missing_metrics}")

            # Check for new unexpected metrics
            new_metrics = actual_metrics - expected_metrics
            if new_metrics:
                warnings.append(f"[{source}] New metrics detected: {new_metrics}")

        # Check value range if specified
        value_range = expected.get("value_range")
        if value_range and "value" in df.columns:
            lo, hi = value_range
            out_of_range = ((df["value"] < lo) | (df["value"] > hi)).sum()
            if out_of_range > 0:
                pct = out_of_range / len(df) * 100
                warnings.append(f"[{source}] {out_of_range} values ({pct:.1f}%) outside expected range [{lo}, {hi}]")

        # Check null rate
        if "value" in df.columns:
            null_pct = df["value"].isna().mean() * 100
            if null_pct > 5:
                warnings.append(f"[{source}] High null rate: {null_pct:.1f}%")

        # Check data types
        if "value" in df.columns and not pd.api.types.is_numeric_dtype(df["value"]):
            warnings.append(f"[{source}] 'value' column is not numeric: {df['value'].dtype}")

        # Log results
        for w in warnings:
            logger.warning(f"SCHEMA DRIFT: {w}")
            self.drift_log.append({
                "timestamp": datetime.now().isoformat(),
                "source": source,
                "warning": w,
            })

        if not warnings:
            logger.info(f"[{source}] Schema check passed — no drift detected")

        return warnings

    def get_drift_summary(self) -> dict:
        """Return summary of all drift detections."""
        return {
            "total_warnings": len(self.drift_log),
            "sources_with_drift": list(set(d["source"] for d in self.drift_log)),
            "details": self.drift_log,
        }

    def save_report(self, output_path: Path):
        """Save drift report as JSON."""
        with open(output_path, "w") as f:
            json.dump(self.get_drift_summary(), f, indent=2)
        logger.info(f"Schema drift report saved → {output_path}")
