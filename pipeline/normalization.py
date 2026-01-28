"""
Normalization Pipeline (DSD Section 3.2).

Handles:
  - UTC timestamp conversion
  - Rolling 90-day z-score normalization
  - Entity name canonicalization
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("alt_data")

# Entity canonicalization lookup — maps variant names to canonical names
ENTITY_CANON = {
    # Show titles
    "Squid Game: Season 2": "Squid Game",
    "Squid Game Season 2": "Squid Game",
    "squid game": "Squid Game",
    "Wednesday Season 2": "Wednesday",
    "wednesday": "Wednesday",
    "Stranger Things 5": "Stranger Things",
    "Stranger Things Season 5": "Stranger Things",
    "stranger things": "Stranger Things",
    "bridgerton": "Bridgerton",
    "Bridgerton Season 3": "Bridgerton",
    "baby reindeer": "Baby Reindeer",
    "one piece": "One Piece",
    "One Piece Live Action": "One Piece",
    # Company
    "netflix": "NFLX",
    "Netflix": "NFLX",
    "Netflix Inc": "NFLX",
    "Netflix, Inc.": "NFLX",
    "NETFLIX INC": "NFLX",
}


def canonicalize_entities(df: pd.DataFrame) -> pd.DataFrame:
    """Apply entity name canonicalization to prevent duplicates."""
    if "entity" in df.columns:
        df["entity"] = df["entity"].map(lambda x: ENTITY_CANON.get(x, x))
    return df


def convert_to_utc(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all timestamps are UTC."""
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def zscore_normalize(df: pd.DataFrame, window_days: int = 90) -> pd.DataFrame:
    """
    Apply rolling z-score normalization within a 90-day window.

    For each (source, entity, metric_name) group, compute:
        value_norm = (value - rolling_mean) / rolling_std

    This normalizes signals to a common scale while preserving temporal dynamics.
    """
    if df.empty:
        df["value_norm"] = pd.Series(dtype=float)
        return df

    df = df.sort_values("timestamp")

    def _zscore_group(group):
        group = group.sort_values("timestamp").copy()
        # rolling on= requires DataFrame context, not Series
        group = group.set_index("timestamp")
        rolling = group["value"].rolling(window=f"{window_days}D", min_periods=5)
        mean = rolling.mean()
        std = rolling.std()
        std = std.replace(0, np.nan)  # avoid division by zero
        group["value_norm"] = (group["value"] - mean) / std
        group["value_norm"] = group["value_norm"].fillna(0)
        group = group.reset_index()
        return group

    df = df.groupby(["source", "entity", "metric_name"], group_keys=False).apply(_zscore_group)
    return df


def normalize_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Full normalization pipeline: UTC → canonicalize → z-score."""
    logger.info(f"Normalizing {len(df)} signal records...")
    df = convert_to_utc(df)
    df = canonicalize_entities(df)
    df = zscore_normalize(df)
    n_entities = df["entity"].nunique() if "entity" in df.columns else 0
    n_metrics = df["metric_name"].nunique() if "metric_name" in df.columns else 0
    logger.info(f"Normalized: {len(df)} records, {n_entities} entities, {n_metrics} metrics")
    return df
