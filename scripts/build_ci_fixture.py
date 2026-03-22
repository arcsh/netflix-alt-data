#!/usr/bin/env python3
"""
Build CI fixture from the best available local signal files.

Prefers data/raw/all_signals.parquet; falls back to merging partial collects.
Requires Wikipedia + Google Trends rows for a representative fixture.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from pipeline.utils import get_project_root, setup_logging

logger = setup_logging()
REQUIRED = {"wikipedia", "google_trends"}


def main() -> int:
    root = get_project_root()
    raw = root / "data" / "raw"
    dst = root / "tests" / "fixtures" / "sample_signals.parquet"

    candidates = [
        raw / "all_signals.parquet",
        raw / "partial_signals.parquet",
    ]

    frames = []
    for path in candidates:
        if path.exists():
            df = pd.read_parquet(path)
            frames.append(df)
            logger.info(f"Loaded {path.name}: {len(df)} rows, sources={sorted(df.source.unique())}")

    if not frames:
        logger.error("No signal parquet found under data/raw/. Run collection first.")
        return 1

    combined = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["timestamp", "source", "entity", "metric_name", "value"]
    )

    present = set(combined["source"].unique())
    missing = REQUIRED - present
    if missing:
        logger.error(f"Fixture missing required sources: {sorted(missing)}")
        return 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(dst, index=False)
    logger.info(f"Wrote CI fixture → {dst} ({len(combined)} rows, {combined['timestamp'].min()} → {combined['timestamp'].max()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
