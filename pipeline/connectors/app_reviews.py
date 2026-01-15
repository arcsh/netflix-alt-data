"""
App Store Reviews Connector — Android Play Store review volume and ratings.

Maintains an incremental raw-review cache under data/raw/, paginates newest-first
until coverage reaches collection.start_date (or reviews_max_fetch), then emits
daily review_count and review_rating aggregates.
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from pipeline.connectors import BaseConnector, ConnectorRegistry
from pipeline.utils import get_project_root, load_config

DEFAULT_MAX_REVIEWS = 250_000


@ConnectorRegistry.register
class AppReviewsConnector(BaseConnector):
    name = "app_reviews"
    cadence = "daily"

    def __init__(self, config: dict = None):
        super().__init__(config)
        settings = load_config("settings.yaml")
        collection = settings.get("collection", {})
        self.android_app_id = self.config.get("android_app_id", "com.netflix.mediaclient")
        self.max_reviews = int(
            self.config.get("max_reviews", collection.get("reviews_max_fetch", DEFAULT_MAX_REVIEWS))
        )
        self.incremental_max = int(
            self.config.get("incremental_max", collection.get("reviews_incremental_max", 5000))
        )
        self.start_date = pd.Timestamp(
            self.config.get("start_date", collection.get("start_date", "2019-01-01")),
            tz="UTC",
        )
        self.cache_path = get_project_root() / "data" / "raw" / "app_reviews_raw_cache.parquet"

    def fetch(self) -> pd.DataFrame:
        raw_df = self._load_or_fetch_raw()
        raw_df = raw_df[raw_df["at"] >= self.start_date]
        if raw_df.empty:
            raise RuntimeError(
                f"No reviews on or after {self.start_date.date()}. "
                f"Raise collection.reviews_max_fetch (current {self.max_reviews}) and re-run."
            )

        daily = self._aggregate_daily(raw_df)
        records = self._daily_to_records(daily)
        out = pd.DataFrame(records)

        self.logger.info(
            f"App reviews: {len(raw_df)} raw → {len(daily)} daily buckets "
            f"({out['timestamp'].min().date()} → {out['timestamp'].max().date()})"
        )
        return out

    def _load_or_fetch_raw(self) -> pd.DataFrame:
        cached = self._read_cache()
        fetched = self._paginate_reviews()
        merged = self._merge_raw(cached, fetched)
        self._write_cache(merged)
        return merged

    def _read_cache(self) -> pd.DataFrame:
        if not self.cache_path.exists():
            return pd.DataFrame(columns=["review_id", "at", "score"])
        df = pd.read_parquet(self.cache_path)
        df["at"] = pd.to_datetime(df["at"], utc=True)
        return df

    def _write_cache(self, df: pd.DataFrame) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.sort_values("at").to_parquet(self.cache_path, index=False)

    def _merge_raw(self, cached: pd.DataFrame, fetched: list[dict]) -> pd.DataFrame:
        if not fetched:
            return cached

        rows = []
        for r in fetched:
            at = pd.Timestamp(r.get("at", datetime.now()), tz="UTC")
            content = str(r.get("content", ""))
            rid = r.get("reviewId") or hashlib.sha1(f"{at.isoformat()}:{content[:80]}".encode()).hexdigest()[:16]
            rows.append({"review_id": rid, "at": at, "score": float(r.get("score", 3))})

        new_df = pd.DataFrame(rows)
        if cached.empty:
            return new_df.drop_duplicates("review_id")

        merged = pd.concat([cached, new_df], ignore_index=True).drop_duplicates("review_id")
        return merged.sort_values("at").reset_index(drop=True)

    def _paginate_reviews(self) -> list[dict]:
        from google_play_scraper import reviews, Sort

        cached = self._read_cache()
        oldest_cached = cached["at"].min() if not cached.empty else None

        if oldest_cached is not None and oldest_cached <= self.start_date:
            self.logger.info(f"Review cache covers back to {oldest_cached.date()} — skipping fetch")
            return []

        session_budget = self.max_reviews if cached.empty else min(self.max_reviews, self.incremental_max)
        target = max(0, session_budget - len(cached))
        if target <= 0:
            self.logger.info(f"Review cache has {len(cached)} rows — skipping incremental fetch")
            return []
        all_reviews: list[dict] = []
        token = None
        page = 0

        while len(all_reviews) < target:
            page += 1
            batch, token = reviews(
                self.android_app_id,
                lang="en",
                country="us",
                sort=Sort.NEWEST,
                count=200,
                continuation_token=token,
            )
            if not batch:
                break

            all_reviews.extend(batch)
            oldest = min(r.get("at", datetime.now()) for r in batch)
            oldest_ts = pd.Timestamp(oldest, tz="UTC")
            self.logger.info(
                f"Review page {page}: +{len(batch)} (session {len(all_reviews)}, oldest {oldest_ts.date()})"
            )

            if oldest_ts <= self.start_date:
                break
            if token is None:
                break
            time.sleep(0.6)

        return all_reviews

    @staticmethod
    def _aggregate_daily(raw_df: pd.DataFrame) -> pd.DataFrame:
        df = raw_df.copy()
        df["day"] = df["at"].dt.floor("D")
        return df.groupby("day").agg(
            review_count=("score", "count"),
            review_rating=("score", "mean"),
        ).reset_index()

    @staticmethod
    def _daily_to_records(daily: pd.DataFrame) -> list[dict]:
        records = []
        for _, row in daily.iterrows():
            ts = pd.Timestamp(row["day"])
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            records.append({
                "timestamp": ts,
                "source": "app_reviews",
                "entity": "NFLX",
                "metric_name": "review_count",
                "value": float(row["review_count"]),
            })
            records.append({
                "timestamp": ts,
                "source": "app_reviews",
                "entity": "NFLX",
                "metric_name": "review_rating",
                "value": round(float(row["review_rating"]), 3),
            })
        return records

    def validate(self, df: pd.DataFrame) -> bool:
        self._validate_schema(df)
        self._validate_null_rate(df)
        if df.empty:
            raise ValueError("Empty review DataFrame")

        counts = df[df["metric_name"] == "review_count"]
        if counts.empty:
            raise ValueError("No review_count metrics in output")

        min_ts = counts["timestamp"].min()
        eval_start = pd.Timestamp(
            load_config("settings.yaml").get("collection", {}).get("start_date", "2019-01-01"),
            tz="UTC",
        )
        if min_ts > eval_start + pd.Timedelta(days=730):
            self.logger.warning(
                f"Review history shallow: earliest {min_ts.date()}, target {eval_start.date()}. "
                f"Increase reviews_max_fetch ({self.max_reviews}) for deeper backfill."
            )
        return True
