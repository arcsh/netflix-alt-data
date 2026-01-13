"""
Google Trends Connector — Weekly search volume via pytrends.
"""

from __future__ import annotations

import random
import time
from datetime import datetime

import pandas as pd

from pipeline.connectors import BaseConnector, ConnectorRegistry
from pipeline.utils import get_all_trends_keywords, load_config


@ConnectorRegistry.register
class GoogleTrendsConnector(BaseConnector):
    name = "google_trends"
    cadence = "daily"

    def __init__(self, config: dict = None):
        super().__init__(config)
        titles_config = load_config("netflix_titles.yaml")
        settings = load_config("settings.yaml")
        collection = settings.get("collection", {})
        self.keywords = self.config.get("keywords", get_all_trends_keywords(titles_config))
        self.start_date = self.config.get("start_date", collection.get("start_date", "2019-01-01"))
        self.end_date = self.config.get("end_date", datetime.now().strftime("%Y-%m-%d"))
        self.sleep_min = self.config.get("sleep_min", collection.get("trends_sleep_min", 3))
        self.sleep_max = self.config.get("sleep_max", collection.get("trends_sleep_max", 8))
        self.retry_max = int(self.config.get("retry_max", collection.get("trends_retry_max", 3)))
        self.backoff_s = int(self.config.get("backoff_s", collection.get("trends_backoff_seconds", 60)))

    def fetch(self) -> pd.DataFrame:
        from pytrends.request import TrendReq

        pytrends = TrendReq(hl="en-US", tz=360, timeout=(10, 25))
        all_records = []

        for i in range(0, len(self.keywords), 5):
            batch = self.keywords[i : i + 5]
            attempt = 0
            while attempt < self.retry_max:
                try:
                    time.sleep(random.uniform(self.sleep_min, self.sleep_max))
                    pytrends.build_payload(batch, timeframe=f"{self.start_date} {self.end_date}")
                    df = pytrends.interest_over_time()
                    if df.empty:
                        self.logger.warning(f"Empty Trends response for batch {batch}")
                        break

                    df = df.drop(columns=["isPartial"], errors="ignore")
                    for kw in df.columns:
                        for date, val in df[kw].items():
                            all_records.append({
                                "timestamp": pd.Timestamp(date, tz="UTC"),
                                "source": self.name,
                                "entity": kw,
                                "metric_name": "search_volume",
                                "value": float(val),
                            })
                    self.logger.info(f"Fetched Trends batch {i // 5 + 1}: {batch}")
                    break
                except Exception as e:
                    attempt += 1
                    if "429" in str(e) and attempt < self.retry_max:
                        self.logger.warning(
                            f"Trends 429 for {batch}. Backoff {self.backoff_s}s "
                            f"(attempt {attempt}/{self.retry_max})"
                        )
                        time.sleep(self.backoff_s)
                    else:
                        self.logger.error(f"Trends failed for {batch}: {e}")
                        raise

        if not all_records:
            raise RuntimeError("No Trends data collected from API")
        return pd.DataFrame(all_records)

    def validate(self, df: pd.DataFrame) -> bool:
        self._validate_schema(df)
        self._validate_null_rate(df)
        if df.empty:
            raise ValueError("Empty DataFrame")
        min_ts = df["timestamp"].min()
        expected = pd.Timestamp(self.start_date, tz="UTC")
        if min_ts > expected + pd.Timedelta(days=60):
            raise ValueError(f"Trends start too late: {min_ts.date()} vs {expected.date()}")
        return True
