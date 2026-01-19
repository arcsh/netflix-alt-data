"""
Twitter/X Connector — Brand mention velocity .

Signal: Title + brand mention velocity
Cadence: Real-time (batched daily)
Access: Rapid API / scraping
Quality: Low–Medium
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd

from pipeline.connectors import BaseConnector, ConfigurationError, ConnectorRegistry


@ConnectorRegistry.register
class TwitterConnector(BaseConnector):
    name = "twitter"
    cadence = "daily"

    def __init__(self, config: dict = None):
        super().__init__(config)
        self.api_key = self.config.get("api_key", os.environ.get("RAPIDAPI_KEY", ""))
        self.start_date = self.config.get("start_date", "2019-01-01")
        self.end_date = self.config.get("end_date", datetime.now().strftime("%Y-%m-%d"))

    def fetch(self) -> pd.DataFrame:
        if not self.api_key:
            raise ConfigurationError("Twitter/X API key not configured (RAPIDAPI_KEY)")

        import requests

        headers = {
            "X-RapidAPI-Key": self.api_key,
            "X-RapidAPI-Host": "twitter-api45.p.rapidapi.com",
        }
        records = []

        # Search for Netflix mentions
        url = "https://twitter-api45.p.rapidapi.com/search.php"
        params = {"query": "Netflix", "search_type": "Latest"}
        resp = requests.get(url, headers=headers, params=params, timeout=30)

        if resp.status_code == 200:
            data = resp.json()
            for tweet in data.get("timeline", []):
                created = pd.Timestamp(tweet.get("created_at", datetime.now().isoformat()), tz="UTC")
                records.append({
                    "timestamp": created,
                    "source": self.name,
                    "entity": "NFLX",
                    "metric_name": "mention_velocity",
                    "value": 1.0,
                })
                records.append({
                    "timestamp": created,
                    "source": self.name,
                    "entity": "NFLX",
                    "metric_name": "retweet_count",
                    "value": float(tweet.get("retweet_count", 0)),
                })

        if not records:
            raise RuntimeError("No Twitter data collected")
        return pd.DataFrame(records)

    def validate(self, df: pd.DataFrame) -> bool:
        self._validate_schema(df)
        return True
