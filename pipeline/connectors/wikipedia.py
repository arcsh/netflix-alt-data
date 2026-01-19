"""
Wikipedia Connector — Pageviews per title and brand article.
"""

import time
from datetime import datetime

import pandas as pd
import requests

from pipeline.connectors import BaseConnector, ConnectorRegistry
from pipeline.utils import get_all_wiki_articles, load_config


@ConnectorRegistry.register
class WikipediaConnector(BaseConnector):
    name = "wikipedia"
    cadence = "monthly"

    def __init__(self, config: dict = None):
        super().__init__(config)
        settings = load_config("settings.yaml")
        titles_config = load_config("netflix_titles.yaml")
        self.articles = self.config.get("articles", get_all_wiki_articles(titles_config))
        self.sleep = self.config.get("sleep", settings.get("collection", {}).get("wiki_sleep", 0.5))
        self.start_date = self.config.get("start_date", "2019010100")
        self.end_date = self.config.get("end_date", datetime.now().strftime("%Y%m%d00"))

    def fetch(self) -> pd.DataFrame:
        """Fetch historical Wikipedia pageviews for configured articles."""
        from pipeline.utils import http_user_agent

        headers = {"User-Agent": http_user_agent("wikipedia")}
        base = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"
        records = []

        for article in self.articles:
            url = (
                f"{base}/en.wikipedia/all-access/user/{article}/daily/"
                f"{self.start_date[:8]}/{self.end_date[:8]}"
            )
            try:
                time.sleep(self.sleep)
                resp = requests.get(url, headers=headers, timeout=30)
                if resp.status_code != 200:
                    self.logger.warning(f"Wikipedia {resp.status_code} for '{article}'")
                    continue
                for item in resp.json().get("items", []):
                    ts_str = item.get("timestamp", "")
                    if not ts_str:
                        continue
                    ts = pd.Timestamp(f"{ts_str[:4]}-{ts_str[4:6]}-{ts_str[6:8]}", tz="UTC")
                    records.append({
                        "timestamp": ts,
                        "source": self.name,
                        "entity": article.replace("_", " "),
                        "metric_name": "wiki_pageviews",
                        "value": float(item.get("views", 0)),
                    })
                self.logger.info(f"Wikipedia '{article}': {len(records)} cumulative records")
            except Exception as e:
                self.logger.warning(f"Wikipedia fetch failed for '{article}': {e}")

        if not records:
            raise RuntimeError("No Wikipedia data collected")
        return pd.DataFrame(records)

    def validate(self, df: pd.DataFrame) -> bool:
        self._validate_schema(df)
        return True
