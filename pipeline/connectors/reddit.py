"""
Reddit Connector — Sentiment and title mention tracking .

Signal: Sentiment, title mentions
Cadence: Real-time (batched daily)
Access: Reddit API (PRAW)
Quality: Medium
"""

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from pipeline.connectors import BaseConnector, ConfigurationError, ConnectorRegistry


@ConnectorRegistry.register
class RedditConnector(BaseConnector):
    name = "reddit"
    cadence = "daily"

    SUBREDDITS = ["netflix", "television"]
    SEARCH_TERMS = ["Netflix", "subscribe", "cancel", "new show", "recommendation"]

    def __init__(self, config: dict = None):
        super().__init__(config)
        self.client_id = self.config.get("client_id", os.environ.get("REDDIT_CLIENT_ID", ""))
        self.client_secret = self.config.get("client_secret", os.environ.get("REDDIT_CLIENT_SECRET", ""))
        self.user_agent = self.config.get("user_agent", os.environ.get("REDDIT_USER_AGENT", "altdata/1.0"))
        self.start_date = self.config.get("start_date", "2019-01-01")
        self.end_date = self.config.get("end_date", datetime.now().strftime("%Y-%m-%d"))

    def fetch(self) -> pd.DataFrame:
        if not self.client_id or not self.client_secret:
            raise ConfigurationError("Reddit API credentials not configured (REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET)")

        import praw
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        reddit = praw.Reddit(
            client_id=self.client_id,
            client_secret=self.client_secret,
            user_agent=self.user_agent,
        )
        analyzer = SentimentIntensityAnalyzer()
        records = []

        for sub_name in self.SUBREDDITS:
            subreddit = reddit.subreddit(sub_name)
            # Fetch recent posts (API limits to ~1000 most recent)
            posts = list(subreddit.search("Netflix", sort="new", time_filter="all", limit=1000))
            if not posts:
                continue
            
            for post in posts:
                created = datetime.utcfromtimestamp(post.created_utc)
                text = f"{post.title} {post.selftext[:500] if post.selftext else ''}"
                sentiment_score = analyzer.polarity_scores(text)["compound"]

                records.append({
                    "timestamp": pd.Timestamp(created, tz="UTC"),
                    "source": self.name,
                    "entity": "NFLX",
                    "metric_name": "mention_count",
                    "value": 1.0,
                })
                records.append({
                    "timestamp": pd.Timestamp(created, tz="UTC"),
                    "source": self.name,
                    "entity": "NFLX",
                    "metric_name": "sentiment_score",
                    "value": sentiment_score,
                })
                records.append({
                    "timestamp": pd.Timestamp(created, tz="UTC"),
                    "source": self.name,
                    "entity": "NFLX",
                    "metric_name": "comment_count",
                    "value": float(post.num_comments),
                })

        if not records:
            raise RuntimeError("No Reddit data collected")
        return pd.DataFrame(records)

    def validate(self, df: pd.DataFrame) -> bool:
        self._validate_schema(df)
        self._validate_null_rate(df)
        return True
