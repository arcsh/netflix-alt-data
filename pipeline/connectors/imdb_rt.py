"""
IMDb ratings via OMDb API (free key at https://www.omdbapi.com/apikey.aspx).

Set OMDB_API_KEY to enable. Without key, connector raises ConfigurationError
and is skipped by the orchestrator.
"""

from __future__ import annotations

import os
import time
from datetime import datetime

import pandas as pd
import requests

from pipeline.connectors import BaseConnector, ConfigurationError, ConnectorRegistry

IMDB_TITLE_IDS = {
    "Squid Game": "tt10919420",
    "Wednesday": "tt13400904",
    "Stranger Things": "tt4574334",
    "Bridgerton": "tt8740790",
    "The Witcher": "tt5180504",
    "You": "tt7335184",
    "Ozark": "tt5071412",
    "Cobra Kai": "tt7221388",
    "Emily in Paris": "tt8962124",
    "Baby Reindeer": "tt2467372",
    "One Piece": "tt0388629",
    "The Diplomat": "tt11712058",
    "Queen Charlotte": "tt14576144",
    "Beef": "tt15303252",
    "Heartstopper": "tt11737776",
    "Black Doves": "tt28151796",
    "The Fall of the House of Usher": "tt21045888",
    "Griselda": "tt13623632",
    "Fool Me Once": "tt15415726",
}


@ConnectorRegistry.register
class IMDbRTConnector(BaseConnector):
    name = "imdb_rt"
    cadence = "daily"

    def __init__(self, config: dict = None):
        super().__init__(config)
        self.api_key = os.getenv("OMDB_API_KEY", "")
        self.title_ids = self.config.get("imdb_title_ids", IMDB_TITLE_IDS)

    def fetch(self) -> pd.DataFrame:
        if not self.api_key:
            raise ConfigurationError(
                "OMDB_API_KEY not set — free key at https://www.omdbapi.com/apikey.aspx"
            )

        records = []
        now = pd.Timestamp.now(tz="UTC")
        base = "https://www.omdbapi.com/"

        for title, imdb_id in self.title_ids.items():
            try:
                resp = requests.get(
                    base,
                    params={"i": imdb_id, "apikey": self.api_key},
                    timeout=20,
                )
                if resp.status_code != 200:
                    self.logger.warning(f"OMDb HTTP {resp.status_code} for {title}")
                    continue
                data = resp.json()
                if data.get("Response") != "True":
                    self.logger.warning(f"OMDb error for {title}: {data.get('Error')}")
                    continue
                rating = float(data.get("imdbRating", 0) or 0)
                votes_raw = str(data.get("imdbVotes", "0")).replace(",", "")
                votes = float(votes_raw) if votes_raw.isdigit() else 0.0
                if rating <= 0:
                    continue
                records.append({
                    "timestamp": now,
                    "source": self.name,
                    "entity": title,
                    "metric_name": "imdb_rating",
                    "value": rating,
                })
                records.append({
                    "timestamp": now,
                    "source": self.name,
                    "entity": title,
                    "metric_name": "imdb_votes",
                    "value": votes,
                })
                self.logger.info(f"IMDb/OMDb: {title} rating={rating} votes={votes}")
                time.sleep(0.2)
            except Exception as e:
                self.logger.warning(f"OMDb fetch failed for '{title}': {e}")

        if not records:
            raise RuntimeError("No IMDb/OMDb data collected")
        return pd.DataFrame(records)

    def validate(self, df: pd.DataFrame) -> bool:
        self._validate_schema(df)
        return True
