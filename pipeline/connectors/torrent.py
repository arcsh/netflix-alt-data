"""
Torrent Tracker Connector — Geo-blocked/unreleased demand proxy .

Signal: Geo-blocked or unreleased demand
Cadence: Daily
Access: Public torrent APIs
Quality: Low (noisy)
"""

from datetime import datetime

import numpy as np
import pandas as pd

from pipeline.connectors import BaseConnector, ConfigurationError, ConnectorRegistry


@ConnectorRegistry.register
class TorrentConnector(BaseConnector):
    name = "torrent"
    cadence = "daily"

    def __init__(self, config: dict = None):
        super().__init__(config)
        self.start_date = self.config.get("start_date", "2019-01-01")
        self.end_date = self.config.get("end_date", datetime.now().strftime("%Y-%m-%d"))

    def fetch(self) -> pd.DataFrame:
        # Public torrent index APIs are ephemeral and ToS-sensitive — not enabled.
        raise ConfigurationError("Torrent connector disabled — no stable public API")

    def validate(self, df: pd.DataFrame) -> bool:
        self._validate_schema(df)
        return True
