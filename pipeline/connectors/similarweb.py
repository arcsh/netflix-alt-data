"""
SimilarWeb / SEMrush Connector — Web traffic proxies .

Signal: Web traffic proxies (monthly visits, bounce rate, time-on-site)
Cadence: Weekly
Access: Paid API (DISABLED)
Quality: Medium–High
"""

from datetime import datetime

import numpy as np
import pandas as pd

from pipeline.connectors import BaseConnector, ConfigurationError, ConnectorRegistry


@ConnectorRegistry.register
class SimilarWebConnector(BaseConnector):
    name = "similarweb"
    cadence = "weekly"

    def __init__(self, config: dict = None):
        super().__init__(config)
        self.start_date = self.config.get("start_date", "2019-01-01")
        self.end_date = self.config.get("end_date", datetime.now().strftime("%Y-%m-%d"))

    def fetch(self) -> pd.DataFrame:
        # SimilarWeb requires a paid API subscription.
        # Skip for free-tier projects.
        raise ConfigurationError("SimilarWeb requires paid API")

    def validate(self, df: pd.DataFrame) -> bool:
        self._validate_schema(df)
        return True
