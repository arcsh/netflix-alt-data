"""
LinkedIn Jobs Connector — Hiring signals .

Signal: Product/engineering hiring signals
Cadence: Weekly
Access: Scrape / LinkedIn API (DISABLED)
Quality: Medium
"""

from datetime import datetime

import numpy as np
import pandas as pd

from pipeline.connectors import BaseConnector, ConfigurationError, ConnectorRegistry


@ConnectorRegistry.register
class LinkedInConnector(BaseConnector):
    name = "linkedin"
    cadence = "weekly"

    def __init__(self, config: dict = None):
        super().__init__(config)
        self.start_date = self.config.get("start_date", "2019-01-01")
        self.end_date = self.config.get("end_date", datetime.now().strftime("%Y-%m-%d"))

    def fetch(self) -> pd.DataFrame:
        # LinkedIn requires paid API or scraping service.
        # Skip for free-tier projects.
        raise ConfigurationError("LinkedIn requires paid API")

    def validate(self, df: pd.DataFrame) -> bool:
        self._validate_schema(df)
        return True
