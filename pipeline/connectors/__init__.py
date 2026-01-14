"""
BaseConnector — Standard interface for all data source connectors ().

Every connector inherits from this class and implements fetch() and validate().
The registry pattern allows dynamic discovery and orchestration from run_pipeline.py.
"""

import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger("alt_data")


class ConfigurationError(RuntimeError):
    """Raised when a connector is missing required configuration (API keys, etc).
    Skips retries and fails."""
    pass


class BaseConnector(ABC):
    """
    Abstract base class for all data source connectors.

    Each connector fetches data, normalizes it to the standard schema
    [timestamp, source, metric_name, value, entity], and validates the output.
    """

    name: str = "base"
    cadence: str = "daily"  # daily, weekly, real-time, quarterly
    max_retries: int = 3
    backoff_base: float = 2.0  # exponential backoff base in seconds

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.logger = logging.getLogger(f"alt_data.{self.name}")

    @abstractmethod
    def fetch(self) -> pd.DataFrame:
        """
        Fetch and normalize data from the source.

        Returns:
            DataFrame with columns: [timestamp, source, metric_name, value, entity]
            - timestamp: UTC datetime
            - source: connector name (e.g., "google_trends")
            - metric_name: specific metric (e.g., "search_volume")
            - value: numeric value
            - entity: what this measurement is about (e.g., "NFLX", "Squid Game")
        """
        raise NotImplementedError

    @abstractmethod
    def validate(self, df: pd.DataFrame) -> bool:
        """
        Validate the fetched DataFrame for schema, null rates, and value range sanity.

        Returns True if valid, raises ValueError otherwise.
        """
        raise NotImplementedError

    def fetch_with_retry(self) -> pd.DataFrame:
        """Fetch with exponential backoff retry logic ().

        ConfigurationError skips retries entirely (missing API keys won't fix themselves).
        """
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                df = self.fetch()
                if self.validate(df):
                    self.logger.info(f"[{self.name}] Successfully fetched {len(df)} records")
                    return df
            except ConfigurationError:
                # No point retrying — config won't change between attempts
                raise
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    wait = self.backoff_base ** attempt
                    self.logger.warning(
                        f"[{self.name}] Attempt {attempt}/{self.max_retries} failed: {e}. "
                        f"Retrying in {wait:.0f}s..."
                    )
                    time.sleep(wait)

        self.logger.error(f"[{self.name}] All {self.max_retries} attempts failed. Last error: {last_error}")
        raise RuntimeError(f"[{self.name}] Failed after {self.max_retries} retries: {last_error}")

    @staticmethod
    def _validate_schema(df: pd.DataFrame) -> bool:
        """Validate standard schema columns exist."""
        required = {"timestamp", "source", "metric_name", "value", "entity"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        if df["timestamp"].dtype != "datetime64[ns, UTC]" and df["timestamp"].dtype != "datetime64[ns]":
            # Try to coerce
            try:
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            except Exception:
                raise ValueError("Column 'timestamp' cannot be parsed as datetime")
        return True

    @staticmethod
    def _validate_null_rate(df: pd.DataFrame, max_null_pct: float = 0.05) -> bool:
        """Check that null rate is below threshold."""
        null_pct = df["value"].isna().mean()
        if null_pct > max_null_pct:
            raise ValueError(f"Null rate {null_pct:.1%} exceeds threshold {max_null_pct:.1%}")
        return True


class ConnectorRegistry:
    """Registry for all data source connectors."""

    _connectors: dict = {}

    @classmethod
    def register(cls, connector_class):
        """Register a connector class."""
        cls._connectors[connector_class.name] = connector_class
        return connector_class

    @classmethod
    def get(cls, name: str) -> type:
        """Get a connector class by name."""
        if name not in cls._connectors:
            raise KeyError(f"Unknown connector: {name}. Available: {list(cls._connectors.keys())}")
        return cls._connectors[name]

    @classmethod
    def all(cls) -> dict:
        """Return all registered connectors."""
        return dict(cls._connectors)
