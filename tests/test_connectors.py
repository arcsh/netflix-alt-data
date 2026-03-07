"""Connector contract tests (no live API calls)."""

import pytest
import pandas as pd

from pipeline.connectors import ConfigurationError
from pipeline.connectors.similarweb import SimilarWebConnector
from pipeline.connectors.linkedin import LinkedInConnector
from pipeline.connectors.earnings_estimates import EarningsEstimatesConnector


def test_paid_connectors_raise_configuration_error():
    with pytest.raises(ConfigurationError):
        SimilarWebConnector().fetch()
    with pytest.raises(ConfigurationError):
        LinkedInConnector().fetch()
    from pipeline.connectors.torrent import TorrentConnector
    with pytest.raises(ConfigurationError):
        TorrentConnector().fetch()


def test_imdb_validate_schema():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-03-31"], utc=True),
        "source": ["imdb_rt"],
        "entity": ["Stranger Things"],
        "metric_name": ["imdb_rating"],
        "value": [8.7],
    })
    from pipeline.connectors.imdb_rt import IMDbRTConnector
    assert IMDbRTConnector().validate(df)


def test_imdb_requires_api_key():
    from pipeline.connectors.imdb_rt import IMDbRTConnector
    with pytest.raises(ConfigurationError):
        IMDbRTConnector().fetch()


def test_earnings_estimates_validate_schema():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-03-31"], utc=True),
        "source": ["earnings_estimates"],
        "entity": ["NFLX"],
        "metric_name": ["consensus_eps"],
        "value": [1.23],
    })
    assert EarningsEstimatesConnector().validate(df)
