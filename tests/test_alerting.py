"""Tests for pipeline alerting."""

import pandas as pd

from pipeline.alerting import AlertManager


def _signals_with_zscores():
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC"),
        "source": ["wikipedia"] * 4,
        "entity": ["Netflix"] * 4,
        "metric_name": ["pageviews"] * 4,
        "value": [100.0, 110.0, 500.0, 105.0],
        "value_norm": [0.1, 0.2, 3.5, 0.15],
    })


def test_staleness_respects_quarterly_cadence():
    mgr = AlertManager()
    recent = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30)
    alerts = mgr.check_data_staleness(
        {"sec_edgar": recent},
        max_stale_hours=48.0,
    )
    assert alerts == []


def test_zscore_anomaly_detection():
    mgr = AlertManager()
    alerts = mgr.check_zscore_anomalies(_signals_with_zscores(), threshold=2.5)
    assert len(alerts) == 1
    assert alerts[0]["type"] == "zscore_anomaly"
    assert alerts[0]["z_score"] == 3.5


def test_consensus_divergence_alert():
    mgr = AlertManager()
    alert = mgr.check_consensus_divergence(our_forecast=1200.0, consensus=1000.0, threshold_pct=15.0)
    assert alert is not None
    assert alert["type"] == "consensus_divergence"
    assert alert["divergence_pct"] == 20.0


def test_consensus_divergence_below_threshold():
    mgr = AlertManager()
    assert mgr.check_consensus_divergence(1100.0, 1000.0, threshold_pct=15.0) is None


def test_alert_summary():
    mgr = AlertManager()
    mgr.check_zscore_anomalies(_signals_with_zscores())
    summary = mgr.get_alert_summary()
    assert summary["total"] == 1
    assert summary["by_type"]["zscore_anomaly"] == 1
