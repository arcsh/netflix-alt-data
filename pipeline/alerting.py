"""
Alerting Module ().

Threshold-based alerts via Slack webhook and/or email when:
  - Any signal's z-score exceeds ±2.5
  - Model forecast diverges from consensus by more than 15%
  - A data source fails to update for >48 hours
"""

import json
import logging
import os
import smtplib
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("alt_data")


class AlertManager:
    """Manage threshold-based alerting via Slack and email."""

    def __init__(self):
        self.slack_webhook = os.environ.get("SLACK_WEBHOOK_URL", "")
        self.email_config = {
            "smtp_host": os.environ.get("ALERT_EMAIL_SMTP_HOST", ""),
            "smtp_port": int(os.environ.get("ALERT_EMAIL_SMTP_PORT", 587)),
            "from_addr": os.environ.get("ALERT_EMAIL_FROM", ""),
            "to_addr": os.environ.get("ALERT_EMAIL_TO", ""),
            "password": os.environ.get("ALERT_EMAIL_PASSWORD", ""),
        }
        self.alert_log = []

    def check_zscore_anomalies(self, signals_df: pd.DataFrame, threshold: float = 2.5) -> List[dict]:
        """
        Check for signals with z-score exceeding ±threshold (Default: ±2.5).

        Args:
            signals_df: DataFrame with 'value_norm' column (z-scored)
            threshold: z-score threshold for alerting (default 2.5)

        Returns:
            List of anomaly dicts
        """
        if "value_norm" not in signals_df.columns:
            logger.warning("No 'value_norm' column found — skipping z-score checks")
            return []

        anomalies = []
        mask = signals_df["value_norm"].abs() > threshold
        flagged = signals_df[mask]

        for _, row in flagged.iterrows():
            anomaly = {
                "type": "zscore_anomaly",
                "timestamp": str(row.get("timestamp", datetime.now())),
                "source": row.get("source", "unknown"),
                "entity": row.get("entity", "unknown"),
                "metric": row.get("metric_name", "unknown"),
                "z_score": round(float(row["value_norm"]), 2),
                "raw_value": float(row.get("value", 0)),
                "severity": "high" if abs(row["value_norm"]) > 3.0 else "medium",
            }
            anomalies.append(anomaly)

        if anomalies:
            logger.warning(f"Found {len(anomalies)} z-score anomalies (threshold=±{threshold})")
            self._fire_alerts(anomalies)

        return anomalies

    def check_consensus_divergence(
        self, our_forecast: float, consensus: float, threshold_pct: float = 15.0
    ) -> Optional[dict]:
        """
        Check if model forecast diverges from analyst consensus by >threshold%.

        Returns anomaly dict if divergence detected, None otherwise.
        """
        if consensus == 0:
            return None

        divergence_pct = abs(our_forecast - consensus) / consensus * 100

        if divergence_pct > threshold_pct:
            anomaly = {
                "type": "consensus_divergence",
                "timestamp": datetime.now().isoformat(),
                "our_forecast": round(float(our_forecast), 2),
                "consensus": round(float(consensus), 2),
                "divergence_pct": round(float(divergence_pct), 2),
                "direction": "above" if our_forecast > consensus else "below",
                "severity": "high",
            }
            logger.warning(
                f"Forecast diverges from consensus by {divergence_pct:.1f}% "
                f"(ours={our_forecast:.0f}, consensus={consensus:.0f})"
            )
            self._fire_alerts([anomaly])
            return anomaly

        return None

    def check_data_staleness(
        self,
        source_timestamps: dict,
        max_stale_hours: float = 48.0,
        cadence_hours: dict | None = None,
    ) -> List[dict]:
        """
        Check if any data source hasn't updated within its expected cadence window.

        Args:
            source_timestamps: dict of {source_name: last_update_timestamp}
            max_stale_hours: default threshold for daily sources
            cadence_hours: optional per-source override (e.g. sec_edgar quarterly)
        """
        cadence = cadence_hours or {
            "sec_edgar": 24 * 120,
            "earnings_estimates": 24 * 30,
            "google_trends": 24 * 14,
        }
        alerts = []
        now = datetime.now()

        for source, last_update in source_timestamps.items():
            threshold = cadence.get(source, max_stale_hours)
            if isinstance(last_update, str):
                last_update = pd.Timestamp(last_update)
            elif isinstance(last_update, pd.Timestamp):
                last_update = last_update.to_pydatetime()

            if last_update.tzinfo:
                now_tz = datetime.now(last_update.tzinfo)
                hours_stale = (now_tz - last_update).total_seconds() / 3600
            else:
                hours_stale = (now - last_update).total_seconds() / 3600

            if hours_stale > threshold:
                alert = {
                    "type": "data_staleness",
                    "timestamp": now.isoformat(),
                    "source": source,
                    "last_update": str(last_update),
                    "hours_stale": round(float(hours_stale), 1),
                    "threshold_hours": threshold,
                    "severity": "high" if hours_stale > threshold * 2 else "medium",
                }
                alerts.append(alert)
                logger.warning(f"Data source '{source}' is stale: {hours_stale:.1f}h since last update")

        if alerts:
            self._fire_alerts(alerts)

        return alerts

    def _fire_alerts(self, alerts: List[dict]):
        """Send alerts via configured channels."""
        self.alert_log.extend(alerts)

        # Slack webhook
        if self.slack_webhook:
            try:
                self._send_slack(alerts)
            except Exception as e:
                logger.error(f"Slack alert failed: {e}")

        # Email
        if self.email_config["smtp_host"] and self.email_config["from_addr"]:
            try:
                self._send_email(alerts)
            except Exception as e:
                logger.error(f"Email alert failed: {e}")

        # Always log
        for alert in alerts:
            logger.info(f"ALERT [{alert['type']}] [{alert.get('severity', 'info')}]: {json.dumps(alert)}")

    def _send_slack(self, alerts: List[dict]):
        """Send alert to Slack via webhook."""
        import requests

        blocks = []
        for alert in alerts:
            severity_emoji = "🔴" if alert.get("severity") == "high" else "🟡"
            text = f"{severity_emoji} *{alert['type'].upper()}*\n"
            for k, v in alert.items():
                if k not in ("type", "severity"):
                    text += f"• {k}: `{v}`\n"
            blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": text}})

        payload = {"blocks": blocks}
        requests.post(self.slack_webhook, json=payload, timeout=10)

    def _send_email(self, alerts: List[dict]):
        """Send alert via email."""
        body = "Alt-Data Pipeline Alerts\n" + "=" * 40 + "\n\n"
        for alert in alerts:
            body += f"[{alert.get('severity', 'info').upper()}] {alert['type']}\n"
            for k, v in alert.items():
                if k not in ("type", "severity"):
                    body += f"  {k}: {v}\n"
            body += "\n"

        msg = MIMEText(body)
        msg["Subject"] = f"[Alt-Data Alert] {len(alerts)} alert(s) fired"
        msg["From"] = self.email_config["from_addr"]
        msg["To"] = self.email_config["to_addr"]

        with smtplib.SMTP(self.email_config["smtp_host"], self.email_config["smtp_port"]) as server:
            server.starttls()
            server.login(self.email_config["from_addr"], self.email_config["password"])
            server.send_message(msg)

    def get_alert_log(self) -> List[dict]:
        """Return all fired alerts."""
        return self.alert_log

    def get_alert_summary(self) -> dict:
        """Return alert summary statistics."""
        if not self.alert_log:
            return {"total": 0, "by_type": {}, "by_severity": {}}

        df = pd.DataFrame(self.alert_log)
        return {
            "total": len(self.alert_log),
            "by_type": df["type"].value_counts().to_dict(),
            "by_severity": df.get("severity", pd.Series()).value_counts().to_dict(),
        }
