"""
Earnings Estimates Connector — Analyst consensus and surprise history.

Uses yfinance earnings history (dated quarters) and forward revenue estimates.
Historical revenue consensus is not available on the free tier; EPS estimates
and surprise % are emitted with correct quarter-end timestamps.
"""

from datetime import datetime

import pandas as pd

from pipeline.connectors import BaseConnector, ConnectorRegistry


@ConnectorRegistry.register
class EarningsEstimatesConnector(BaseConnector):
    name = "earnings_estimates"
    cadence = "quarterly"

    def __init__(self, config: dict = None):
        super().__init__(config)
        self.start_date = self.config.get("start_date", "2019-01-01")
        self.end_date = self.config.get("end_date", datetime.now().strftime("%Y-%m-%d"))

    def fetch(self) -> pd.DataFrame:
        """Fetch analyst estimates and earnings surprises from Yahoo Finance."""
        import yfinance as yf

        nflx = yf.Ticker("NFLX")
        records = []

        # Forward revenue consensus (current analyst view — one snapshot)
        try:
            rev_est = nflx.revenue_estimate
            if rev_est is not None and not rev_est.empty and "avg" in rev_est.columns:
                for period, row in rev_est.iterrows():
                    avg = row.get("avg")
                    if pd.isna(avg):
                        continue
                    value_m = float(avg) / 1e6 if float(avg) > 1e5 else float(avg)
                    records.append({
                        "timestamp": pd.Timestamp(datetime.now(), tz="UTC"),
                        "source": self.name,
                        "entity": "NFLX",
                        "metric_name": f"forward_consensus_revenue_{period}",
                        "value": value_m,
                    })
        except Exception as e:
            self.logger.warning(f"Forward revenue estimates fetch failed: {e}")

        # Historical EPS estimates + surprises (quarter-dated)
        try:
            history = nflx.earnings_history
            if history is not None and not history.empty:
                for quarter_end, row in history.iterrows():
                    ts = pd.Timestamp(quarter_end, tz="UTC")
                    if "epsEstimate" in row.index and pd.notna(row["epsEstimate"]):
                        records.append({
                            "timestamp": ts,
                            "source": self.name,
                            "entity": "NFLX",
                            "metric_name": "consensus_eps",
                            "value": float(row["epsEstimate"]),
                        })
                    if "epsActual" in row.index and pd.notna(row["epsActual"]):
                        records.append({
                            "timestamp": ts,
                            "source": self.name,
                            "entity": "NFLX",
                            "metric_name": "actual_eps",
                            "value": float(row["epsActual"]),
                        })
                    if "surprisePercent" in row.index and pd.notna(row["surprisePercent"]):
                        records.append({
                            "timestamp": ts,
                            "source": self.name,
                            "entity": "NFLX",
                            "metric_name": "earnings_surprise_pct",
                            "value": float(row["surprisePercent"]) * 100
                            if abs(float(row["surprisePercent"])) <= 1
                            else float(row["surprisePercent"]),
                        })
        except Exception as e:
            self.logger.warning(f"Earnings history fetch failed: {e}")

        if not records:
            raise RuntimeError("No earnings estimates collected")
        return pd.DataFrame(records)

    def validate(self, df: pd.DataFrame) -> bool:
        self._validate_schema(df)
        return True
