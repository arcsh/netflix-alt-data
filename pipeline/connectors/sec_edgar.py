"""
SEC EDGAR Connector — Quarterly filings and XBRL facts.
"""

from datetime import datetime

import pandas as pd

from pipeline.connectors import BaseConnector, ConnectorRegistry
@ConnectorRegistry.register
class SECEdgarConnector(BaseConnector):
    name = "sec_edgar"
    cadence = "quarterly"

    NETFLIX_CIK = "0001065280"

    def __init__(self, config: dict = None):
        super().__init__(config)
        self.start_date = self.config.get("start_date", "2019-01-01")
        self.end_date = self.config.get("end_date", datetime.now().strftime("%Y-%m-%d"))

    def fetch(self) -> pd.DataFrame:
        import requests

        from pipeline.utils import http_user_agent

        headers = {"User-Agent": http_user_agent("sec_edgar")}
        records = []

        # Fetch filing index from EDGAR
        url = f"https://data.sec.gov/submissions/CIK{self.NETFLIX_CIK}.json"
        resp = requests.get(url, headers=headers, timeout=30)

        if resp.status_code != 200:
            raise RuntimeError(f"SEC EDGAR returned {resp.status_code}")

        data = resp.json()
        recent = data.get("filings", {}).get("recent", {})

        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        descriptions = recent.get("primaryDocDescription", [])

        for form, filing_date, desc in zip(forms, dates, descriptions):
            if form in ("10-Q", "10-K", "8-K"):
                records.append({
                    "timestamp": pd.Timestamp(filing_date, tz="UTC"),
                    "source": self.name,
                    "entity": "NFLX",
                    "metric_name": f"filing_{form.lower().replace('-', '')}",
                    "value": 1.0,
                })

        # Also fetch XBRL financial data (revenue, subscribers if available)
        xbrl_url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{self.NETFLIX_CIK}.json"
        try:
            resp2 = requests.get(xbrl_url, headers=headers, timeout=30)
            if resp2.status_code == 200:
                facts = resp2.json().get("facts", {}).get("us-gaap", {})

                # Revenue
                rev_data = facts.get("Revenues", {}).get("units", {}).get("USD", [])
                for item in rev_data:
                    if item.get("form") in ("10-Q", "10-K"):
                        records.append({
                            "timestamp": pd.Timestamp(item["end"], tz="UTC"),
                            "source": self.name,
                            "entity": "NFLX",
                            "metric_name": "reported_revenue",
                            "value": float(item["val"]),
                        })
        except Exception as e:
            self.logger.warning(f"XBRL data fetch failed: {e}")

        if not records:
            raise RuntimeError("No SEC EDGAR data collected")
        return pd.DataFrame(records)

    def validate(self, df: pd.DataFrame) -> bool:
        self._validate_schema(df)
        return True
