"""CI fixture must be present and representative."""

from pathlib import Path

import pandas as pd
import pytest

from pipeline.collection_validate import REQUIRED_SOURCES
from pipeline.utils import get_project_root


FIXTURE = get_project_root() / "tests" / "fixtures" / "sample_signals.parquet"


def test_ci_fixture_exists():
    assert FIXTURE.exists(), "tests/fixtures/sample_signals.parquet missing — run scripts/build_ci_fixture.py"


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture not built")
def test_ci_fixture_has_required_sources():
    df = pd.read_parquet(FIXTURE)
    present = set(df["source"].unique())
    missing = REQUIRED_SOURCES - present
    assert not missing, f"fixture missing required sources: {sorted(missing)}"


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture not built")
def test_ci_fixture_covers_eval_window():
    gt = pd.read_csv(
        get_project_root() / "data" / "ground_truth" / "nflx_revenue.csv",
        parse_dates=["quarter_start_date", "earnings_date"],
    )
    df = pd.read_parquet(FIXTURE)
    eval_start = gt["quarter_start_date"].min()
    eval_end = gt["earnings_date"].max()
    for source in REQUIRED_SOURCES:
        src = df[df["source"] == source]
        assert not src.empty, f"{source} has no rows in fixture"
        assert src["timestamp"].min() <= pd.Timestamp(eval_start, tz="UTC") + pd.Timedelta(days=90)
        assert src["timestamp"].max() >= pd.Timestamp(eval_end, tz="UTC") - pd.Timedelta(days=180)
