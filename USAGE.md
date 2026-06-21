# Usage Guide

## Prerequisites

- Python 3.10+
- Copy `.env.example` → `.env` and set `SEC_EDGAR_USER_AGENT` (required for SEC EDGAR collection)
- `pip install -r requirements.txt`

## Run

```bash
# Full pipeline — live collect + validation (~10–20 min first run)
PYTHONPATH=. python run_pipeline.py

# Re-train on cached signals (~1 min)
PYTHONPATH=. python run_pipeline.py --skip-collect

# Dashboard
streamlit run dashboard/app.py
```

## Phases

1. **Collection** — 5 default connectors; fails if Wikipedia or Google Trends missing
2. **Features** — quarterly matrix with leakage checks
3. **Training** — ablation CV (`alt_only` / `baseline` / `full`); **primary metric = alt_only**
4. **Publish** — `results/metrics.json` + charts

## App review backfill

Play Store returns newest reviews first. First run builds `data/raw/app_reviews_raw_cache.parquet` incrementally (`reviews_incremental_max: 5000` per run). For deep history, raise `collection.reviews_max_fetch` in `settings.yaml` and run multiple collects.

## CI fixture

```bash
PYTHONPATH=. python run_pipeline.py
PYTHONPATH=. python scripts/build_ci_fixture.py
git add tests/fixtures/sample_signals.parquet
```

## Tests

```bash
PYTHONPATH=. python -m pytest tests/ -v
```
