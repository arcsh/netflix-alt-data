# Netflix Alternative Data Pipeline

Research pipeline: ingest public digital signals, engineer quarterly features, evaluate revenue forecasts with walk-forward CV and ablation (alt-only vs baseline vs full).

**Not a production trading system.** ~23 quarterly observations. Primary metric is **alt-only MAPE**, not full-model accuracy.

---

## Quick Start

```bash
cp .env.example .env   # set SEC_EDGAR_USER_AGENT / CONTACT_EMAIL
pip install -r requirements.txt

# Full pipeline — live collection + validation (~10–20 min)
PYTHONPATH=. python run_pipeline.py

# Re-train on cached signals (~3–5 min)
PYTHONPATH=. python run_pipeline.py --skip-collect

streamlit run dashboard/app.py
docker compose up dashboard   # optional container
```

---

## Default Data Sources (5, no API keys)

| Source | Signal | Access |
|--------|--------|--------|
| Google Trends | Search interest | pytrends (required for full collect) |
| Wikipedia | Pageviews | Wikimedia REST |
| App Reviews | Daily volume + avg rating | Play Store (paginated back to 2019) |
| SEC EDGAR | Filing cadence | SEC API (`SEC_EDGAR_USER_AGENT` required) |
| Yahoo Finance | EPS history + forward revenue snapshot | yfinance |

### Optional (set env vars — auto-enabled)

| Source | Env var |
|--------|---------|
| IMDb (OMDb) | `OMDB_API_KEY` |
| Reddit | `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` |
| Twitter/X | `RAPIDAPI_KEY` |

### Not enabled (paid API stubs only)

SimilarWeb, LinkedIn — raise `ConfigurationError` if invoked.

---

## Architecture

```
[Connectors] → validate → normalize → features.parquet → ablation CV → results/ + docs/
                  ↑
           Parquet cache (data/raw/all_signals.parquet)
```

- **Primary score:** alt-only walk-forward MAPE + directional accuracy + source reliability (`pipeline/scoring.py`)
- **Ablation:** `alt_only` / `baseline` / `full` in `pipeline/evaluation.py`
- **Collection validation:** fails fast if Wikipedia or Google Trends missing (`pipeline/collection_validate.py`)

---

## Outputs

| File | Contents |
|------|----------|
| `results/cv_results.json` | Alt-only CV metrics (primary) |
| `results/ablation_revenue_usd_m.json` | All three model variants |
| `results/feature_coverage.json` | Non-zero alt columns per quarter |
| `results/model_score.json` | 0–100 honest scorecard |
| `docs/metrics.json` | GitHub Pages KPIs (generated, not hardcoded) |

Refresh CI fixture after successful live collection:

```bash
PYTHONPATH=. python run_pipeline.py
PYTHONPATH=. python scripts/export_ci_fixture.py
git add tests/fixtures/sample_signals.parquet
```

---

## Testing & CI

```bash
PYTHONPATH=. python -m pytest tests/ -v
```

`.github/workflows/ci.yml` runs unit tests + `run_pipeline.py --skip-collect` using `tests/fixtures/sample_signals.parquet`.

Push to `main` triggers `.github/workflows/pages.yml` — rebuilds `docs/` from the CI fixture and deploys GitHub Pages (metrics + charts, no hardcoded KPIs).

---

## Known Limitations

- **N ≈ 23 quarters** — high overfit risk; baseline (revenue lags) often beats alt-only.
- **Alt-data ≠ causal** — correlation only.
- **Android-only reviews** — iOS scraper removed (flaky).
- **Free-tier consensus** — forward revenue is a point-in-time snapshot, not full historical consensus.
- **Google Trends rate limits** — 429 possible; connector retries with backoff.

---

## License

Research use only — not for trading decisions.
