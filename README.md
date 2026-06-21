# Netflix Alternative Data Forecasting Study

End-to-end research pipeline that ingests public digital signals, engineers quarterly features under strict temporal constraints, and evaluates Netflix revenue forecasts with walk-forward cross-validation and ablation.

**This is a research and portfolio project — not a production trading system.** Ground truth spans 23 quarterly observations (2019Q1–2024Q3). Results below are measured out-of-sample; they are not backtested in-sample marketing numbers.

**Live report:** [GitHub Pages site](https://arcsh.github.io/netflix-alt-data/) (metrics + charts regenerated from CI on each push to `main`)

---

## Table of Contents

- [Research Question](#research-question)
- [Key Results](#key-results)
- [Methodology](#methodology)
- [Data Sources](#data-sources)
- [Feature Engineering](#feature-engineering)
- [Model & Validation](#model--validation)
- [Scoring Rubric](#scoring-rubric)
- [Architecture](#architecture)
- [Repository Layout](#repository-layout)
- [Quick Start](#quick-start)
- [Reproducibility & CI](#reproducibility--ci)
- [Outputs](#outputs)
- [Known Limitations](#known-limitations)
- [License](#license)

---

## Research Question

> Can public digital behavior — search interest, pageviews, app engagement, filing activity — predict Netflix quarterly revenue **before** earnings release, without using future information?

**Primary evaluation metric:** walk-forward MAPE on **alt-data features only** (no revenue lags, no market anchors). This isolates whether alternative signals add predictive value beyond autoregressive fundamentals.

**Secondary metrics:** directional accuracy (quarter-over-quarter revenue change), ablation against baseline and full models, per-source coverage, and a transparent 0–100 scorecard derived only from measured CV metrics.

---

## Key Results

Figures below come from the latest pipeline run reflected in [`docs/metrics.json`](docs/metrics.json) (CI fixture: `tests/fixtures/sample_signals.parquet`, 23 quarters, 15 walk-forward folds). Re-run locally to refresh after live collection.

### Headline metrics (alt-data only — primary)

| Metric | Result | Research target | Status |
|--------|--------:|-----------------|--------|
| **MAPE** | **14.7%** | ≤ 20% | ✅ Meets target |
| **Directional accuracy** | **57.1%** | ≥ 65% | ❌ Below target |
| **RMSE** | $1,395M | minimize | — |
| **MAE** | $1,213M | minimize | — |
| **CV folds** | 15 | — | train ≥ 8 quarters, predict next |
| **Model score** | **50.7 / 100** | ≥ 75 for "meets targets" | Partial |

**Grade:** *Partial — useful baseline, room to improve*

### Ablation — does alt-data beat autoregressive baseline?

| Model variant | Features | MAPE | Dir. acc. | RMSE |
|---------------|----------|-----:|----------:|-----:|
| **Alt-only** (primary) | 9 alt-data columns | **14.7%** | 57.1% | $1,395M |
| **Baseline** | Revenue lags, consensus, stock, temporal | **6.2%** | 78.6% | — |
| **Full** | Alt + baseline | **7.1%** | 57.1% | $643M |

**Honest read:** Alt-only MAPE clears the 20% bar, but a simple autoregressive baseline (prior-quarter revenue + market anchors) materially outperforms alt-only by **8.5 pp MAPE**. Alternative signals are **supplementary**, not dominant, at this sample size. The full model improves RMSE by combining both signal types.

### Alt-data feature coverage (non-zero quarters / 23)

| Feature | Coverage | Notes |
|---------|----------|-------|
| `nflx_search_mean`, `nflx_search_peak` | 23/23 (100%) | Google Trends |
| `nflx_wiki_pageviews` | 23/23 (100%) | Wikipedia |
| `title_search_mean`, `title_search_peak` | 23/23 (100%) | Title-level Trends |
| `nflx_review_count`, `nflx_avg_rating`, `nflx_review_delta` | 7/23 (30%) | Play Store history limited |
| `nflx_filings_count` | 6/23 (26%) | SEC filing cadence sparse early window |

Average column coverage: **68.6%**. All 23 quarters have at least one non-zero alt signal.

### Signal footprint (cached parquet)

| Source | Records |
|--------|--------:|
| Wikipedia | 63,036 |
| Google Trends | 3,240 |
| App Reviews | 2,394 |
| SEC EDGAR | 161 |
| Earnings Estimates | 16 |

### Generated artifacts

| Artifact | Description |
|----------|-------------|
| [`docs/predicted_vs_actual_revenue_usd_m.png`](docs/predicted_vs_actual_revenue_usd_m.png) | Walk-forward predictions vs actual revenue |
| [`docs/feature_importance_revenue_usd_m.png`](docs/feature_importance_revenue_usd_m.png) | Ensemble importance (Ridge + GBT) |
| [`docs/backtest_scorecard.png`](docs/backtest_scorecard.png) | CV metrics + score breakdown |

---

## Methodology

### 1. Data collection

Five connectors run by default (no paid API keys). Each implements a standard schema:

```
timestamp (UTC) | source | entity | metric_name | value
```

**Policy:** Real data only. Failed connectors are skipped with a warning — never backfilled with synthetic noise. Post-collection validation (`pipeline/collection_validate.py`) **hard-fails** if required sources (Wikipedia, Google Trends) are missing on live collect. Recommended sources (reviews, SEC, earnings) may have partial history without failing the run.

**Caching:** Normalized signals persist to `data/raw/all_signals.parquet`. App reviews use an incremental Play Store cache (`app_reviews_raw_cache.parquet`) paginated newest-first until `collection.start_date` (2019-01-01) or `reviews_max_fetch`.

**Schema drift:** Each connector output is checked against expected metrics and value ranges; warnings are logged and saved to `results/schema_drift.json` on live collection.

### 2. Normalization

All signals pass through `pipeline/normalization.py`:

1. **UTC timestamps** — consistent timezone handling across APIs
2. **Entity canonicalization** — variant names mapped to canonical entities (e.g. `"Netflix"` → `"NFLX"`, show title variants collapsed)
3. **Rolling z-score** — 90-day window, min 5 periods, computed per `(source, entity, metric_name)` group; stored as `value_norm` for anomaly detection

### 3. Feature engineering

Quarterly features are built in `pipeline/features.py` with a **strict leakage window**:

```
Feature window = [quarter_start_date, earnings_date − 1 day)
```

No signal timestamp on or after the earnings release date enters the feature row. A hard validation step (`validate_no_leakage`) exits the pipeline if `earnings_date < quarter_end_date` or temporal ordering is violated.

**Company-level features (`nflx_*`):**

| Feature | Source logic |
|---------|--------------|
| `nflx_search_mean`, `nflx_search_peak` | Mean / max Google Trends for brand keywords in window |
| `nflx_wiki_pageviews` | Sum of Wikipedia pageviews (brand + title articles) |
| `nflx_review_count`, `nflx_avg_rating` | Daily Play Store review aggregates summed / averaged |
| `nflx_review_delta` | Mean log(reviews / 7-day rolling avg) |
| `nflx_filings_count` | Count of SEC filing events in window |
| `nflx_consensus_revenue`, `nflx_consensus_eps` | Yahoo Finance forward snapshot (point-in-time, not full historical consensus) |
| `nflx_mention_velocity`, `nflx_sentiment_momentum` | Reddit/Twitter only, when API keys configured |

**Title-level features (`title_*`):**

| Feature | Source logic |
|---------|--------------|
| `title_search_mean`, `title_search_peak` | Non-brand Google Trends keywords |
| `title_avg_imdb`, `title_max_votes` | OMDb/IMDb when `OMDB_API_KEY` set |

**Baseline columns (excluded from alt-only CV):**

| Feature | Role |
|---------|------|
| `revenue_lag_1q`, `revenue_lag_4q` | Autoregressive anchors |
| `nflx_consensus_revenue`, `nflx_consensus_eps` | Analyst snapshot |
| `nflx_stock_close_mean` | NFLX daily close mean in quarter (yfinance) |
| `consensus_divergence` | `revenue_lag_1q − nflx_consensus_revenue` |
| `year`, `quarter_num` | Temporal seasonality |

**Pruning:** Alt columns that are all-zero across the panel (inactive connectors) are dropped before training (`prune_inactive_alt_columns`).

### 4. Model

**Ensemble:** Ridge regression (L2, α=10) + XGBoost gradient boosted trees, combined 50/50 by default (`config/settings.yaml`).

| Component | Config | Role |
|-----------|--------|------|
| Ridge | `StandardScaler` → `Ridge(alpha=10)` | Stable linear baseline on tabular features |
| GBT | 100 trees (CV) / 200 trees (final), max_depth 3–4, lr 0.05 | Non-linear interactions |
| Confidence intervals | XGBoost quantile regression (10th / 90th) | Per-fold prediction bands; fallback to empirical residual bands |

Feature importance charts combine normalized Ridge |coefficients| and GBT gain importances.

### 5. Walk-forward cross-validation

Implemented in `pipeline/train.py` → `walk_forward_cv`:

```
For k = min_train … n−1:
  Train on quarters 1…k
  Predict quarter k+1
  Record error, direction, confidence band
```

| Parameter | Value |
|-----------|-------|
| `min_train_size` | 8 quarters |
| Evaluation window | 2019Q1–2024Q3 (23 obs) |
| Folds produced | 15 (quarters 2021Q1–2024Q3 predicted) |
| Shuffling | None — strict temporal order |
| Primary variant | `alt_only` — alt-data columns with ≥ 20% non-zero quarter coverage |

**No random k-fold.** No future quarters in training set. This mirrors live deployment: at time T, only history ≤ T is available.

### 6. Ablation design

`pipeline/evaluation.py` → `run_ablation_cv` runs three isolated evaluations on the same fold structure:

| Variant | Feature set | Purpose |
|---------|-------------|---------|
| `alt_only` | Active alt-data columns only | **Primary research metric** — does alt-data alone work? |
| `baseline` | Lags + consensus + stock + temporal | Strong autoregressive benchmark |
| `full` | All features | Operational forecast combining both |

Comparing variants prevents inflating alt-data claims with revenue lags that dominate small-N panels.

---

## Data Sources

### Default (5 connectors, free)

| Source | Signals | Access | Required |
|--------|---------|--------|----------|
| **Google Trends** | Brand + title search interest | pytrends (rate-limited; 429 retry w/ backoff) | ✅ Yes |
| **Wikipedia** | Daily pageviews per article | Wikimedia REST API | ✅ Yes |
| **App Reviews** | Daily review count + avg rating | Google Play Store (Android only; iOS removed — flaky scraper) | Recommended |
| **SEC EDGAR** | Filing event counts | SEC API — requires `SEC_EDGAR_USER_AGENT` in `.env` | Recommended |
| **Yahoo Finance** | Forward EPS / revenue snapshot | yfinance | Recommended |

### Optional (auto-enabled when env vars set)

| Source | Env var | Signals |
|--------|---------|---------|
| IMDb (OMDb) | `OMDB_API_KEY` | Title ratings, vote counts |
| Reddit | `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` | Mention velocity, sentiment |
| Twitter/X | `RAPIDAPI_KEY` | Mention velocity, retweets |

### Disabled (stub only — raises `ConfigurationError`)

SimilarWeb, LinkedIn (paid APIs), Torrent (no stable public API).

---

## Scoring Rubric

`pipeline/scoring.py` — **no simulated subscores**. Total out of 100:

| Dimension | Max pts | Formula |
|-----------|--------:|---------|
| **Forecast accuracy** | 75 | MAPE: 0% → 40 pts, 20% → 0 pts (linear). Directional acc: 0–100% → 0–35 pts |
| **Data reliability** | 25 | `25 × (sources_succeeded / sources_attempted)` from last collection |

| Total | Grade |
|------:|-------|
| ≥ 75 + MAPE ≤ 20% + Dir ≥ 65% | Meets research targets |
| ≥ 50 | Partial — useful baseline |
| < 50 | Below targets |

Current run: **50.7** — MAPE target met, directional target missed, 4/5 sources in cache.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         run_pipeline.py                                 │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────┐    ┌──────────────┐    ┌─────────────────┐
│  Connectors   │───▶│  Validate +  │───▶│  Normalize      │
│  (5 default)  │    │  Schema drift│    │  UTC + z-score  │
└───────────────┘    └──────────────┘    └─────────────────┘
        │                                           │
        ▼                                           ▼
 data/raw/all_signals.parquet              pipeline/features.py
        │                                  (leakage-safe window)
        │                                           │
        │                                           ▼
        │                               data/processed/features.parquet
        │                                           │
        └───────────────────┬───────────────────────┘
                            ▼
              ┌─────────────────────────┐
              │  Walk-forward ablation CV │
              │  alt_only | baseline | full│
              │  Ridge + XGBoost ensemble │
              └─────────────────────────┘
                            │
            ┌───────────────┼───────────────┐
            ▼               ▼               ▼
     results/*.json    docs/metrics.json   dashboard/
     results/*.png     docs/*.png          (Streamlit)
     results/alerts.json
```

**Alerting:** Z-score anomalies, consensus divergence, and cadence-aware staleness checks fire during pipeline run; log written to `results/alerts.json`. Staleness checks skip when signal cache is not from a recent live collect (> 7 days old).

---

## Repository Layout

```
alt-data/
├── run_pipeline.py              # End-to-end orchestrator
├── pipeline/
│   ├── connectors/              # One module per data source
│   ├── collection_validate.py   # Post-collect + cache validation
│   ├── normalization.py         # UTC, z-score, entity canon
│   ├── features.py              # Quarterly feature matrix
│   ├── evaluation.py            # Ablation CV
│   ├── train.py                 # Walk-forward CV + ensemble
│   ├── scoring.py               # 0–100 honest scorecard
│   ├── publish.py               # docs/metrics.json + chart copy
│   └── alerting.py              # Threshold alerts
├── config/
│   ├── settings.yaml            # Model, CV, collection params
│   └── netflix_titles.yaml      # Keywords, titles, app IDs
├── data/
│   ├── ground_truth/nflx_revenue.csv   # 23 quarters (authoritative)
│   ├── raw/                     # Signal cache (gitignored live runs)
│   └── processed/               # Feature parquet
├── results/                     # CV JSON, charts, alerts (gitignored)
├── docs/                        # GitHub Pages static site
├── dashboard/app.py             # Streamlit UI
├── tests/                       # 52 unit + integration tests
└── .github/workflows/
    ├── ci.yml                   # pytest + pipeline smoke
    └── pages.yml                # Deploy docs on push to main
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- Copy `.env.example` → `.env`
- Set `SEC_EDGAR_USER_AGENT` (required for SEC collection on live runs)

### Install

```bash
pip install -r requirements.txt
```

### Run full pipeline (live collection, ~10–20 min)

```bash
PYTHONPATH=. python run_pipeline.py
```

### Re-train on cached signals (~1–3 min)

```bash
PYTHONPATH=. python run_pipeline.py --skip-collect
```

### Dashboard

```bash
streamlit run dashboard/app.py
```

### Docker (dashboard only)

```bash
docker compose up dashboard
```

### Other flags

| Flag | Effect |
|------|--------|
| `--force-refresh` | Re-collect all raw data |
| `--collect-only` | Collection phase only |
| `--skip-collect` | Use `data/raw/all_signals.parquet` (validated) |
| `--legacy` | Deprecated 3-source collector |

---

## Reproducibility & CI

### Tests

```bash
PYTHONPATH=. python -m pytest tests/ -v
```

52 tests cover connectors, feature engineering, ablation, publishing, alerting, schema drift, and an end-to-end smoke test mirroring CI.

### CI pipeline (`.github/workflows/ci.yml`)

1. Unit tests
2. Seed `tests/fixtures/sample_signals.parquet` → `data/raw/all_signals.parquet`
3. `run_pipeline.py --skip-collect` — full train + publish
4. Verify `docs/metrics.json`, charts, `results/alerts.json`

### GitHub Pages (`.github/workflows/pages.yml`)

Push to `main` rebuilds `docs/` from the CI fixture and deploys the static report. KPIs in `docs/index.html` load from `docs/metrics.json` at runtime — **not hardcoded**.

### Refresh CI fixture after successful live collection

```bash
PYTHONPATH=. python run_pipeline.py          # live collect first
PYTHONPATH=. python scripts/export_ci_fixture.py
git add tests/fixtures/sample_signals.parquet
```

---

## Outputs

| Path | Contents |
|------|----------|
| `results/cv_results.json` | Primary alt-only walk-forward CV (metrics + per-fold detail) |
| `results/ablation_revenue_usd_m.json` | All three model variants |
| `results/feature_coverage.json` | Non-zero alt columns per quarter |
| `results/model_score.json` | 0–100 scorecard |
| `results/alerts.json` | Pipeline-fired anomaly / staleness log |
| `results/collection_stats.json` | Per-source collect status (live runs) |
| `results/schema_drift.json` | Connector schema warnings (live runs) |
| `results/*.png` | Predicted vs actual, feature importance, scorecard |
| `docs/metrics.json` | GitHub Pages KPI payload |
| `data/processed/features.parquet` | Full quarterly feature matrix |

---

## Known Limitations

These are **measured findings**, not disclaimers buried in fine print:

1. **Small N (23 quarters)** — High variance; models can overfit. Treat all metrics as indicative, not definitive.
2. **Baseline beats alt-only** — Autoregressive revenue lags achieve 6.2% MAPE vs 14.7% alt-only. Alt signals do not yet dominate fundamentals at this scale.
3. **Directional accuracy below target** — 57.1% vs 65% goal. MAPE alone can look acceptable while quarter-over-quarter direction is weak.
4. **Partial review history** — Play Store pagination yields ~30% quarter coverage for review features; deep backfill requires multiple collects with higher `reviews_max_fetch`.
5. **Forward consensus only** — Yahoo snapshot is point-in-time, not a full historical analyst consensus time series.
6. **Google Trends rate limits** — HTTP 429 possible; connector retries with exponential backoff. Cached runs may include Trends data even when latest live collect fails.
7. **Correlation ≠ causation** — Search spikes and pageviews may reflect content cycles, not revenue drivers.
8. **Android-only reviews** — iOS scraper removed due to reliability issues.
9. **Not for trading** — Research and methodology demonstration only.

---

## License

Research use only. Not intended for investment or trading decisions.
