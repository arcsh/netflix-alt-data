# Netflix Alternative Data Forecasting Study

End-to-end research pipeline: ingest public digital signals → quarterly features → walk-forward CV with ablation (alt-only / baseline / full).

**Not a production trading system.** N≈23 quarters (2019Q1–2024Q3). Primary metric = **alt-only MAPE**, not full-model accuracy.

**Full write-up:** [arcsh.github.io/post.html?slug=netflix-alt-data](https://arcsh.github.io/post.html?slug=netflix-alt-data)

**Source:** [github.com/arcsh/netflix-alt-data](https://github.com/arcsh/netflix-alt-data)

---

## Key Results

From latest CI fixture run (`tests/fixtures/sample_signals.parquet`, 15 walk-forward folds):

| Metric | Alt-only | Target | Status |
|--------|----------|--------|--------|
| MAPE | **14.7%** | ≤ 20% | ✅ |
| Directional accuracy | **57.1%** | ≥ 65% | ❌ |
| Model score | **50.7 / 100** | ≥ 75 | Partial |

| Ablation | MAPE | Dir. acc. |
|----------|-----:|----------:|
| Alt-only (primary) | 14.7% | 57.1% |
| Baseline (lags + market) | **6.2%** | 78.6% |
| Full model | 7.1% | 57.1% |

Baseline beats alt-only by 8.5 pp — alt signals supplementary, not dominant. See write-up for methodology, feature coverage, and charts.

---

## Quick Start

```bash
cp .env.example .env   # SEC_EDGAR_USER_AGENT required for live SEC collect
pip install -r requirements.txt

PYTHONPATH=. python run_pipeline.py              # live collect (~10–20 min)
PYTHONPATH=. python run_pipeline.py --skip-collect  # cached signals (~1–3 min)

streamlit run dashboard/app.py
docker compose up dashboard   # optional
```

---

## Data Sources (5 default, free)

| Source | Signal |
|--------|--------|
| Google Trends | Search interest (required) |
| Wikipedia | Pageviews (required) |
| Play Store | Review volume + ratings (Android only) |
| SEC EDGAR | Filing cadence |
| Yahoo Finance | EPS / forward revenue snapshot |

Optional with env vars: IMDb (`OMDB_API_KEY`), Reddit, Twitter/X. SimilarWeb / LinkedIn / Torrent = disabled stubs.

---

## Architecture

```
[Connectors] → validate → normalize → features.parquet → ablation CV → results/
                  ↑
           Parquet cache (data/raw/all_signals.parquet)
```

- **Primary score:** alt-only walk-forward MAPE + directional accuracy + source reliability
- **Ablation:** `alt_only` / `baseline` / `full` in `pipeline/evaluation.py`
- **Validation:** fails fast if Wikipedia or Google Trends missing on live collect

---

## Outputs

| File | Contents |
|------|----------|
| `results/cv_results.json` | Alt-only CV metrics + per-fold detail |
| `results/metrics.json` | Full metrics payload + limitations |
| `results/ablation_revenue_usd_m.json` | Three model variants |
| `results/*.png` | Predicted vs actual, feature importance, scorecard |
| `results/alerts.json` | Pipeline anomaly log |

---

## Testing & CI

```bash
PYTHONPATH=. python -m pytest tests/ -v
```

`.github/workflows/ci.yml` — unit tests + `run_pipeline.py --skip-collect` on CI fixture.

Refresh fixture after live collection:

```bash
PYTHONPATH=. python run_pipeline.py
PYTHONPATH=. python scripts/export_ci_fixture.py
git add tests/fixtures/sample_signals.parquet
```

---

## Known Limitations

- N≈23 quarters — overfit risk; baseline often beats alt-only
- Directional accuracy below target (57% vs 65%)
- Play Store reviews ~30% quarter coverage without deep backfill
- Google Trends rate limits (429) on live collect
- Research only — not for trading

Full discussion: [project write-up](https://arcsh.github.io/post.html?slug=netflix-alt-data)

---

## License

Research use only.
