#!/usr/bin/env python3
"""
Netflix Alt-Data Pipeline — Full Orchestrator.

Runs the complete pipeline end-to-end:
  1. Data Collection  — Live sources only (no synthetic/fake data)
  2. Normalization     — UTC, z-score, entity canonicalization
  3. Feature Engineering — Quarterly alt-data feature matrix
  4. Model Training    — Ridge + XGBoost ensemble (walk-forward CV)
  5. Output            — Charts, metrics, results/metrics.json

Usage:
    python run_pipeline.py                    # Full pipeline
    python run_pipeline.py --force-refresh    # Re-collect all data
    python run_pipeline.py --skip-collect     # Skip collection
    python run_pipeline.py --collect-only     # Only run collection
    python run_pipeline.py --legacy           # Use legacy 3-source pipeline
"""

import argparse
import os
import sys
import time

import pandas as pd

from pipeline.utils import ensure_dirs, setup_logging

logger = setup_logging()

# ── Active data sources (free APIs, no paid keys required) ───────
ACTIVE_SOURCES = [
    "google_trends",
    "wikipedia",
    "app_reviews",
    "sec_edgar",
    "earnings_estimates",
]

# Conditionally enable API-key sources if configured
if os.getenv("OMDB_API_KEY"):
    ACTIVE_SOURCES.append("imdb_rt")
if os.getenv("REDDIT_CLIENT_ID") and os.getenv("REDDIT_CLIENT_SECRET"):
    ACTIVE_SOURCES.append("reddit")
if os.getenv("RAPIDAPI_KEY"):
    ACTIVE_SOURCES.append("twitter")

# These are DISABLED (paid APIs):
#   "similarweb"  — requires paid subscription
#   "linkedin"    — requires paid subscription


def run_connectors(force_refresh: bool = False) -> pd.DataFrame:
    """
    Run ACTIVE data source connectors and return unified signals DataFrame.

    Only fetches real data. No synthetic/fake data generation.
    Connectors that fail are skipped with a warning.
    """
    from pipeline.connectors import ConnectorRegistry
    # Import all connectors to trigger registration
    from pipeline.connectors import (
        google_trends, app_reviews, reddit, twitter,
        similarweb, torrent, linkedin, sec_edgar,
        imdb_rt, earnings_estimates, wikipedia
    )
    from pipeline.normalization import normalize_signals
    from pipeline.schema_drift import SchemaDriftDetector

    drift_detector = SchemaDriftDetector()
    all_signals = []
    collection_stats = {"attempted": len(ACTIVE_SOURCES), "succeeded": 0, "sources": {}}
    drift_warnings: list = []

    logger.info(f"Active sources: {', '.join(ACTIVE_SOURCES)}")
    disabled = [s for s in ConnectorRegistry.all() if s not in ACTIVE_SOURCES]
    if disabled:
        logger.info(f"Disabled sources (no API key or paid): {', '.join(disabled)}")

    for name in ACTIVE_SOURCES:
        logger.info(f"  Collecting from: {name}")
        try:
            connector_class = ConnectorRegistry.get(name)
            connector = connector_class()
            df = connector.fetch_with_retry()
            if connector.validate(df):
                warnings = drift_detector.check(name, df)
                if warnings:
                    drift_warnings.extend(warnings)
                    for w in warnings:
                        logger.warning(f"  DRIFT: {w}")
                all_signals.append(df)
                collection_stats["succeeded"] += 1
                collection_stats["sources"][name] = {"status": "ok", "records": len(df)}
                logger.info(f"  ✓ {name}: {len(df)} records (LIVE)")
        except Exception as e:
            collection_stats["sources"][name] = {"status": "failed", "error": str(e)}
            logger.warning(f"  ✗ {name}: skipped — {e}")

    if not all_signals:
        logger.error("No data collected from any source!")
        sys.exit(1)

    combined = pd.concat(all_signals, ignore_index=True)
    logger.info(f"Combined signals: {len(combined)} records from {len(all_signals)} live sources")

    from pipeline.collection_validate import validate_collection
    succeeded = set(collection_stats.get("sources", {}).keys())
    val_errors = validate_collection(combined, succeeded)
    if val_errors:
        for err in val_errors:
            logger.error(f"Collection validation: {err}")
        raise RuntimeError(
            "Collection failed validation: " + "; ".join(val_errors)
        )

    normalized = normalize_signals(combined)
    return normalized, collection_stats


def run_legacy_collection(force_refresh: bool = False) -> dict:
    """Run legacy 3-source collection pipeline."""
    from pipeline.collect import collect_all
    return collect_all(force_refresh=force_refresh)


def main():
    parser = argparse.ArgumentParser(
        description="Netflix Alt-Data Pipeline — End-to-end orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--force-refresh", action="store_true",
                        help="Re-collect all raw data")
    parser.add_argument("--skip-collect", action="store_true",
                        help="Skip data collection, use existing data")
    parser.add_argument("--collect-only", action="store_true",
                        help="Only run data collection")
    parser.add_argument("--legacy", action="store_true",
                        help="Use legacy 3-source pipeline (Trends, Wikipedia, App Reviews)")
    args = parser.parse_args()

    start = time.time()
    logger.info("=" * 70)
    logger.info("NETFLIX ALT-DATA PIPELINE — START")
    logger.info("=" * 70)

    ensure_dirs()
    if not args.skip_collect:
        ua = os.getenv("SEC_EDGAR_USER_AGENT", "")
        if not ua or "example.com" in ua:
            logger.warning(
                "SEC_EDGAR_USER_AGENT not configured — sec_edgar collection will fail. "
                "Set in .env (see .env.example)."
            )
    signals = None
    collection_stats = None

    # ── Phase 1: Data Collection ────────────────────────────────
    if not args.skip_collect:
        logger.info("-" * 70)
        logger.info("PHASE 1: DATA COLLECTION")
        logger.info("-" * 70)

        if args.legacy:
            logger.warning("--legacy is deprecated; use default 5-source pipeline")
            logger.info("Running LEGACY 3-source collection...")
            paths = run_legacy_collection(force_refresh=args.force_refresh)
            logger.info(f"Raw data: {', '.join(str(p) for p in paths.values())}")
        else:
            logger.info(f"Running LIVE collection from {len(ACTIVE_SOURCES)} sources...")
            signals, collection_stats = run_connectors(force_refresh=args.force_refresh)
            logger.info(f"Normalized signals: {len(signals)} records")

            # Save raw signals
            from pipeline.utils import get_project_root
            raw_path = get_project_root() / "data" / "raw" / "all_signals.parquet"
            signals.to_parquet(raw_path, index=False, engine="pyarrow")
            logger.info(f"Saved raw signals → {raw_path.name}")

            import json
            stats_path = get_project_root() / "results" / "collection_stats.json"
            stats_path.parent.mkdir(parents=True, exist_ok=True)
            with open(stats_path, "w") as f:
                json.dump(collection_stats, f, indent=2)

            if drift_warnings:
                drift_path = get_project_root() / "results" / "schema_drift.json"
                drift_detector.save_report(drift_path)

        if args.collect_only:
            logger.info("--collect-only flag set. Stopping.")
            return
    else:
        logger.info("Skipping data collection (--skip-collect)")
        from pipeline.utils import get_project_root
        from pipeline.collection_validate import infer_collection_stats, validate_collection

        signals_path = get_project_root() / "data" / "raw" / "all_signals.parquet"
        if not signals_path.exists():
            logger.error(f"No cached signals at {signals_path}. Run without --skip-collect first.")
            sys.exit(1)

        from pipeline.normalization import normalize_signals
        raw = pd.read_parquet(signals_path)
        logger.info(f"Loaded existing signals: {len(raw)} records")
        signals = normalize_signals(raw)
        logger.info(f"Re-normalized signals (value_norm present: {'value_norm' in signals.columns})")

        succeeded = set(signals["source"].unique())
        val_errors = validate_collection(signals, succeeded)
        if val_errors:
            for err in val_errors:
                logger.error(f"Cached signal validation: {err}")
            raise RuntimeError(
                "Cached signals failed validation: " + "; ".join(val_errors)
            )

        collection_stats = infer_collection_stats(signals, len(ACTIVE_SOURCES))
        logger.info(
            f"Collection stats from cache: {collection_stats['succeeded']}/{collection_stats['attempted']} sources"
        )

    # ── Phase 2: Feature Engineering ────────────────────────────
    logger.info("-" * 70)
    logger.info("PHASE 2: FEATURE ENGINEERING")
    logger.info("-" * 70)
    from pipeline.features import build_features
    features = build_features(signals=signals)
    logger.info(f"Feature matrix: {features.shape[0]} quarters × {features.shape[1]} columns")

    # ── Phase 3: Model Training ─────────────────────────────────
    logger.info("-" * 70)
    logger.info("PHASE 3: MODEL TRAINING & EVALUATION")
    logger.info("-" * 70)
    from pipeline.train import run_training
    from pipeline.alerting import AlertManager
    from pipeline.publish import publish_results
    from pipeline.scoring import evaluate_model_score

    cv_results = run_training(collection_stats=collection_stats)

    alert_mgr = AlertManager()
    if signals is not None and not signals.empty:
        alert_mgr.check_zscore_anomalies(signals)
        latest_signal = pd.to_datetime(signals["timestamp"].max(), utc=True)
        if latest_signal >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7):
            last_ts = signals.groupby("source")["timestamp"].max().to_dict()
            alert_mgr.check_data_staleness(last_ts)
        else:
            logger.info("Skipping staleness alerts — signal cache is not from a recent live collect")

    if cv_results.get("predictions") and not features.empty:
        latest_pred = cv_results["predictions"][-1]
        if "nflx_consensus_revenue" in features.columns:
            latest_consensus = float(features["nflx_consensus_revenue"].iloc[-1])
            if latest_consensus > 0:
                alert_mgr.check_consensus_divergence(latest_pred, latest_consensus)

    import json
    from pipeline.utils import get_project_root
    alerts_path = get_project_root() / "results" / "alerts.json"
    alerts_path.parent.mkdir(parents=True, exist_ok=True)
    with open(alerts_path, "w") as f:
        json.dump(
            {
                "alerts": alert_mgr.get_alert_log(),
                "summary": alert_mgr.get_alert_summary(),
            },
            f,
            indent=2,
        )
    logger.info(f"Alert log → {alerts_path.name} ({alert_mgr.get_alert_summary().get('total', 0)} events)")

    metrics_path = publish_results(cv_results, collection_stats, signals)
    model_score = evaluate_model_score(cv_results, collection_stats)

    # ── Summary ─────────────────────────────────────────────────
    elapsed = time.time() - start
    metrics = cv_results.get("metrics", {})
    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"  Elapsed: {elapsed:.1f}s")
    succeeded = (collection_stats or {}).get("succeeded", "n/a")
    logger.info(f"  Sources succeeded: {succeeded}/{len(ACTIVE_SOURCES)}")
    logger.info(f"  Walk-forward CV RMSE: ${metrics.get('rmse_usd_m', 0):.0f}M")
    logger.info(f"  Walk-forward CV MAE:  ${metrics.get('mae_usd_m', 0):.0f}M")
    logger.info(f"  Walk-forward CV MAPE (alt-data only): {metrics.get('mape_pct', 0):.1f}%")
    ablation = cv_results.get("ablation_summary", {})
    if ablation.get("full_mape_pct") is not None:
        logger.info(f"  Full model MAPE (alt + baseline): {ablation['full_mape_pct']:.1f}%")
    if ablation.get("baseline_mape_pct") is not None:
        logger.info(f"  Baseline MAPE (lags + market): {ablation['baseline_mape_pct']:.1f}%")
    logger.info(f"  Directional Accuracy: {metrics.get('directional_accuracy_pct', 0):.0f}%")
    logger.info(f"  Model score: {model_score.get('total', 0)}/100 ({model_score.get('grade', '')})")
    logger.info("  Outputs:")
    logger.info("    data/processed/features.parquet")
    logger.info("    results/cv_results.json")
    logger.info("    results/model_score.json")
    logger.info(f"    {metrics_path}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
