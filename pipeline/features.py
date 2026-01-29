"""
Feature Engineering — quarterly alt-data feature matrix.

Implemented per-quarter features (within [quarter_start, earnings_date)):
  - Google Trends search mean/peak (brand + titles)
  - Wikipedia pageview totals
  - Play Store review volume, ratings, log-volume delta
  - Reddit/Twitter mention velocity + sentiment momentum (when configured)
  - SEC filing counts
  - Yahoo forward consensus EPS/revenue snapshot
  - IMDb title ratings/votes (when OMDB_API_KEY set)
  - Autoregressive lags + NFLX stock close (baseline columns, not alt-only CV)

Inactive connector columns (LinkedIn, SimilarWeb, torrent) are pruned when all-zero.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from pipeline.utils import get_project_root, load_config, setup_logging

logger = setup_logging()


def _safe_log_ratio(current, baseline, epsilon=1.0):
    """Safely compute log(current / baseline) avoiding div-by-zero."""
    if baseline <= 0:
        baseline = epsilon
    return float(np.log(max(current, epsilon) / baseline))


def compute_mention_velocity(signals: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """
    Mention velocity: Δ(mentions) / rolling_mean(mentions, {window}d).
    Spike detection relative to baseline.
    """
    mentions = signals[signals["metric_name"] == "mention_count"].copy()
    if mentions.empty:
        return pd.DataFrame(columns=["timestamp", "entity", "mention_velocity"])

    mentions = mentions.sort_values("timestamp")
    mentions["rolling_mean"] = mentions.groupby("entity")["value"].transform(
        lambda x: x.rolling(window, min_periods=3).mean()
    )
    mentions["delta"] = mentions.groupby("entity")["value"].diff()
    mentions["mention_velocity"] = mentions["delta"] / mentions["rolling_mean"].clip(lower=1)

    return mentions[["timestamp", "entity", "mention_velocity"]].dropna()


def compute_sentiment_momentum(signals: pd.DataFrame) -> pd.DataFrame:
    """
    Sentiment momentum: EMA(sentiment, 7d) - EMA(sentiment, 30d).
    Short vs. long-term sentiment divergence.
    """
    sentiment = signals[signals["metric_name"] == "sentiment_score"].copy()
    if sentiment.empty:
        return pd.DataFrame(columns=["timestamp", "entity", "sentiment_momentum"])

    sentiment = sentiment.sort_values("timestamp")
    sentiment["ema_7"] = sentiment.groupby("entity")["value"].transform(
        lambda x: x.ewm(span=7, min_periods=3).mean()
    )
    sentiment["ema_30"] = sentiment.groupby("entity")["value"].transform(
        lambda x: x.ewm(span=30, min_periods=7).mean()
    )
    sentiment["sentiment_momentum"] = sentiment["ema_7"] - sentiment["ema_30"]

    return sentiment[["timestamp", "entity", "sentiment_momentum"]].dropna()


def compute_review_volume_delta(signals: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """
    Review volume delta: log(reviews_today / reviews_7d_avg).
    App satisfaction trend.
    """
    reviews = signals[signals["metric_name"] == "review_count"].copy()
    if reviews.empty:
        return pd.DataFrame(columns=["timestamp", "entity", "review_volume_delta"])

    reviews = reviews.sort_values("timestamp")
    reviews["rolling_avg"] = reviews.groupby("entity")["value"].transform(
        lambda x: x.rolling(window, min_periods=3).mean()
    )
    reviews["review_volume_delta"] = reviews.apply(
        lambda row: _safe_log_ratio(row["value"], row["rolling_avg"]), axis=1
    )

    return reviews[["timestamp", "entity", "review_volume_delta"]].dropna()


def compute_hiring_signal(signals: pd.DataFrame) -> pd.DataFrame:
    """
    Hiring signal: job_postings_delta / total_headcount_proxy.
    Product velocity proxy.
    """
    jobs = signals[signals["metric_name"] == "total_job_postings"].copy()
    if jobs.empty:
        return pd.DataFrame(columns=["timestamp", "entity", "hiring_signal"])

    jobs = jobs.sort_values("timestamp")
    jobs["delta"] = jobs.groupby("entity")["value"].diff()
    jobs["headcount_proxy"] = jobs.groupby("entity")["value"].transform(
        lambda x: x.rolling(8, min_periods=2).mean()
    )
    jobs["hiring_signal"] = jobs["delta"] / jobs["headcount_proxy"].clip(lower=1)

    return jobs[["timestamp", "entity", "hiring_signal"]].dropna()


def compute_consensus_divergence(
    our_estimate: float, signals: pd.DataFrame
) -> float:
    """
    Consensus divergence: our_estimate - analyst_consensus.
    Alpha signal measure.
    """
    consensus = signals[signals["metric_name"] == "consensus_revenue"]
    if consensus.empty:
        return 0.0
    latest_consensus = consensus.sort_values("timestamp").iloc[-1]["value"]
    return float(our_estimate - latest_consensus)


def fetch_stock_quarterly_means(gt: pd.DataFrame) -> dict[str, float]:
    """Quarterly mean NFLX close price from yfinance (real market data)."""
    try:
        import yfinance as yf

        start = pd.to_datetime(gt["quarter_start_date"].min()).strftime("%Y-%m-%d")
        end = (pd.to_datetime(gt["quarter_end_date"].max()) + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        hist = yf.Ticker("NFLX").history(start=start, end=end)
        if hist.empty:
            logger.warning("yfinance returned no NFLX price history")
            return {}

        hist = hist.reset_index()
        hist["date"] = pd.to_datetime(hist["Date"]).dt.tz_localize(None)
        out = {}
        for _, row in gt.iterrows():
            ql = row["quarter"]
            q_start = pd.to_datetime(row["quarter_start_date"])
            q_end = pd.to_datetime(row["quarter_end_date"])
            window = hist[(hist["date"] >= q_start) & (hist["date"] <= q_end)]
            out[ql] = float(window["Close"].mean()) if not window.empty else 0.0
        return out
    except Exception as e:
        logger.warning(f"Stock price fetch skipped: {e}")
        return {}


def add_lag_and_market_features(features: pd.DataFrame, stock_by_quarter: dict) -> pd.DataFrame:
    """Autoregressive lags + consensus divergence + stock close (no look-ahead)."""
    features = features.sort_values("quarter").reset_index(drop=True)
    features["revenue_lag_1q"] = features["revenue_usd_m"].shift(1)
    features["revenue_lag_4q"] = features["revenue_usd_m"].shift(4)
    features["consensus_divergence"] = features["revenue_lag_1q"] - features["nflx_consensus_revenue"]
    features["nflx_stock_close_mean"] = features["quarter"].map(stock_by_quarter).fillna(0)
    return features


def build_quarterly_features(
    signals: pd.DataFrame,
    ground_truth: pd.DataFrame,
    titles_config: dict,
) -> pd.DataFrame:
    """
    Build the full DSD feature matrix from normalized signals.

    For each quarter, compute all DSD Section 5.1 features within the
    feature window [quarter_start, earnings_date).

    Returns wide DataFrame with one row per quarter.
    """
    rows = []

    for _, gt_row in ground_truth.iterrows():
        ql = gt_row["quarter"]
        q_start = pd.to_datetime(gt_row["quarter_start_date"])
        e_date = pd.to_datetime(gt_row["earnings_date"])
        window_end = e_date - pd.Timedelta(days=1)

        # Filter signals within feature window
        mask = (signals["timestamp"] >= pd.Timestamp(q_start, tz="UTC")) & \
               (signals["timestamp"] <= pd.Timestamp(window_end, tz="UTC"))
        q_signals = signals[mask]

        # ------ Company-level features (nflx.*) ------

        # Google Trends
        trends = q_signals[q_signals["source"] == "google_trends"]
        nflx_trends = trends[trends["entity"].isin(["NFLX", "Netflix"])]
        nflx_search_mean = float(nflx_trends["value"].mean()) if len(nflx_trends) > 0 else 0
        nflx_search_peak = float(nflx_trends["value"].max()) if len(nflx_trends) > 0 else 0

        # Wikipedia pageviews (brand + title articles)
        wiki = q_signals[q_signals["source"] == "wikipedia"]
        nflx_wiki_views = float(wiki["value"].sum()) if len(wiki) > 0 else 0

        # Mention velocity (from Reddit + Twitter)
        social = q_signals[q_signals["source"].isin(["reddit", "twitter"])]
        mv = compute_mention_velocity(social)
        nflx_mention_velocity = float(mv["mention_velocity"].mean()) if len(mv) > 0 else 0

        # Sentiment momentum
        sm = compute_sentiment_momentum(social)
        nflx_sentiment_momentum = float(sm["sentiment_momentum"].mean()) if len(sm) > 0 else 0

        # App reviews — daily aggregates from connector
        reviews = q_signals[q_signals["source"] == "app_reviews"]
        review_counts = reviews[reviews["metric_name"] == "review_count"]
        review_ratings = reviews[reviews["metric_name"] == "review_rating"]
        nflx_review_count = float(review_counts["value"].sum()) if len(review_counts) > 0 else 0
        nflx_avg_rating = float(review_ratings["value"].mean()) if len(review_ratings) > 0 else 0
        rvd = compute_review_volume_delta(reviews)
        nflx_review_delta = float(rvd["review_volume_delta"].mean()) if len(rvd) > 0 else 0

        # Hiring signal
        linkedin = q_signals[q_signals["source"] == "linkedin"]
        hs = compute_hiring_signal(linkedin)
        nflx_hiring_signal = float(hs["hiring_signal"].mean()) if len(hs) > 0 else 0

        # Web traffic
        web = q_signals[(q_signals["source"] == "similarweb") & (q_signals["metric_name"] == "monthly_visits")]
        nflx_web_traffic = float(web["value"].mean()) if len(web) > 0 else 0

        # Torrent demand
        torrent = q_signals[(q_signals["source"] == "torrent") & (q_signals["metric_name"] == "torrent_seeders")]
        nflx_torrent_demand = float(torrent["value"].mean()) if len(torrent) > 0 else 0

        # SEC filings count
        sec = q_signals[q_signals["source"] == "sec_edgar"]
        nflx_filings_count = float(len(sec[sec["metric_name"].str.startswith("filing_")]))

        # Consensus / EPS in feature window (historical EPS estimates are quarter-dated)
        earnings = q_signals[q_signals["source"] == "earnings_estimates"]
        eps_est = earnings[earnings["metric_name"] == "consensus_eps"]
        nflx_consensus_rev = float(
            earnings[earnings["metric_name"].str.startswith("forward_consensus_revenue")]["value"].mean()
        ) if len(earnings) > 0 else 0
        nflx_consensus_eps = float(eps_est["value"].mean()) if len(eps_est) > 0 else 0

        # ------ Title-level features (title.*) ------

        # IMDb ratings for top titles
        imdb = q_signals[(q_signals["source"] == "imdb_rt") & (q_signals["metric_name"] == "imdb_rating")]
        title_avg_imdb = float(imdb["value"].mean()) if len(imdb) > 0 else 0
        title_max_votes = float(
            q_signals[(q_signals["source"] == "imdb_rt") & (q_signals["metric_name"] == "imdb_votes")]["value"].max()
        ) if len(q_signals[q_signals["source"] == "imdb_rt"]) > 0 else 0

        # Title search volume (non-brand)
        title_trends = trends[~trends["entity"].isin(["NFLX", "Netflix", "Netflix new shows"])]
        title_search_peak = float(title_trends["value"].max()) if len(title_trends) > 0 else 0
        title_search_mean = float(title_trends["value"].mean()) if len(title_trends) > 0 else 0

        # ------ Temporal features ------
        quarter_num = int(ql[-1])
        year = int(ql[:4])

        row = {
            "quarter": ql,
            "quarter_end_date": gt_row["quarter_end_date"],
            "earnings_date": gt_row["earnings_date"],
            # Company-level features
            "nflx_search_mean": round(nflx_search_mean, 2),
            "nflx_search_peak": round(nflx_search_peak, 2),
            "nflx_wiki_pageviews": round(nflx_wiki_views, 0),
            "nflx_mention_velocity": round(nflx_mention_velocity, 4),
            "nflx_sentiment_momentum": round(nflx_sentiment_momentum, 4),
            "nflx_review_count": round(nflx_review_count, 0),
            "nflx_avg_rating": round(nflx_avg_rating, 3),
            "nflx_review_delta": round(nflx_review_delta, 4),
            "nflx_hiring_signal": round(nflx_hiring_signal, 4),
            "nflx_web_traffic": round(nflx_web_traffic, 0),
            "nflx_torrent_demand": round(nflx_torrent_demand, 0),
            "nflx_filings_count": nflx_filings_count,
            "nflx_consensus_revenue": round(nflx_consensus_rev, 0),
            "nflx_consensus_eps": round(nflx_consensus_eps, 3),
            # Title-level aggregated features
            "title_avg_imdb": round(title_avg_imdb, 2),
            "title_max_votes": round(title_max_votes, 0),
            "title_search_peak": round(title_search_peak, 2),
            "title_search_mean": round(title_search_mean, 2),
            # Temporal
            "quarter_num": quarter_num,
            "year": year,
            # Target variables
            "revenue_usd_m": gt_row["revenue_usd_m"],
            "net_subscriber_adds_m": gt_row.get("net_subscriber_adds_m", np.nan),
        }
        rows.append(row)

    features = pd.DataFrame(rows)
    stock_by_quarter = fetch_stock_quarterly_means(ground_truth)
    features = add_lag_and_market_features(features, stock_by_quarter)
    return prune_inactive_alt_columns(features)


def prune_inactive_alt_columns(features: pd.DataFrame) -> pd.DataFrame:
    """Drop alt-data columns that are all zero (connector never returned data)."""
    from pipeline.evaluation import alt_data_feature_columns

    alt_cols = alt_data_feature_columns(features)
    drop = [c for c in alt_cols if features[c].fillna(0).abs().sum() == 0]
    if drop:
        logger.info(f"Pruning inactive alt columns (no signal data): {drop}")
        features = features.drop(columns=drop)
    return features


def validate_no_leakage(features: pd.DataFrame):
    """Hard validation: ensure no look-ahead leakage (FR-17)."""
    logger.info("Running look-ahead leakage validation...")
    violations = []
    for _, row in features.iterrows():
        q_end = pd.to_datetime(row["quarter_end_date"])
        e_date = pd.to_datetime(row["earnings_date"])
        if e_date < q_end:
            violations.append(f"{row['quarter']}: earnings_date ({e_date.date()}) < quarter_end ({q_end.date()})")

    if violations:
        for v in violations:
            logger.error(f"LEAKAGE VIOLATION: {v}")
        logger.critical("Look-ahead leakage detected! Halting.")
        sys.exit(1)

    logger.info("✓ No look-ahead leakage detected.")


def build_features(signals: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    End-to-end feature engineering pipeline.

    If signals is None, loads from stored raw data and runs legacy pipeline.
    Otherwise, builds DSD Section 5 features from the signals DataFrame.
    """
    root = get_project_root()
    proc_dir = root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    # Load ground truth
    gt = pd.read_csv(
        root / "data" / "ground_truth" / "nflx_revenue.csv",
        parse_dates=["quarter_start_date", "quarter_end_date", "earnings_date"],
    )

    if signals is not None and not signals.empty:
        # New DSD pipeline
        titles_config = load_config("netflix_titles.yaml")
        logger.info(f"Building DSD features from {len(signals)} signal records...")
        features = build_quarterly_features(signals, gt, titles_config)
    else:
        # Legacy pipeline fallback (uses existing raw files)
        logger.info("No signals provided — running legacy feature pipeline...")
        features = _build_legacy_features(gt, root)

    # Validate
    validate_no_leakage(features)

    if "revenue_lag_1q" not in features.columns:
        if "nflx_consensus_revenue" not in features.columns:
            features["nflx_consensus_revenue"] = 0.0
        features = add_lag_and_market_features(features, fetch_stock_quarterly_means(gt))

    # Fill NaN
    nan_counts = features.isna().sum()
    has_nans = nan_counts[nan_counts > 0]
    if len(has_nans) > 0:
        logger.warning(f"NaN values found: {has_nans.to_dict()}. Filling with 0.")
        features = features.fillna(0)

    # Persist
    parquet_path = proc_dir / "features.parquet"
    csv_path = proc_dir / "features.csv"
    features.to_parquet(parquet_path, index=False, engine="pyarrow")
    features.to_csv(csv_path, index=False)
    logger.info(f"Saved feature matrix → {parquet_path.name} ({len(features)} quarters, {len(features.columns)} cols)")

    return features


def _build_legacy_features(gt, root):
    """Legacy feature builder from existing raw CSV/JSON files."""
    raw_dir = root / "data" / "raw"
    titles_config = load_config("netflix_titles.yaml")

    # Load raw data
    trends_files = sorted(raw_dir.glob("google_trends_*.csv"))
    wiki_files = sorted(raw_dir.glob("wikipedia_views_*.json"))
    review_files = sorted(raw_dir.glob("app_reviews_weekly*.csv"))

    trends = pd.read_csv(trends_files[-1], parse_dates=["date"]) if trends_files else pd.DataFrame()
    wiki_data = json.load(open(wiki_files[-1])) if wiki_files else {}
    reviews = pd.read_csv(review_files[-1], parse_dates=["week_start"]) if review_files else pd.DataFrame()

    # Build simple features (same as original pipeline)
    rows = []
    prev_brand_mean = None
    prev_wiki_total = None
    prev_review_total = None

    base_kw = titles_config.get("base_trends_keywords", ["Netflix"])
    quarters = titles_config.get("quarters", {})

    # Convert wiki to DF
    wiki_records = []
    for article, views_list in wiki_data.items():
        for entry in views_list:
            wiki_records.append({"date": pd.to_datetime(entry["date"]), "article": article, "views": entry["views"]})
    wiki_df = pd.DataFrame(wiki_records)
    if not wiki_df.empty:
        wiki_df = wiki_df.sort_values(["article", "date"])
        wiki_df["rolling_mean"] = wiki_df.groupby("article")["views"].transform(
            lambda x: x.rolling(30, min_periods=10).mean()
        )

    for _, gt_row in gt.iterrows():
        ql = gt_row["quarter"]
        q_start = pd.to_datetime(gt_row["quarter_start_date"])
        e_date = pd.to_datetime(gt_row["earnings_date"])
        window_end = e_date - pd.Timedelta(days=1)

        # Trends
        t_window = trends[(trends["date"] >= q_start) & (trends["date"] <= window_end)] if not trends.empty else pd.DataFrame()
        brand_kw = base_kw[0] if base_kw else "Netflix"
        t_brand = t_window[t_window["keyword"] == brand_kw]["value"] if not t_window.empty else pd.Series()
        brand_mean = t_brand.mean() if len(t_brand) > 0 else 0
        brand_qoq = (brand_mean - prev_brand_mean) if prev_brand_mean is not None else 0
        prev_brand_mean = brand_mean

        # Top shows peak
        show_peaks = []
        q_shows = quarters.get(ql, {}).get("top_shows", [])
        for show in q_shows:
            t_show = t_window[t_window["keyword"] == show["trends_keyword"]]["value"] if not t_window.empty else pd.Series()
            show_peaks.append(t_show.max() if len(t_show) > 0 else 0)
        top_shows_max = float(max(show_peaks)) if show_peaks else 0

        # Wiki
        w_window = wiki_df[(wiki_df["date"] >= q_start) & (wiki_df["date"] <= window_end)] if not wiki_df.empty else pd.DataFrame()
        w_netflix = w_window[w_window["article"] == "Netflix"]["views"] if not w_window.empty else pd.Series()
        wiki_total = int(w_netflix.sum()) if len(w_netflix) > 0 else 0
        wiki_qoq = (wiki_total - prev_wiki_total) if prev_wiki_total is not None else 0
        prev_wiki_total = wiki_total

        # Spike count
        w_nx = w_window[w_window["article"] == "Netflix"] if not w_window.empty else pd.DataFrame()
        spike_count = int((w_nx["views"] > 2 * w_nx["rolling_mean"]).sum()) if not w_nx.empty and "rolling_mean" in w_nx.columns else 0

        # Reviews
        r_window = reviews[(reviews["week_start"] >= q_start) & (reviews["week_start"] <= window_end)] if not reviews.empty else pd.DataFrame()
        total_reviews = int(r_window["review_count"].sum()) if not r_window.empty else 0
        reviews_qoq = (total_reviews - prev_review_total) if prev_review_total is not None else 0
        prev_review_total = total_reviews

        row = {
            "quarter": ql,
            "quarter_end_date": gt_row["quarter_end_date"],
            "earnings_date": gt_row["earnings_date"],
            "trends_brand_qoq": round(brand_qoq, 2),
            "trends_top_shows_max": round(top_shows_max, 2),
            "wiki_netflix_qoq": wiki_qoq,
            "wiki_spike_count": spike_count,
            "reviews_total_qoq": reviews_qoq,
            "quarter_num": int(ql[-1]),
            "revenue_usd_m": gt_row["revenue_usd_m"],
            "net_subscriber_adds_m": gt_row.get("net_subscriber_adds_m", np.nan),
        }
        rows.append(row)

    return pd.DataFrame(rows)
