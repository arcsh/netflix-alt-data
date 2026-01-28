"""
Data Collection Module (FR-01 through FR-11)

Collects alternative data from three public sources:
  1. Google Trends — weekly search volume via pytrends (FR-01 to FR-04)
  2. Wikipedia — daily page views via Wikimedia REST API (FR-05 to FR-07)
  3. Play Store Reviews — Android review volume only (FR-08 to FR-11; iOS removed — flaky)

Each collector attempts the live API first. Raw data is cached; subsequent runs skip
re-collection unless --force-refresh is passed (FR-03).
"""

import argparse
import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.utils import (
    ensure_dirs,
    get_project_root,
    load_config,
    load_ground_truth,
    setup_logging,
)

logger = setup_logging()


# ---------------------------------------------------------------------------
# 1. Google Trends collector (FR-01 to FR-04)
# ---------------------------------------------------------------------------

def _fetch_trends_live(keywords: list, start: str, end: str, settings: dict) -> pd.DataFrame:
    """
    Fetch weekly Google Trends data for a list of keywords via pytrends.

    Queries keywords in batches of 5 (pytrends limit). Implements random sleep
    (3-8s per FR-04) and exponential backoff on HTTP 429.
    """
    from pytrends.request import TrendReq

    sleep_min = settings["collection"]["trends_sleep_min"]
    sleep_max = settings["collection"]["trends_sleep_max"]
    retry_max = settings["collection"]["trends_retry_max"]
    backoff_s = settings["collection"]["trends_backoff_seconds"]

    pytrends = TrendReq(hl="en-US", tz=360, timeout=(10, 25))
    all_records = []

    # Process in batches of 5 (pytrends limit)
    for i in range(0, len(keywords), 5):
        batch = keywords[i : i + 5]
        attempt = 0
        while attempt < retry_max:
            try:
                time.sleep(random.uniform(sleep_min, sleep_max))
                pytrends.build_payload(batch, timeframe=f"{start} {end}")
                df = pytrends.interest_over_time()
                if df.empty:
                    logger.warning(f"Empty response for batch {batch}")
                    break
                df = df.drop(columns=["isPartial"], errors="ignore")
                for kw in df.columns:
                    for date, val in df[kw].items():
                        all_records.append({"date": date, "keyword": kw, "value": int(val)})
                logger.info(f"Fetched Trends batch {i // 5 + 1}: {batch}")
                break
            except Exception as e:
                attempt += 1
                if "429" in str(e):
                    logger.warning(f"Rate limited (429). Backing off {backoff_s}s (attempt {attempt}/{retry_max})")
                    time.sleep(backoff_s)
                else:
                    logger.error(f"Trends API error for {batch}: {e}")
                    break

    if not all_records:
        raise RuntimeError("No Trends data collected from API")
    return pd.DataFrame(all_records)


def collect_google_trends(force_refresh: bool = False) -> Path:
    """
    Collect Google Trends data, with caching.

    Returns path to the saved CSV file.
    """
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    existing = sorted(raw_dir.glob("google_trends_*.csv"))

    if existing and not force_refresh:
        logger.info(f"Found existing Trends data: {existing[-1].name}. Skipping (use --force-refresh to re-collect).")
        return existing[-1]

    titles_config = load_config("netflix_titles.yaml")
    settings = load_config("settings.yaml")
    gt = load_ground_truth()

    # Gather all keywords
    from pipeline.utils import get_all_trends_keywords
    keywords = get_all_trends_keywords(titles_config)
    logger.info(f"Collecting Google Trends data for {len(keywords)} keywords...")

    today = datetime.now().strftime("%Y%m%d")
    output_path = raw_dir / f"google_trends_{today}.csv"
    start = settings.get("collection", {}).get("start_date", "2019-01-01")
    end = datetime.now().strftime("%Y-%m-%d")

    try:
        df = _fetch_trends_live(keywords, start, end, settings)
        df.to_csv(output_path, index=False)
        logger.info(f"Saved live Trends data → {output_path.name} ({len(df)} records)")
        return output_path
    except Exception as e:
        logger.warning(f"Google Trends live collection failed: {e}")
        if existing:
            logger.info(f"Using cached Trends data: {existing[-1].name}")
            return existing[-1]
        raise RuntimeError("Google Trends collection failed and no cache exists") from e


# ---------------------------------------------------------------------------
# 2. Wikipedia page views collector (FR-05 to FR-07)
# ---------------------------------------------------------------------------

def _fetch_wiki_live(articles: list, start: str, end: str, sleep: float) -> dict:
    """
    Fetch daily Wikipedia page views via the Wikimedia REST API.

    Queries per-article endpoint at daily granularity. Implements 0.5s sleep
    between requests per FR-06.
    """
    import requests

    base_url = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"
    headers = {"User-Agent": "AltDataRevenuePipeline/1.0 (research project; contact@example.com)"}
    result = {}

    for article in articles:
        url = f"{base_url}/en.wikipedia/all-access/user/{article}/daily/{start}/{end}"
        try:
            time.sleep(sleep)
            resp = requests.get(url, headers=headers, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                views = [{"date": item["timestamp"][:8], "views": item["views"]} for item in data.get("items", [])]
                result[article] = views
                logger.info(f"Fetched Wikipedia views for '{article}': {len(views)} days")
            else:
                logger.warning(f"Wikipedia API returned {resp.status_code} for '{article}'")
        except Exception as e:
            logger.error(f"Wikipedia API error for '{article}': {e}")

    if not result:
        raise RuntimeError("No Wikipedia data collected from API")
    return result


def collect_wikipedia(force_refresh: bool = False) -> Path:
    """
    Collect Wikipedia page view data, with caching.

    Returns path to the saved JSON file.
    """
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    existing = sorted(raw_dir.glob("wikipedia_views_*.json"))

    if existing and not force_refresh:
        logger.info(f"Found existing Wikipedia data: {existing[-1].name}. Skipping.")
        return existing[-1]

    titles_config = load_config("netflix_titles.yaml")
    settings = load_config("settings.yaml")
    gt = load_ground_truth()

    from pipeline.utils import get_all_wiki_articles
    articles = get_all_wiki_articles(titles_config)
    logger.info(f"Collecting Wikipedia page views for {len(articles)} articles...")

    today = datetime.now().strftime("%Y%m%d")
    output_path = raw_dir / f"wikipedia_views_{today}.json"
    start = settings.get("collection", {}).get("start_date", "2019-01-01")
    end = datetime.now().strftime("%Y-%m-%d")
    start_compact = start.replace("-", "")
    end_compact = end.replace("-", "")

    try:
        data = _fetch_wiki_live(articles, start_compact, end_compact, settings["collection"]["wiki_sleep"])
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved live Wikipedia data → {output_path.name} ({len(data)} articles)")
        return output_path
    except Exception as e:
        logger.warning(f"Wikipedia live collection failed: {e}")
        if existing:
            logger.info(f"Using cached Wikipedia data: {existing[-1].name}")
            return existing[-1]
        raise RuntimeError("Wikipedia collection failed and no cache exists") from e


# ---------------------------------------------------------------------------
# 3. App store reviews collector (FR-08 to FR-11)
# ---------------------------------------------------------------------------

def _fetch_android_reviews(app_id: str, count: int = 50000) -> list:
    """Fetch Android app reviews using google-play-scraper."""
    from google_play_scraper import reviews, Sort

    all_reviews = []
    token = None
    batch_size = min(count, 200)
    while len(all_reviews) < count:
        result, token = reviews(
            app_id, lang="en", country="us",
            sort=Sort.NEWEST, count=batch_size,
            continuation_token=token,
        )
        if not result:
            break
        all_reviews.extend(result)
        if token is None:
            break
        time.sleep(1)
    logger.info(f"Fetched {len(all_reviews)} Android reviews")
    return all_reviews


def _aggregate_reviews_weekly(android_reviews: list) -> pd.DataFrame:
    """Aggregate raw Android reviews to weekly counts and average ratings (FR-10)."""
    if not android_reviews:
        raise RuntimeError("No review data to aggregate")

    df = pd.DataFrame(android_reviews)
    date_col = "date" if "date" in df.columns else "at"
    df["date"] = pd.to_datetime(df[date_col])
    rating_col = "rating" if "rating" in df.columns else "score"
    df["rating"] = df[rating_col]
    df["week_start"] = df["date"].dt.to_period("W-MON").apply(lambda p: p.start_time)

    weekly = df.groupby("week_start").agg(
        review_count=("rating", "count"),
        avg_rating=("rating", "mean"),
    ).reset_index()
    weekly["avg_rating"] = weekly["avg_rating"].round(2)
    weekly["platform"] = "android"
    if "review" in df.columns:
        text_col = "review"
    elif "content" in df.columns:
        text_col = "content"
    else:
        text_col = None
    if text_col:
        df["text_len"] = df[text_col].fillna("").str.len()
        wk_len = df.groupby("week_start")["text_len"].mean().reset_index()
        wk_len.columns = ["week_start", "avg_text_length"]
        weekly = weekly.merge(wk_len, on="week_start", how="left")
    else:
        weekly["avg_text_length"] = 0
    weekly["avg_text_length"] = weekly["avg_text_length"].fillna(0).astype(int)
    return weekly


def collect_app_reviews(force_refresh: bool = False) -> Path:
    """
    Collect app store review volume, with caching.

    Returns path to the saved CSV file.
    """
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    existing = sorted(raw_dir.glob("app_reviews_weekly*.csv"))

    if existing and not force_refresh:
        logger.info(f"Found existing review data: {existing[-1].name}. Skipping.")
        return existing[-1]

    titles_config = load_config("netflix_titles.yaml")
    settings = load_config("settings.yaml")
    gt = load_ground_truth()
    app_cfg = titles_config["app_store"]
    start = settings.get("collection", {}).get("start_date", "2019-01-01")

    today = datetime.now().strftime("%Y%m%d")
    output_path = raw_dir / f"app_reviews_weekly_{today}.csv"

    try:
        android_reviews = _fetch_android_reviews(app_cfg["android"]["app_id"])
        df = _aggregate_reviews_weekly(android_reviews)

        df["week_start"] = pd.to_datetime(df["week_start"])
        min_date = df["week_start"].min()
        target_start = pd.Timestamp(start)

        if min_date > target_start:
            logger.warning(
                f"Live review data historical coverage ends at {min_date.date()}. "
                f"Cannot prepend data. Truncating coverage."
            )

        # FR-11: warn if fewer than 500 reviews in any 90-day window
        pdf = df.copy()
        pdf = pdf.sort_values("week_start")
        rolling = pdf.set_index("week_start")["review_count"].rolling("90D").sum()
        low = rolling[rolling < 500]
        if len(low) > 0:
            logger.warning(f"FR-11: android has {len(low)} 90-day windows with < 500 reviews")

        df.to_csv(output_path, index=False)
        logger.info(f"Saved live review data → {output_path.name} ({len(df)} rows)")
        return output_path
    except Exception as e:
        logger.warning(f"App review live collection failed: {e}")
        if existing:
            logger.info(f"Using cached review data: {existing[-1].name}")
            return existing[-1]
        raise RuntimeError("App review collection failed and no cache exists") from e


# ---------------------------------------------------------------------------
# 4. Ground truth — Netflix quarterly revenue (FR-13, FR-14)
# ---------------------------------------------------------------------------

def collect_ground_truth(force_refresh: bool = False) -> Path:
    """
    Validate/update Netflix quarterly revenue ground truth (FR-13).

    Priority order per PRD:
      (1) yfinance Financials attribute — for cross-validation
      (2) manual CSV in data/ground_truth/nflx_revenue.csv — authoritative source

    The manual CSV is always the authoritative source because yfinance quarterly
    period alignment can be unreliable (PRD Risk Section). yfinance is used for
    cross-validation when available.
    """
    root = get_project_root()
    csv_path = root / "data" / "ground_truth" / "nflx_revenue.csv"

    # Priority 1: Attempt yfinance cross-validation (FR-13)
    try:
        import yfinance as yf
        logger.info("Cross-validating ground truth via yfinance (FR-13, priority 1)...")
        nflx = yf.Ticker("NFLX")
        inc = nflx.quarterly_income_stmt
        if inc is not None and not inc.empty and "Total Revenue" in inc.index:
            yf_revenue = inc.loc["Total Revenue"].dropna()
            yf_rev_m = (yf_revenue / 1e6).round(0)
            logger.info(f"yfinance returned {len(yf_rev_m)} quarters of revenue data")
            # Cross-validate against manual CSV
            if csv_path.exists():
                manual = pd.read_csv(csv_path)
                manual_latest_rev = manual.iloc[-1]["revenue_usd_m"]
                yf_latest_rev = yf_rev_m.iloc[0]
                logger.info(
                    f"Cross-validation: yfinance latest=${yf_latest_rev:.0f}M, "
                    f"manual CSV latest=${manual_latest_rev:.0f}M"
                )
                if abs(yf_latest_rev - manual_latest_rev) > 500:
                    logger.warning(
                        "Large discrepancy between yfinance and manual CSV. "
                        "Verify data/ground_truth/nflx_revenue.csv against Netflix IR."
                    )
        else:
            logger.warning("yfinance returned no usable quarterly revenue data")
    except Exception as e:
        logger.warning(f"yfinance cross-validation skipped (non-blocking): {e}")

    # Priority 2: Manual CSV — authoritative source
    if not csv_path.exists():
        logger.critical("Ground truth CSV not found: data/ground_truth/nflx_revenue.csv")
        raise FileNotFoundError(f"Missing ground truth: {csv_path}")

    gt = pd.read_csv(csv_path)
    logger.info(
        f"Ground truth loaded: {len(gt)} quarters "
        f"({gt['quarter'].iloc[0]} → {gt['quarter'].iloc[-1]})"
    )
    return csv_path


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def collect_all(force_refresh: bool = False) -> dict:
    """Run all collectors (including ground truth validation) and return paths."""
    ensure_dirs()
    paths = {}
    paths["ground_truth"] = collect_ground_truth(force_refresh)
    paths["trends"] = collect_google_trends(force_refresh)
    paths["wikipedia"] = collect_wikipedia(force_refresh)
    paths["reviews"] = collect_app_reviews(force_refresh)
    logger.info("Data collection complete.")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect alternative data for Netflix revenue prediction")
    parser.add_argument("--force-refresh", action="store_true", help="Re-collect data even if cached files exist")
    args = parser.parse_args()
    collect_all(force_refresh=args.force_refresh)
