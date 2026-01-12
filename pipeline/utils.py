"""
Shared utilities for the Alternative Data Revenue Predictor pipeline.

Provides logging setup, config loading, and directory management.
"""

import logging
import os
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def get_project_root() -> Path:
    """Return the project root directory (parent of pipeline/)."""
    return Path(__file__).resolve().parent.parent


def setup_logging(level=logging.INFO) -> logging.Logger:
    """Configure and return the pipeline logger with console + file handlers."""
    logger = logging.getLogger("alt_data")
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    log_dir = get_project_root() / "logs"
    log_dir.mkdir(exist_ok=True)
    fh = logging.FileHandler(log_dir / "pipeline.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def load_config(config_name: str) -> dict:
    """Load a YAML config file from the config/ directory."""
    path = get_project_root() / "config" / config_name
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_ground_truth() -> pd.DataFrame:
    """Load Netflix quarterly revenue ground truth CSV."""
    path = get_project_root() / "data" / "ground_truth" / "nflx_revenue.csv"
    df = pd.read_csv(path, parse_dates=["quarter_start_date", "quarter_end_date", "earnings_date"])
    return df


def ensure_dirs():
    """Create all required output directories if they don't exist."""
    root = get_project_root()
    for d in ["data/raw", "data/processed", "data/ground_truth", "models", "results", "logs"]:
        (root / d).mkdir(parents=True, exist_ok=True)


def get_all_trends_keywords(titles_config: dict) -> list:
    """Extract all unique Google Trends keywords from the titles config."""
    keywords = set(titles_config.get("base_trends_keywords", []))
    for q_data in titles_config.get("quarters", {}).values():
        for show in q_data.get("top_shows", []):
            keywords.add(show["trends_keyword"])
    return sorted(keywords)


def get_all_wiki_articles(titles_config: dict) -> list:
    """Extract all unique Wikipedia article slugs from the titles config."""
    articles = set(titles_config.get("base_wiki_articles", []))
    for q_data in titles_config.get("quarters", {}).values():
        for show in q_data.get("top_shows", []):
            articles.add(show["wiki_article"])
    return sorted(articles)


def http_user_agent(service: str = "alt_data") -> str:
    """
    Build HTTP User-Agent per SEC/Wikimedia fair-use expectations.
    Set SEC_EDGAR_USER_AGENT or CONTACT_EMAIL in environment.
    """
    explicit = os.getenv("SEC_EDGAR_USER_AGENT", "").strip()
    if explicit:
        return explicit
    email = os.getenv("CONTACT_EMAIL", "").strip()
    if email:
        return f"AltDataPipeline/1.0 ({email})"
    return f"AltDataPipeline/1.0 ({service}@localhost)"

