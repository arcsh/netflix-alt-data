"""
Model Training — Ridge + XGBoost ensemble with walk-forward CV.

Uses shallow XGBoost (quantile CIs) + regularized Ridge on tabular alt-data
features. Walk-forward CV never trains on future quarters. Optional MLflow logging.
"""

import json
import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.models.xgboost_model import GBTModel
from pipeline.utils import get_project_root, load_config, setup_logging

logger = setup_logging()
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams["figure.dpi"] = 150


# ── Feature column helpers ─────────────────────────────────────

TARGET_COLS = {"quarter", "quarter_end_date", "earnings_date",
               "revenue_usd_m", "net_subscriber_adds_m", "total_subscribers_m",
               "streaming_revenue_usd_m", "churn_rate_proxy"}

def get_feature_columns(df: pd.DataFrame) -> list:
    """Return feature columns (exclude metadata and targets)."""
    return [c for c in df.columns if c not in TARGET_COLS]


def load_feature_matrix() -> pd.DataFrame:
    """Load processed feature matrix."""
    root = get_project_root()
    path = root / "data" / "processed" / "features.parquet"
    if not path.exists():
        path = root / "data" / "processed" / "features.csv"
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    logger.info(f"Loaded feature matrix: {len(df)} quarters, {len(df.columns)} columns")
    return df


# ── Walk-forward CV ─────────────────────────────────────────────

def _residual_ci(preds: np.ndarray, actuals: np.ndarray, pred: float) -> tuple[float, float]:
    """Empirical residual bands from prior CV folds (80% interval)."""
    if len(preds) < 2:
        return pred * 0.9, pred * 1.1
    residuals = np.abs(preds - actuals)
    margin = float(np.percentile(residuals, 80))
    return pred - margin, pred + margin


def walk_forward_cv(df: pd.DataFrame, target_col: str, min_train: int = 8,
                    use_ensemble: bool = True, ensemble_weights: dict | None = None,
                    feature_cols: list | None = None) -> dict:
    """
    Walk-forward cross-validation (DSD Section 6.3).

    Train on quarters 1..k, predict quarter k+1, for k in [min_train, n-1].
    Returns dict with per-fold predictions, actuals, and aggregate metrics.
    """
    feature_cols = feature_cols or get_feature_columns(df)
    X = df[feature_cols].fillna(0).values
    y = df[target_col].values
    quarters = df["quarter"].values
    n = len(df)

    if n <= min_train:
        logger.warning(f"Not enough data for CV: {n} quarters, need > {min_train}")
        min_train = max(4, n - 2)

    logger.info(f"Walk-forward CV: target={target_col}, {n} obs, min_train={min_train}")
    logger.info(f"Features ({len(feature_cols)}): {feature_cols}")

    predictions, actuals, fold_quarters, fold_details = [], [], [], []
    confidence_lower, confidence_upper = [], []
    weights = ensemble_weights or {"gbt": 0.5, "ridge": 0.5}
    gbt_w = weights.get("gbt", 0.5)
    ridge_w = weights.get("ridge", 0.5)
    w_total = gbt_w + ridge_w or 1.0
    gbt_w, ridge_w = gbt_w / w_total, ridge_w / w_total

    for split_idx in range(min_train, n):
        X_train, y_train = X[:split_idx], y[:split_idx]
        X_test, y_test = X[split_idx:split_idx + 1], y[split_idx:split_idx + 1]

        if use_ensemble:
            # Model A: Gradient Boosted Trees
            try:
                gbt = GBTModel({"n_estimators": 100, "max_depth": 3, "learning_rate": 0.05})
                gbt.train(X_train, y_train, feature_cols)
                gbt_pred, gbt_lo, gbt_hi = gbt.predict(X_test)
            except Exception as e:
                logger.warning(f"GBT failed, using Ridge-only for this fold: {e}")
                gbt_pred = np.array([float(
                    make_pipeline(StandardScaler(), Ridge(alpha=10.0, random_state=42))
                    .fit(X_train, y_train).predict(X_test)[0]
                )])
                gbt_lo = gbt_hi = gbt_pred

            ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0, random_state=42))
            ridge.fit(X_train, y_train)
            ridge_pred = ridge.predict(X_test)

            pred = float(gbt_w * gbt_pred[0] + ridge_w * ridge_pred[0])
            if gbt_lo is not gbt_hi or (gbt_lo[0] != gbt_hi[0]):
                lo = float(gbt_w * gbt_lo[0] + ridge_w * ridge_pred[0])
                hi = float(gbt_w * gbt_hi[0] + ridge_w * ridge_pred[0])
            elif predictions:
                lo, hi = _residual_ci(np.array(predictions), np.array(actuals), pred)
            else:
                lo, hi = float(gbt_lo[0]), float(gbt_hi[0])
        else:
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.0, random_state=42))
            model.fit(X_train, y_train)
            pred = float(model.predict(X_test)[0])
            lo, hi = _residual_ci(
                np.array(predictions), np.array(actuals), pred
            ) if predictions else (pred * 0.9, pred * 1.1)

        predictions.append(pred)
        actuals.append(float(y_test[0]))
        fold_quarters.append(quarters[split_idx])
        confidence_lower.append(lo)
        confidence_upper.append(hi)

        error = abs(pred - y_test[0])
        pct_error = error / y_test[0] * 100 if y_test[0] != 0 else 0
        fold_details.append({
            "quarter": quarters[split_idx],
            "actual": float(y_test[0]),
            "predicted": round(pred, 1),
            "confidence_lower": round(lo, 1),
            "confidence_upper": round(hi, 1),
            "error": round(error, 1),
            "pct_error": round(pct_error, 2),
            "train_size": split_idx,
        })
        logger.info(
            f"  Fold {split_idx - min_train + 1}: {quarters[split_idx]} | "
            f"Actual={y_test[0]:.0f} Pred={pred:.0f} Error={pct_error:.1f}%"
        )

    preds = np.array(predictions)
    acts = np.array(actuals)
    rmse = float(np.sqrt(np.mean((preds - acts) ** 2)))
    mae = float(np.mean(np.abs(preds - acts)))
    mape = float(np.mean(np.abs((preds - acts) / acts)) * 100) if np.all(acts != 0) else 0

    # Directional accuracy
    if len(preds) > 1:
        pred_dir = np.sign(np.diff(preds))
        actual_dir = np.sign(np.diff(acts))
        dir_accuracy = float(np.mean(pred_dir == actual_dir) * 100)
    else:
        dir_accuracy = 0.0

    results = {
        "target": target_col,
        "metrics": {
            "rmse_usd_m": round(rmse, 1),
            "mae_usd_m": round(mae, 1),
            "mape_pct": round(mape, 2),
            "directional_accuracy_pct": round(dir_accuracy, 1),
            "n_folds": len(predictions),
        },
        "folds": fold_details,
        "predictions": predictions,
        "actuals": actuals,
        "quarters": list(fold_quarters),
        "confidence_lower": confidence_lower,
        "confidence_upper": confidence_upper,
    }

    logger.info(f"CV results: RMSE=${rmse:.0f}M MAE=${mae:.0f}M MAPE={mape:.1f}% DirAcc={dir_accuracy:.0f}%")
    return results


# ── Final model training ────────────────────────────────────────

def train_final_model(df: pd.DataFrame, target_col: str, params: dict = None):
    """Train final model on ALL available data."""
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].fillna(0).values
    y = df[target_col].values

    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=(params or {}).get("alpha", 10.0), fit_intercept=True, random_state=42)
    )
    model.fit(X, y)

    # Also train GBT
    try:
        gbt = GBTModel({"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05})
        gbt.train(X, y, feature_cols)
        logger.info(f"Final GBT model trained on {len(X)} quarters for {target_col}")
    except Exception:
        gbt = None

    logger.info(f"Final Ridge model trained on {len(X)} quarters for {target_col}")
    return model, gbt


# ── Plotting ────────────────────────────────────────────────────

def _ensemble_importance(model, gbt, feature_names: list) -> dict[str, float]:
    """Combine normalized Ridge |coef| and GBT gain importances."""
    scores: dict[str, float] = {n: 0.0 for n in feature_names}
    n_parts = 0

    try:
        ridge = model.named_steps["ridge"]
        coefs = np.abs(ridge.coef_)
        if coefs.sum() > 0:
            coefs = coefs / coefs.sum()
        for n, v in zip(feature_names, coefs):
            scores[n] += float(v)
        n_parts += 1
    except (AttributeError, KeyError):
        pass

    if gbt is not None:
        gbt_imp = gbt.get_feature_importance()
        if gbt_imp:
            vals = np.array([gbt_imp.get(n, 0.0) for n in feature_names], dtype=float)
            if vals.sum() > 0:
                vals = vals / vals.sum()
            for n, v in zip(feature_names, vals):
                scores[n] += float(v)
            n_parts += 1

    if n_parts == 0:
        return {}
    if n_parts > 1:
        scores = {k: v / n_parts for k, v in scores.items()}
    return scores


def plot_feature_importance(model, feature_names: list, output_path: Path, gbt=None):
    """Plot ensemble feature importance (Ridge + GBT when available)."""
    mapped = _ensemble_importance(model, gbt, feature_names)
    if not mapped:
        logger.warning("Cannot extract feature importance for plot")
        return
    sorted_imp = sorted(mapped.items(), key=lambda x: x[1], reverse=True)
    names = [x[0] for x in sorted_imp]
    values = [x[1] for x in sorted_imp]

    fig, ax = plt.subplots(figsize=(10, max(6, len(names) * 0.35)))
    colors = sns.color_palette("viridis", len(names))
    ax.barh(range(len(names)), values, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    title_suffix = "Ridge + GBT" if gbt is not None else "Ridge"
    ax.set_xlabel("Normalized importance", fontsize=11)
    ax.set_title(f"Feature Importance ({title_suffix})", fontsize=13, fontweight="bold")

    for i in range(min(3, len(values))):
        ax.annotate(f"  {values[i]:.1f}", xy=(values[i], i), va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Feature importance chart → {output_path.name}")


def plot_predicted_vs_actual(cv_results: dict, output_path: Path):
    """Plot predicted vs actual with confidence bands."""
    quarters = cv_results["quarters"]
    preds = cv_results["predictions"]
    actuals = cv_results["actuals"]
    metrics = cv_results["metrics"]
    ci_lo = cv_results.get("confidence_lower", [p * 0.9 for p in preds])
    ci_hi = cv_results.get("confidence_upper", [p * 1.1 for p in preds])
    target = cv_results.get("target", "revenue_usd_m")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Left: time series with confidence bands
    x = range(len(quarters))
    ax1.fill_between(x, ci_lo, ci_hi, alpha=0.15, color="#FF5722", label="80% CI")
    ax1.plot(x, actuals, "o-", color="#2196F3", linewidth=2, markersize=8, label="Actual", zorder=3)
    ax1.plot(x, preds, "s--", color="#FF5722", linewidth=2, markersize=8, label="Predicted", zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(quarters, rotation=45, ha="right", fontsize=9)
    ax1.set_ylabel(f"{target} (USD M)" if "revenue" in target else target, fontsize=11)
    ax1.set_title(f"Predicted vs Actual — {target}", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Right: scatter
    all_vals = actuals + preds
    lo, hi = min(all_vals) * 0.95, max(all_vals) * 1.05
    ax2.plot([lo, hi], [lo, hi], "--", color="gray", alpha=0.5, label="Perfect")
    ax2.scatter(actuals, preds, s=100, c="#2196F3", edgecolors="white", linewidth=1.5, zorder=3)
    for i, q in enumerate(quarters):
        ax2.annotate(q, (actuals[i], preds[i]), textcoords="offset points", xytext=(5, 5), fontsize=7)
    ax2.set_xlabel("Actual", fontsize=11)
    ax2.set_ylabel("Predicted", fontsize=11)
    dir_acc = metrics.get("directional_accuracy_pct", 0)
    ax2.set_title(
        f"RMSE=${metrics['rmse_usd_m']:.0f}M | MAE=${metrics['mae_usd_m']:.0f}M | "
        f"MAPE={metrics['mape_pct']:.1f}% | DirAcc={dir_acc:.0f}%",
        fontsize=10
    )
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_aspect("equal")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Predicted vs actual chart → {output_path.name}")


def plot_backtest_scorecard(cv_results: dict, output_path: Path, model_score: dict | None = None):
    """Plot measured walk-forward metrics only (no simulated subscores)."""
    from pipeline.scoring import evaluate_model_score

    metrics = cv_results["metrics"]
    score = model_score or evaluate_model_score(cv_results)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    labels = ["MAPE (%)", "Dir. Acc. (%)", "RMSE ($M)", "MAE ($M)", "CV folds"]
    values = [
        metrics.get("mape_pct", 0),
        metrics.get("directional_accuracy_pct", 0),
        metrics.get("rmse_usd_m", 0) / 100,  # scale for bar chart
        metrics.get("mae_usd_m", 0) / 100,
        metrics.get("n_folds", 0) * 5,
    ]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#FF9800", "#9C27B0"]
    ax.barh(labels, values, color=colors, height=0.55)
    ax.set_title("Walk-Forward CV Metrics", fontweight="bold")
    ax.axvline(20, color="red", linestyle="--", alpha=0.4, label="MAPE target")
    for i, v in enumerate(values):
        label = f"{metrics.get('mape_pct', 0):.1f}%" if i == 0 else (
            f"{metrics.get('directional_accuracy_pct', 0):.0f}%" if i == 1 else (
                f"${metrics.get('rmse_usd_m', 0):.0f}M" if i == 2 else (
                    f"${metrics.get('mae_usd_m', 0):.0f}M" if i == 3 else str(metrics.get('n_folds', 0))
                )
            )
        )
        ax.text(v + 0.5, i, label, va="center", fontsize=9)

    ax2 = axes[1]
    dims = score.get("dimensions", {})
    dim_labels = []
    dim_scores = []
    dim_max = []
    for key, data in dims.items():
        dim_labels.append(key.replace("_", " ").title())
        dim_scores.append(data.get("score", 0))
        dim_max.append(data.get("max", 0))
    x = np.arange(len(dim_labels))
    ax2.bar(x, dim_max, color="#E0E0E0", label="Max")
    ax2.bar(x, dim_scores, color="#4CAF50", label="Score")
    ax2.set_xticks(x)
    ax2.set_xticklabels(dim_labels, rotation=15, ha="right")
    ax2.set_ylim(0, max(dim_max) * 1.2 if dim_max else 100)
    ax2.set_title(f"Model Score: {score.get('total', 0)}/100", fontweight="bold")
    ax2.legend()

    plt.suptitle("Backtest Scorecard — Measured Results Only", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Backtest scorecard → {output_path.name}")


# ── MLflow tracking ─────────────────────────────────────────────

def log_to_mlflow(cv_results: dict, model, feature_names: list, target: str):
    """Log training run to MLflow (DSD Section 8)."""
    try:
        import mlflow
        import os

        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"file://{get_project_root() / 'mlruns'}")
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        mlflow.set_experiment("netflix-altdata")

        with mlflow.start_run(run_name=f"{target}_{datetime.now().strftime('%Y%m%d_%H%M')}"):
            # Log metrics
            for k, v in cv_results["metrics"].items():
                mlflow.log_metric(k, v)

            # Log params
            mlflow.log_param("target", target)
            mlflow.log_param("n_features", len(feature_names))
            mlflow.log_param("n_folds", cv_results["metrics"]["n_folds"])
            mlflow.log_param("features", str(feature_names))

            # Log model
            mlflow.sklearn.log_model(model, "model")

            logger.info(f"MLflow run logged for {target}")
    except Exception as e:
        logger.info(f"MLflow logging skipped (non-blocking): {e}")


# ── Scoring (measured only) ─────────────────────────────────────

def evaluate_model_score_report(cv_results: dict, collection_stats: dict | None = None) -> dict:
    """Delegate to pipeline.scoring — logs summary to console."""
    from pipeline.scoring import evaluate_model_score

    score = evaluate_model_score(cv_results, collection_stats)
    metrics = cv_results["metrics"]
    logger.info("=" * 60)
    logger.info("MODEL SCORE (alt-data-only walk-forward CV + source reliability)")
    logger.info("=" * 60)
    logger.info(
        f"  Alt-only MAPE={metrics.get('mape_pct', 0):.1f}% | "
        f"DirAcc={metrics.get('directional_accuracy_pct', 0):.0f}% | "
        f"Folds={metrics.get('n_folds', 0)}"
    )
    ablation = cv_results.get("ablation_summary", {})
    if ablation.get("full_mape_pct") is not None:
        logger.info(
            f"  Full model MAPE={ablation['full_mape_pct']:.1f}% | "
            f"Baseline MAPE={ablation.get('baseline_mape_pct', 'n/a')}"
        )
    logger.info(f"  TOTAL: {score['total']}/100 — {score['grade']}")
    logger.info("=" * 60)
    return score


# ── Main entry point ────────────────────────────────────────────

def run_training(collection_stats: dict | None = None) -> dict:
    """
    End-to-end training pipeline with ablation (alt_only / baseline / full).

    Primary CV results returned for scoring use alt_only metrics.
    """
    from pipeline.evaluation import feature_coverage_report, run_ablation_cv

    root = get_project_root()
    settings = load_config("settings.yaml")
    model_params = settings.get("model", {})
    min_train = settings.get("cv", {}).get("min_train_size", 8)
    ensemble_weights = settings.get("ensemble", {"gbt": 0.5, "ridge": 0.5})

    df = load_feature_matrix()
    feature_cols = get_feature_columns(df)

    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    coverage = feature_coverage_report(df)
    with open(results_dir / "feature_coverage.json", "w") as f:
        json.dump(coverage, f, indent=2)
    logger.info(
        f"Alt-data coverage: {coverage['quarters_with_any_alt_signal']}/"
        f"{coverage['total_quarters']} quarters, avg column coverage "
        f"{coverage['avg_coverage_pct']:.1f}%"
    )

    all_results = {}
    ablation = {}

    targets = ["revenue_usd_m"]
    if "net_subscriber_adds_m" in df.columns and df["net_subscriber_adds_m"].notna().sum() > 0:
        targets.append("net_subscriber_adds_m")

    for target in targets:
        target_df = df[df[target].notna()].copy()
        if len(target_df) < min_train + 1:
            logger.warning(f"Not enough data for {target}: {len(target_df)} quarters")
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"TRAINING: {target}")
        logger.info(f"{'='*60}")

        ablation[target] = run_ablation_cv(
            target_df, target, min_train, ensemble_weights=ensemble_weights
        )
        cv_results = ablation[target]["alt_only"]
        all_results[target] = cv_results

        with open(results_dir / f"ablation_{target}.json", "w") as f:
            json.dump(
                {k: v for k, v in ablation[target].items() if k != "summary"},
                f,
                indent=2,
                default=str,
            )

        with open(results_dir / f"cv_results_{target}.json", "w") as f:
            json.dump(cv_results, f, indent=2)

        model, gbt = train_final_model(target_df, target, model_params)
        with open(models_dir / f"ridge_{target}.pkl", "wb") as f:
            pickle.dump(model, f)
        if gbt:
            with open(models_dir / f"gbt_{target}.pkl", "wb") as f:
                pickle.dump(gbt, f)

        from pipeline.evaluation import alt_data_feature_columns
        plot_feature_importance(
            model,
            alt_data_feature_columns(target_df),
            results_dir / f"feature_importance_{target}.png",
            gbt=gbt,
        )
        plot_predicted_vs_actual(cv_results, results_dir / f"predicted_vs_actual_{target}.png")
        log_to_mlflow(cv_results, model, feature_cols, target)

    primary = all_results.get("revenue_usd_m", all_results.get(targets[0], {}))
    primary["ablation_summary"] = ablation.get("revenue_usd_m", {}).get("summary", {})
    primary["feature_coverage"] = coverage

    with open(results_dir / "cv_results.json", "w") as f:
        json.dump(primary, f, indent=2)

    if "revenue_usd_m" in all_results:
        rev_df = df[df["revenue_usd_m"].notna()]
        model, gbt = train_final_model(rev_df, "revenue_usd_m", model_params)
        with open(models_dir / "ridge_final.pkl", "wb") as f:
            pickle.dump(model, f)
        plot_feature_importance(
            model, alt_data_feature_columns(rev_df), results_dir / "feature_importance.png", gbt=gbt
        )
    plot_predicted_vs_actual(primary, results_dir / "predicted_vs_actual.png")

    model_score = evaluate_model_score_report(primary, collection_stats)
    plot_backtest_scorecard(primary, results_dir / "backtest_scorecard.png", model_score)

    with open(results_dir / "model_score.json", "w") as f:
        json.dump(model_score, f, indent=2)
    with open(results_dir / "score.json", "w") as f:
        json.dump(model_score, f, indent=2)

    if len(all_results) > 1:
        with open(results_dir / "all_target_results.json", "w") as f:
            json.dump({k: v["metrics"] for k, v in all_results.items()}, f, indent=2)

    return primary


if __name__ == "__main__":
    run_training()
