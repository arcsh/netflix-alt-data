"""
XGBoost / LightGBM Model (DSD Section 6.2.A).

Gradient Boosted Trees for tabular alt-data features.
Outputs point estimate + confidence interval via quantile regression.
"""

import logging
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("alt_data")


class GBTModel:
    """Gradient Boosted Trees model with quantile regression for confidence intervals."""

    def __init__(self, params: dict = None):
        self.params = params or {}
        self.model = None
        self.model_lower = None  # 10th percentile
        self.model_upper = None  # 90th percentile
        self.feature_names = None

    def _get_params(self):
        return {
            "n_estimators": self.params.get("n_estimators", 200),
            "max_depth": self.params.get("max_depth", 4),
            "learning_rate": self.params.get("learning_rate", 0.05),
            "subsample": self.params.get("subsample", 0.8),
            "colsample_bytree": self.params.get("colsample_bytree", 0.8),
            "random_state": self.params.get("random_state", 42),
            "min_child_weight": self.params.get("min_child_weight", 3),
            "reg_alpha": self.params.get("reg_alpha", 0.1),
            "reg_lambda": self.params.get("reg_lambda", 1.0),
        }

    def train(self, X: np.ndarray, y: np.ndarray, feature_names: list = None):
        """Train the main model + quantile models for confidence intervals."""
        try:
            import xgboost as xgb

            p = self._get_params()
            self.feature_names = feature_names

            # Point estimate (squared error)
            self.model = xgb.XGBRegressor(**p, objective="reg:squarederror")
            self.model.fit(X, y, verbose=False)

            # Lower bound (10th percentile)
            self.model_lower = xgb.XGBRegressor(
                **{**p, "objective": "reg:quantileerror", "quantile_alpha": 0.1}
            )
            self.model_lower.fit(X, y, verbose=False)

            # Upper bound (90th percentile)
            self.model_upper = xgb.XGBRegressor(
                **{**p, "objective": "reg:quantileerror", "quantile_alpha": 0.9}
            )
            self.model_upper.fit(X, y, verbose=False)

            logger.info(f"GBT model trained on {len(y)} samples")
        except ImportError:
            # Fallback to LightGBM
            import lightgbm as lgb

            p = self._get_params()
            self.feature_names = feature_names

            train_data = lgb.Dataset(X, label=y)
            self.model = lgb.train(
                {"objective": "regression", "metric": "rmse", **p},
                train_data, num_boost_round=p.get("n_estimators", 200),
            )
            logger.info(f"LightGBM model trained on {len(y)} samples")

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict with confidence interval.

        Returns:
            (point_estimate, lower_bound, upper_bound)
        """
        if self.model is None:
            raise RuntimeError("Model not trained")

        point = self.model.predict(X)
        lower = self.model_lower.predict(X) if self.model_lower else point * 0.9
        upper = self.model_upper.predict(X) if self.model_upper else point * 1.1

        return point, lower, upper

    def get_feature_importance(self) -> dict:
        """Return feature importance scores from the main model."""
        if self.model is None:
            return {}
        try:
            importance = self.model.feature_importances_
            if self.feature_names:
                return dict(zip(self.feature_names, importance.tolist()))
            return dict(enumerate(importance.tolist()))
        except AttributeError:
            return {}
