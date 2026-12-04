import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from ..features import design, train_rows
from .base import Forecaster


class _Global(Forecaster):
    """Một mô hình chung 4 di tích, mục tiêu log1p."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, panel, h, train_end):
        self.h = h
        X, y = train_rows(panel, h, train_end)
        self.cols = list(X.columns)
        self.est = self._make().fit(X.to_numpy(), y)
        if hasattr(self.est, "n_jobs"):
            self.est.set_params(n_jobs=1)  # dự báo đơn luồng: cộng đa luồng làm lệch số thực (NFR-05)
        return self

    def predict(self, panel, dates):
        X = design(panel, self.h, dates)[self.cols]
        p = pd.Series(np.expm1(self.est.predict(X.to_numpy())), index=X.index)
        return p.unstack()[panel.destinations].clip(lower=0).loc[dates]


class RidgeM(_Global):
    name = "Ridge"

    def _make(self):
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    def get_params(self):
        return {"alpha": 1.0, "mode": "global"}


class RF(_Global):
    name = "RandomForest"
    P = dict(n_estimators=500, min_samples_leaf=2, max_features=0.5)

    def _make(self):
        return RandomForestRegressor(**self.P, random_state=self.seed, n_jobs=4)

    def get_params(self):
        return {**self.P, "mode": "global", "seed": self.seed}


class XGB(_Global):
    name = "XGBoost"
    P = dict(n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.8,
             min_child_weight=5)

    def _make(self):
        return XGBRegressor(**self.P, random_state=self.seed, n_jobs=4, tree_method="hist")

    def get_params(self):
        return {**self.P, "mode": "global", "seed": self.seed}
