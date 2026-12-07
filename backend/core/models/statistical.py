"""ETS và SARIMAX, mỗi di tích một mô hình. Tham số cố định, trạng thái lọc tới ngày gốc t."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..calendar_vn import holidays
from ..events import event_features_known, event_features_origin
from ..weather import weather_features
from .base import Forecaster


def h_step(res, h: int) -> np.ndarray:
    """Phần tử i là dự báo cho ngày i+h khi đứng ở ngày gốc i.

    predicted_state[:, i+1] = E[trạng thái i+1 | dữ liệu <= i], nên chỉ dùng dữ liệu tới i.
    """
    fr = res.filter_results
    T, Z = fr.transition[:, :, 0], fr.design[0, :, 0]
    return Z @ np.linalg.matrix_power(T, h - 1) @ fr.predicted_state[:, 1:]


class _Stat(Forecaster):
    def _series(self, panel, dest):
        """log1p, ngày bất thường = NaN để Kalman bỏ qua khi cập nhật."""
        return np.log1p(panel.y[dest]).mask(panel.abnormal[dest])

    def fit(self, panel, h, train_end):
        self.h, self.res = h, {}
        for dest in panel.destinations:
            s = self._series(panel, dest)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.res[dest] = self._fit_one(panel, s[s.index <= train_end].asfreq("D"), dest)
        return self

    def predict(self, panel, dates):
        out = {}
        idx = pd.date_range(panel.y.index.min(), max(dates.max(), panel.y.index.max()))
        for dest in panel.destinations:
            s = self._series(panel, dest).reindex(idx)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = self._apply(panel, dest, s)
            f = np.full(len(idx), np.nan)
            f[self.h:] = h_step(res, self.h)[: len(idx) - self.h]
            f = pd.Series(f + self._det(panel, dest, idx), index=idx)
            out[dest] = np.expm1(f.loc[dates]).clip(lower=0)
        return pd.DataFrame(out, index=dates)

    def _det(self, panel, dest, idx):
        return np.zeros(len(idx))


class ETS(_Stat):
    """Không nhận biến ngoài (ExponentialSmoothing của statsmodels không có exog) nên giống nhau ở mọi biến thể B2."""

    name = "ETS"

    def _fit_one(self, panel, s, dest):
        return ExponentialSmoothing(s, trend=True, damped_trend=True, seasonal=7,
                                    initialization_method="estimated").fit(disp=0, maxiter=300)

    def _apply(self, panel, dest, s):
        return self.res[dest].apply(s)

    def get_params(self):
        return {"trend": "add damped", "seasonal": 7, "transform": "log1p"}


class Sarimax(_Stat):
    name = "SARIMAX"
    GRID = [(1, 1), (2, 1), (1, 2), (2, 2)]  # (p, q), chọn bằng AIC ở lần fit đầu (chỉ trên train)

    def __init__(self):
        self.order, self.cols = {}, {}

    def _exog(self, panel, dest, idx):
        """Ngày lễ + (nếu panel có) sự kiện, thời tiết. Loại biết trước lấy tại chính ngày s; loại không biết
        trước và thời tiết lấy tại ngày gốc s - h — hợp lệ vì mỗi h có một mô hình riêng."""
        X = holidays(idx)
        if panel.events is not None:
            X = X.join(event_features_known(idx, dest, panel.events))
            X = X.join(event_features_origin(idx, idx - pd.Timedelta(days=self.h), dest, panel.events))
        if panel.weather is not None:
            X = X.join(weather_features(panel.weather, self.h, idx))
        return X

    def _prep(self, panel, dest, s):
        """Đầu chuỗi chưa đủ thời tiết trễ: để y = NaN cho Kalman bỏ qua, exog điền 0."""
        X = self._exog(panel, dest, s.index)
        return s.mask(X.isna().any(axis=1).to_numpy()), X.fillna(0)

    def _fit_one(self, panel, s, dest):
        s, X = self._prep(panel, dest, s)
        if dest not in self.cols:
            # cột hằng trên mẫu học (vd closure chỉ rơi vào ngày bất thường đã bị bỏ) không ước lượng được hệ số
            ok = s.notna().to_numpy()
            self.cols[dest] = [c for c in X.columns if X.loc[ok, c].nunique() > 1]
        X = X[self.cols[dest]]
        best = None
        for p, q in ([self.order[dest]] if dest in self.order else self.GRID):
            r = SARIMAX(s, exog=X, order=(p, 1, q), seasonal_order=(0, 1, 1, 7)).fit(disp=0, maxiter=200)
            if best is None or r.aic < best.aic:
                best, self.order[dest] = r, (p, q)
        return best

    def _apply(self, panel, dest, s):
        s, X = self._prep(panel, dest, s)
        return self.res[dest].apply(s, exog=X[self.cols[dest]])

    def _det(self, panel, dest, idx):
        X = self._exog(panel, dest, idx).fillna(0)[self.cols[dest]]
        return X.to_numpy() @ self.res[dest].params[X.columns].to_numpy()

    def get_params(self):
        return {"order": {k: [p, 1, q] for k, (p, q) in self.order.items()},
                "seasonal_order": [0, 1, 1, 7], "exog": self.cols, "transform": "log1p"}
