from __future__ import annotations

import pandas as pd

from ..data import Panel


class Forecaster:
    """Giao diện chung. predict() cho ngày s chỉ được dùng panel.y tới ngày s-h."""

    name = "base"

    def fit(self, panel: Panel, h: int, train_end: pd.Timestamp) -> "Forecaster":
        raise NotImplementedError

    def predict(self, panel: Panel, dates: pd.DatetimeIndex) -> pd.DataFrame:
        raise NotImplementedError

    def get_params(self) -> dict:
        return {}
