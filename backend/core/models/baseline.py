import numpy as np

from .base import Forecaster


class Naive(Forecaster):
    name = "Naive"

    def fit(self, panel, h, train_end):
        self.k = h
        return self

    def predict(self, panel, dates):
        full = panel.y.index.union(dates)
        return panel.y.reindex(full).shift(self.k).loc[dates]


class SeasonalNaive7(Naive):
    """Cùng thứ gần nhất đã biết: trễ = bội số 7 nhỏ nhất >= h."""

    name = "SeasonalNaive7"

    def fit(self, panel, h, train_end):
        self.k = 7 * int(np.ceil(h / 7))
        return self
