from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.calendar_vn import holidays
from core.data import load_hue, read_files, validate
from core.features import design, lag_list
from core.metrics import dm_test, scores
from core.models import GRU, REGISTRY

DATA = Path(__file__).resolve().parents[2] / "data"
FILES = sorted(DATA.glob("hue_*.csv"))
DAY = pd.Timedelta(days=1)


@pytest.fixture(scope="module")
def panel():
    return load_hue(DATA)


def make(name):
    return GRU(seeds=(42,), max_epochs=2) if name == "GRU" else REGISTRY[name]()


def test_at01_sample_data():
    df = read_files(FILES)
    assert validate(df) == ([], [])
    assert df.groupby("destination").size().eq(1393).all()
    z = df[df.visitors == 0].groupby("destination").size().to_dict()
    assert z == {"Đại Nội": 4, "Tự Đức": 5, "Khải Định": 11, "Minh Mạng": 15}


def test_at02_duplicate_dates_are_named():
    df = read_files(FILES[:1])
    errors, _ = validate(pd.concat([df, df.iloc[[10, 20]]]))
    assert len(errors) == 1
    for i in (10, 20):
        assert str(df.date[i].date()) in errors[0]


def test_at03_closed_days_flagged(panel):
    assert panel.abnormal.loc["2025-10-28":"2025-10-30"].all().all()
    assert not panel.abnormal.loc[panel.dates("test")].any().any()


def test_lags_never_shorter_than_horizon():
    for h in (1, 7, 14, 30):
        assert min(lag_list(h)) >= h


@pytest.mark.parametrize("h", [1, 7, 14, 30])
def test_features_ignore_data_after_origin(panel, h):
    s = panel.dates("test")[50]
    y2 = panel.y.copy()
    y2.loc[y2.index > s - h * DAY] *= 7
    d = pd.DatetimeIndex([s])
    pd.testing.assert_frame_equal(design(panel, h, d), design(replace(panel, y=y2), h, d))


@pytest.mark.parametrize("name", list(REGISTRY))
@pytest.mark.parametrize("h", [1, 7, 30])
def test_models_do_not_leak(panel, name, h):
    """Sửa dữ liệu sau ngày gốc: dự báo không đổi. Sửa dữ liệu sau train_end: mô hình không đổi."""
    end = panel.dates("test")[0] - h * DAY
    s = panel.dates("test")[40]
    d = pd.DatetimeIndex([s])
    m = make(name).fit(panel, h, end)
    a = m.predict(panel, d).to_numpy()

    y2 = panel.y.copy()
    y2.loc[y2.index > s - h * DAY] *= 5
    b = m.predict(replace(panel, y=y2), d).to_numpy()
    np.testing.assert_allclose(a, b, rtol=1e-6)

    y3 = panel.y.copy()
    y3.loc[y3.index > end] *= 5
    c = make(name).fit(replace(panel, y=y3), h, end).predict(panel, d).to_numpy()
    np.testing.assert_allclose(a, c, rtol=1e-6)


@pytest.mark.parametrize("name", ["ETS", "SARIMAX"])
@pytest.mark.parametrize("h", [1, 7])
def test_h_step_matches_statsmodels_forecast(panel, name, h):
    """Dự báo nhanh từ bộ lọc Kalman phải trùng forecast() của statsmodels."""
    end = panel.dates("test")[0] - h * DAY
    m = make(name).fit(panel, h, end)
    fut = pd.date_range(end + DAY, periods=h)
    for dest in panel.destinations:
        kw = {"exog": holidays(fut)} if name == "SARIMAX" else {}
        ref = np.expm1(m.res[dest].forecast(h, **kw).iloc[-1])
        assert m.predict(panel, fut[-1:])[dest].iloc[0] == pytest.approx(ref, rel=1e-4)


@pytest.mark.parametrize("name", ["Ridge", "RandomForest", "XGBoost"])
def test_at06_reproducible(panel, name):
    d = panel.dates("test")
    a, b = (make(name).fit(panel, 1, d[0] - DAY).predict(panel, d).to_numpy() for _ in range(2))
    assert (a == b).all()


def test_metrics():
    r = scores([100, 0, 200], [110, 0, 180], [90, 10, 210])
    assert r["MAE"] == pytest.approx(10)
    assert r["sMAPE"] == pytest.approx(100 / 3 * (20 / 210 + 40 / 380))
    assert r["MAPE"] == pytest.approx(10)
    assert r["DA"] == 100
    y = np.arange(50.0)
    assert dm_test(y, y + 1 + np.sin(y) * .1, y + 5, 1)[0] < 0
