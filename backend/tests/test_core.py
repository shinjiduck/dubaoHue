from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.calendar_vn import holidays
from core.data import load_hue, read_files, validate
from core.events import KNOWN_IN_ADVANCE, ORIGIN_ONLY, event_features_known, event_features_origin, load_events
from core.features import design, lag_list
from core.metrics import dm_test, scores
from core.models import GRU, REGISTRY
from core.weather import load_weather, weather_features

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ARCHIVE = ROOT / "_luu_tru"   # thời tiết + sự kiện không biết trước (chỉ dùng cho B2 lưu trữ)
ALL_EVENTS = [ROOT / "events.csv", ARCHIVE / "events_khong_dung.csv"]
FILES = sorted(DATA.glob("hue_*.csv"))
DAY = pd.Timedelta(days=1)

EVENTS = pd.DataFrame([
    dict(date_start="2024-06-07", date_end="2024-06-12", event_type="festival", destination="dai_noi"),
    dict(date_start="2024-11-21", date_end="2024-11-27", event_type="weather_disruption", destination="all"),
    dict(date_start="2025-10-31", date_end="2025-11-07", event_type="post_disaster", destination="all"),
]).assign(date_start=lambda d: pd.to_datetime(d.date_start), date_end=lambda d: pd.to_datetime(d.date_end))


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


def test_calendar_extra_flags():
    """4 cờ mở rộng theo góp ý GVHD (FR-34): dư âm Tết, cuối năm, sau Quốc khánh, đầu tháng 6."""
    d = pd.to_datetime(["2024-06-05", "2024-06-15", "2024-12-26", "2024-09-05", "2024-02-16"])  # Tết 2024 = 10/02
    h = holidays(d)
    assert h["early_june"].tolist() == [1, 0, 0, 0, 0]
    assert h["year_end"].tolist() == [0, 0, 1, 0, 0]
    assert h["post_quockhanh"].tolist() == [0, 0, 0, 1, 0]
    assert h["tet_post_far"].tolist() == [0, 0, 0, 0, 1]  # 16/2 = Tết (10/2) + 6 ngày


def test_events_known_uses_target_date_and_destination():
    """Biết trước: tra đúng theo ngày mục tiêu và đúng di tích (alias dai_noi -> Đại Nội)."""
    dates = pd.date_range("2024-06-01", "2024-06-20")
    dn, td = (event_features_known(dates, name, EVENTS) for name in ("Đại Nội", "Tự Đức"))
    assert dn["evt_festival"].loc["2024-06-07":"2024-06-12"].eq(1).all()
    assert dn["evt_festival"].loc["2024-06-01":"2024-06-06"].eq(0).all()
    assert td["evt_festival"].eq(0).all()  # sự kiện chỉ khai báo cho dai_noi
    assert "evt_weather_disruption" not in dn.columns  # không thuộc nhóm biết trước


def test_events_origin_no_lookahead():
    """Không biết trước: chỉ thấy sự kiện đã xảy ra TẠI NGÀY GỐC t, không được thấy trước (FR-34)."""
    target = pd.DatetimeIndex(["2024-12-05"])  # xa sau sự kiện 21-27/11/2024
    cases = {"2024-11-20": 0.0, "2024-11-22": 1.0, "2024-11-30": 0.0}
    for origin, expect in cases.items():
        f = event_features_origin(target, pd.DatetimeIndex([origin]), "Đại Nội", EVENTS)
        assert f["evt_weather_disruption"].iloc[0] == expect


def test_post_disaster_never_a_feature():
    assert "post_disaster" not in KNOWN_IN_ADVANCE and "post_disaster" not in ORIGIN_ONLY
    dates = pd.date_range("2025-10-25", "2025-11-10")
    cols = list(event_features_known(dates, "Đại Nội", EVENTS).columns)
    cols += list(event_features_origin(dates, dates, "Đại Nội", EVENTS).columns)
    assert not any("post_disaster" in c for c in cols)


def test_load_events_rejects_bad_rows(tmp_path):
    bad = tmp_path / "e.csv"
    bad.write_text("date_start,date_end,event_type,destination\n2024-01-05,2024-01-01,festival,all\n",
                    encoding="utf-8")
    with pytest.raises(ValueError):
        load_events(bad)


def test_design_events_no_lookahead(panel):
    """Gắn events.csv thật vào panel: evt_weather_disruption trong design() phải phụ thuộc NGÀY GỐC
    (dates - h), không phải ngày mục tiêu — đợt mưa lớn 11-16/12/2024 dùng làm ca kiểm chứng (FR-34).
    Chọn ngày mục tiêu/horizon sao cho ngày gốc tương ứng cách xa mọi đợt gián đoạn khác trong events.csv."""
    p = replace(panel, events=load_events(ALL_EVENTS))
    s = pd.DatetimeIndex(["2024-12-20"])
    for h, expect in [(20, 0.0), (7, 1.0)]:  # h=20: gốc 30/11 (ngoài mọi đợt); h=7: gốc 13/12 (giữa đợt)
        X = design(p, h, s)
        assert X["evt_weather_disruption"].xs("Đại Nội", level="destination").iloc[0] == expect


def test_weather_features_shift_by_h():
    """Thời tiết luôn shift theo h: giá trị tại ngày mục tiêu phải là thời tiết tại ngày gốc t,
    không phải ngày mục tiêu (FR-34) — vì thời tiết thật không biết trước được, khác events.csv."""
    idx = pd.date_range("2024-01-01", "2024-01-20")
    w = pd.DataFrame({"precipitation_mm": range(len(idx)), "temp_max_c": 30.0}, index=idx)
    target = pd.DatetimeIndex(["2024-01-15"])
    f = weather_features(w, 5, target)
    assert f["precipitation_mm_t0"].iloc[0] == w.loc["2024-01-10", "precipitation_mm"]  # 15/1 - 5 ngày
    assert f["precipitation_mm_t0"].iloc[0] != w.loc["2024-01-15", "precipitation_mm"]


def test_design_weather_no_lookahead(panel):
    """Gắn weather_hue_daily.csv thật vào panel: sửa thời tiết SAU ngày gốc không được làm đổi design()."""
    w = load_weather(ARCHIVE / "weather_hue_daily.csv")
    p = replace(panel, weather=w)
    s, h = pd.DatetimeIndex([panel.dates("test")[50]]), 7
    a = design(p, h, s)["precipitation_mm_t0"]
    w2 = w.copy()
    w2.loc[w2.index > s[0] - h * DAY] *= 1000
    b = design(replace(p, weather=w2), h, s)["precipitation_mm_t0"]
    pd.testing.assert_series_equal(a, b)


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


@pytest.fixture(scope="module")
def panel_exog(panel):
    return replace(panel, events=load_events(ALL_EVENTS),
                   weather=load_weather(ARCHIVE / "weather_hue_daily.csv"))


@pytest.mark.parametrize("name", ["SARIMAX", "GRU", "XGBoost"])
def test_models_do_not_leak_exog(panel_exog, name):
    """Có sự kiện + thời tiết: sửa thời tiết / thêm sự kiện không biết trước SAU ngày gốc thì dự báo không đổi;
    làm vậy SAU train_end thì mô hình học ra không đổi."""
    p, h = panel_exog, 7
    end = p.dates("test")[0] - h * DAY
    s = p.dates("test")[40]
    d = pd.DatetimeIndex([s])
    m = make(name).fit(p, h, end)
    a = m.predict(p, d).to_numpy()

    def future(after):
        w = p.weather.copy()
        w.loc[w.index > after] *= 5
        fake = pd.DataFrame([dict(date_start=after + DAY, date_end=s + 30 * DAY, event_type=t, destination="all")
                             for t in ORIGIN_ONLY])
        return replace(p, weather=w, events=pd.concat([p.events, fake], ignore_index=True))

    np.testing.assert_allclose(a, m.predict(future(s - h * DAY), d).to_numpy(), rtol=1e-6)
    c = make(name).fit(future(end), h, end).predict(p, d).to_numpy()
    np.testing.assert_allclose(a, c, rtol=1e-6)


@pytest.mark.parametrize("name", ["ETS", "SARIMAX"])
@pytest.mark.parametrize("h", [1, 7])
def test_h_step_matches_statsmodels_forecast(panel, name, h):
    """Dự báo nhanh từ bộ lọc Kalman phải trùng forecast() của statsmodels."""
    end = panel.dates("test")[0] - h * DAY
    m = make(name).fit(panel, h, end)
    fut = pd.date_range(end + DAY, periods=h)
    for dest in panel.destinations:
        kw = {"exog": m._exog(panel, dest, fut).fillna(0)[m.cols[dest]]} if name == "SARIMAX" else {}
        ref = np.expm1(m.res[dest].forecast(h, **kw).iloc[-1])
        assert m.predict(panel, fut[-1:])[dest].iloc[0] == pytest.approx(ref, rel=1e-4)


def test_h_step_matches_statsmodels_forecast_exog(panel_exog):
    """Như trên nhưng exog có sự kiện + thời tiết trễ theo h."""
    h = 7
    end = panel_exog.dates("test")[0] - h * DAY
    m = make("SARIMAX").fit(panel_exog, h, end)
    fut = pd.date_range(end + DAY, periods=h)
    for dest in panel_exog.destinations:
        X = m._exog(panel_exog, dest, fut).fillna(0)[m.cols[dest]]
        ref = np.expm1(m.res[dest].forecast(h, exog=X).iloc[-1])
        assert m.predict(panel_exog, fut[-1:])[dest].iloc[0] == pytest.approx(ref, rel=1e-4)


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


def test_dm_ignores_near_identical_forecasts():
    """Hai dự báo chỉ lệch sai số làm tròn (< 1 khách) không được báo là khác nhau có ý nghĩa."""
    rng = np.random.default_rng(0)
    y = rng.normal(1000, 200, 200)
    p = y + rng.normal(0, 100, 200)
    assert np.isnan(dm_test(y, p, p + rng.uniform(-0.8, 0.8, 200), 7)[0])
    assert not np.isnan(dm_test(y, p, p + 50, 7)[0])
