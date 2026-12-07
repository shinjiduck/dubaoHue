"""Ma trận trễ cho dự báo trực tiếp (FR-12). Mọi đặc trưng của ngày s chỉ dùng dữ liệu <= s-h."""
import numpy as np
import pandas as pd

from .calendar_vn import calendar
from .data import Panel
from .events import event_features_known, event_features_origin
from .weather import weather_features


def lag_list(h: int) -> list[int]:
    return sorted(set(range(h, h + 14)) | {k for k in (21, 28) if k >= h})


def design(panel: Panel, h: int, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Hàng = (date, destination). Nếu `panel.events` có dữ liệu, thêm biến sự kiện (FR-34):
    loại biết trước tra theo ngày mục tiêu (`dates`), loại không biết trước tra theo ngày gốc
    (`dates - h`) — xem core/events.py để biết vì sao phải tách rõ hai cách tra này.
    Nếu `panel.weather` có dữ liệu, thêm đặc trưng thời tiết — luôn shift theo h như lag_k/roll7
    vì thời tiết thật của ngày mục tiêu không bao giờ biết trước được (xem core/weather.py)."""
    logy = np.log1p(panel.y)
    idx = panel.y.index.union(dates)
    logy = logy.reindex(pd.date_range(idx.min(), idx.max()))
    cal, out = calendar(dates), []
    origin = dates - pd.Timedelta(days=h)
    wthr = weather_features(panel.weather, h, dates) if panel.weather is not None else None
    for dest in panel.destinations:
        s = logy[dest]
        f = {f"lag_{k}": s.shift(k) for k in lag_list(h)}
        base = s.shift(h)
        f["roll7"], f["roll28"] = base.rolling(7).mean(), base.rolling(28).mean()
        X = pd.DataFrame(f).reindex(dates).join(cal)
        if panel.events is not None:
            X = X.join(event_features_known(dates, dest, panel.events))
            X = X.join(event_features_origin(dates, origin, dest, panel.events))
        if wthr is not None:
            X = X.join(wthr)
        for d in panel.destinations:
            X[f"dest_{d}"] = float(d == dest)
        X.index = pd.MultiIndex.from_product([dates, [dest]], names=["date", "destination"])
        out.append(X)
    return pd.concat(out)


def long(wide: pd.DataFrame, index: pd.MultiIndex) -> np.ndarray:
    """Lấy giá trị bảng rộng theo thứ tự (date, destination) của index."""
    r = wide.index.get_indexer(index.get_level_values(0))
    c = wide.columns.get_indexer(index.get_level_values(1))
    assert (r >= 0).all() and (c >= 0).all()
    return wide.to_numpy()[r, c]


def train_rows(panel: Panel, h: int, train_end: pd.Timestamp):
    """Đặc trưng + mục tiêu log1p với ngày mục tiêu <= train_end, bỏ ngày bất thường và hàng thiếu trễ."""
    dates = panel.y.index[panel.y.index <= train_end]
    X = design(panel, h, dates)
    y = long(np.log1p(panel.y), X.index)
    keep = X.notna().all(axis=1).to_numpy() & ~long(panel.abnormal, X.index)
    return X[keep], y[keep]
