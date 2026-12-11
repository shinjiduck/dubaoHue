"""Thời tiết Huế theo ngày (_luu_tru/weather_hue_daily.csv – đã chuyển khỏi CSDL chính ngày 11/12/2026 vì không dùng; xem README.md về nguồn).

Khác với events.csv, thời tiết THỰC TẾ của ngày mục tiêu không bao giờ biết trước được — ngoài thực tế
chỉ có dự báo, không phải giá trị đã xảy ra. Vì vậy không có khái niệm "biết trước" ở đây: mọi đặc trưng
thời tiết PHẢI shift theo h giống lag_k/roll7 của số khách trong features.py, chỉ phản ánh những gì đã
biết tại ngày gốc t = ngày mục tiêu - h.
"""
from pathlib import Path

import pandas as pd

COLUMNS = ("precipitation_mm", "temp_max_c")


def load_weather(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")[list(COLUMNS)].asfreq("D")


def weather_features(w: pd.DataFrame, h: int, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Shift theo h: giá trị tại ngày mục tiêu = giá trị thời tiết tại ngày gốc t (không phải ngày mục tiêu)."""
    idx = w.index.union(dates)
    w = w.reindex(pd.date_range(idx.min(), idx.max()))
    out = {}
    for col in COLUMNS:
        s = w[col].shift(h)
        out[f"{col}_t0"] = s
        out[f"{col}_roll7"] = s.rolling(7).mean()
    return pd.DataFrame(out).reindex(dates)
