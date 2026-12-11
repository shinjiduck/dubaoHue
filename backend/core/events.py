"""Biến sự kiện từ events.csv (FR-34). Phân biệt rõ 2 nhóm để chống rò rỉ:

- biết trước (holiday_break, free_entry, festival): lịch đã công bố, tra theo NGÀY MỤC TIÊU,
  dùng được cho cả ngày tương lai.
- không biết trước (weather_disruption, closure): không thể biết trước tại ngày gốc, PHẢI tra theo
  NGÀY GỐC t (không bao giờ tra theo ngày mục tiêu) — chỉ dùng làm biến trạng thái tại thời điểm dự báo.

`post_disaster` suy ra từ chính dữ liệu khách (hệ quả của closure/weather_disruption) nên không bao giờ
được dùng làm đặc trưng đầu vào, dù xuất hiện trong events.csv.

Từ 11/12/2026 (góp ý GVHD: dữ liệu không dùng thì bỏ khỏi CSDL): events.csv chỉ còn 3 loại biết trước;
weather_disruption/closure/post_disaster chuyển sang _luu_tru/events_khong_dung.csv, chỉ để chạy lại B2 cũ.
"""
from pathlib import Path

import numpy as np
import pandas as pd

KNOWN_IN_ADVANCE = ("holiday_break", "free_entry", "festival")
ORIGIN_ONLY = ("weather_disruption", "closure")
EXCLUDED = ("post_disaster",)  # không bao giờ thành đặc trưng, chỉ để diễn giải/phân tích

DEST_ALIAS = {"Đại Nội": "dai_noi"}  # tên di tích trong Panel -> mã dùng trong cột destination của events.csv


def load_events(path: str | Path | list) -> pd.DataFrame:
    """Đọc và kiểm tra events.csv. Raise lỗi nếu định dạng sai, không âm thầm bỏ qua.
    `path` có thể là danh sách file (vd. events.csv + _luu_tru/events_khong_dung.csv để chạy lại B2 cũ)."""
    paths = path if isinstance(path, (list, tuple)) else [path]
    df = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in paths], ignore_index=True)
    df["date_start"] = pd.to_datetime(df["date_start"])
    df["date_end"] = pd.to_datetime(df["date_end"])
    if (df["date_end"] < df["date_start"]).any():
        raise ValueError("events.csv: có dòng date_end < date_start")
    known = set(KNOWN_IN_ADVANCE) | set(ORIGIN_ONLY) | set(EXCLUDED)
    bad = set(df["event_type"]) - known
    if bad:
        raise ValueError(f"events.csv: event_type không xác định {bad}")
    return df


def _applies(events: pd.DataFrame, destination: str) -> pd.Series:
    code = DEST_ALIAS.get(destination, destination)
    return (events["destination"] == "all") | (events["destination"] == code)


def _flags(dates: pd.DatetimeIndex, destination: str, events: pd.DataFrame, types: tuple) -> pd.DataFrame:
    sub = events[_applies(events, destination)]
    out = {}
    for t in types:
        rows = sub[sub["event_type"] == t]
        hit = np.zeros(len(dates), dtype=bool)
        for s, e in zip(rows["date_start"], rows["date_end"]):
            hit |= (dates >= s) & (dates <= e)
        out[f"evt_{t}"] = hit.astype(float)
    return pd.DataFrame(out, index=dates)


def event_features_known(dates: pd.DatetimeIndex, destination: str, events: pd.DataFrame) -> pd.DataFrame:
    """Biết trước nên tra đúng theo ngày mục tiêu `dates` — hợp lệ cho cả ngày tương lai."""
    return _flags(dates, destination, events, KNOWN_IN_ADVANCE)


def event_features_origin(dates: pd.DatetimeIndex, origin_dates: pd.DatetimeIndex, destination: str,
                           events: pd.DataFrame) -> pd.DataFrame:
    """Không biết trước nên PHẢI tra theo ngày gốc `origin_dates` (= ngày mục tiêu - h), tuyệt đối không
    tra theo `dates`. Kết quả gắn index = `dates` để ghép thẳng vào bảng đặc trưng theo ngày mục tiêu."""
    return _flags(origin_dates, destination, events, ORIGIN_ONLY).set_axis(dates)
