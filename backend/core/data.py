"""Đọc, kiểm tra và chuẩn bị dữ liệu khách theo ngày (FR-01..04, FR-08, FR-09, FR-14)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .events import load_events
from .weather import load_weather

LEADING_CUT = pd.Timestamp("2022-11-09")  # bỏ 01-09/11/2022 ở cả 4 di tích
ABNORMAL_RATIO = 0.15
SHORT_NAME = {5: "Đại Nội", 6: "Tự Đức", 7: "Minh Mạng", 8: "Khải Định"}


@dataclass(frozen=True)
class Panel:
    """Bảng rộng: hàng = ngày liên tục, cột = di tích."""

    y: pd.DataFrame                    # số khách gốc
    abnormal: pd.DataFrame             # True = ngày đóng cửa/gián đoạn, không dùng làm mục tiêu huấn luyện
    split: pd.Series                   # train / validation / test
    events: pd.DataFrame | None = None   # events.csv đã load_events(); None = chưa dùng biến sự kiện (FR-34)
    weather: pd.DataFrame | None = None  # weather_hue_daily.csv đã load_weather(); None = chưa dùng biến thời tiết

    @property
    def destinations(self) -> list[str]:
        return list(self.y.columns)

    def dates(self, split: str) -> pd.DatetimeIndex:
        return self.split.index[self.split == split]


def validate(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Trả về (lỗi, cảnh báo). Có lỗi thì không được sang bước tiền xử lý."""
    errors, warns = [], []
    for name, g in df.groupby("destination"):
        dup = g.loc[g["date"].duplicated(keep=False), "date"].unique()
        if len(dup):
            errors.append(f"{name}: ngày bị trùng {[str(pd.Timestamp(d).date()) for d in dup]}")
        if (g["visitors"] < 0).any():
            errors.append(f"{name}: có giá trị âm")
        missing = pd.date_range(g["date"].min(), g["date"].max()).difference(g["date"])
        if len(missing):
            warns.append(f"{name}: thiếu {len(missing)} ngày")
        if len(g) < 365:
            warns.append(f"{name}: chuỗi ngắn hơn 365 ngày")
        if {"domestic_visitors", "international_visitors"} <= set(g.columns):
            bad = (g["domestic_visitors"] + g["international_visitors"] != g["visitors"]).sum()
            if bad:
                warns.append(f"{name}: {bad} ngày nội địa + quốc tế khác tổng")
    return errors, warns


def read_files(paths) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in paths], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    if "destination_id" in df:
        df["destination"] = df["destination_id"].map(SHORT_NAME).fillna(df["destination"])
    return df.sort_values(["destination", "date"], ignore_index=True)


def flag_abnormal(s: pd.Series) -> pd.Series:
    """Ngày 0 khách, hoặc < 15% trung vị 28 ngày TRƯỚC đó (chỉ nhìn quá khứ)."""
    med = s.where(s > 0).shift(1).rolling(28, min_periods=7).median()
    return (s == 0) | (s < ABNORMAL_RATIO * med)


def build_panel(df: pd.DataFrame, cut_leading: bool = True) -> Panel:
    y = df.pivot(index="date", columns="destination", values="visitors").asfreq("D").astype(float)
    if y.isna().any().any():
        y = y.ffill()  # giá trị trước: không dùng dữ liệu tương lai
    order = [n for n in SHORT_NAME.values() if n in y.columns]
    y = y[order + [c for c in y.columns if c not in order]]
    if cut_leading:
        y = y[y.index > LEADING_CUT]
    abnormal = y.apply(flag_abnormal)
    if "split" in df:
        split = df.drop_duplicates("date").set_index("date")["split"].reindex(y.index)
    else:
        n = len(y)
        a, b = int(n * 0.70), int(n * 0.85)
        split = pd.Series(["train"] * a + ["validation"] * (b - a) + ["test"] * (n - b), index=y.index)
    return Panel(y=y, abnormal=abnormal, split=split)


def load_hue(folder: str | Path, events_csv: str | Path | list | None = None,
             weather_csv: str | Path | None = None) -> Panel:
    df = read_files(sorted(Path(folder).glob("hue_*_daily_visitors_clean.csv")))
    errors, _ = validate(df)
    if errors:
        raise ValueError("; ".join(errors))
    panel = build_panel(df)
    extra = {}
    if events_csv:
        extra["events"] = load_events(events_csv)
    if weather_csv:
        extra["weather"] = load_weather(weather_csv)
    return replace(panel, **extra) if extra else panel
