"""Biến lịch cơ bản (FR-13). Tất cả đều biết trước nên dùng được cho ngày tương lai."""
import numpy as np
import pandas as pd

# Mùng 1 Tết và Giỗ Tổ (10/3 âm lịch) theo dương lịch
TET = pd.to_datetime(["2022-02-01", "2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17", "2027-02-06"])
GIO_TO = pd.to_datetime(["2022-04-10", "2023-04-29", "2024-04-18", "2025-04-07", "2026-04-26", "2027-04-16"])


def holidays(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Biến 0/1 ngày lễ; dùng cho mọi mô hình nhận biến lịch.

    4 cờ cuối (FR-34) mở rộng theo góp ý GVHD: dư âm sau Tết, cuối năm dương lịch, dư âm sau Quốc khánh,
    đầu tháng 6 (Festival Huế/Tuần lễ Áo dài) — đều tính thuần theo lịch dương/bảng Tết sẵn có, không cần
    events.csv, nên vẫn biết trước và dùng được cho ngày tương lai.
    """
    if dates.min().year < 2022 or dates.max().year > 2027:
        raise ValueError("Bảng Tết/Giỗ Tổ chỉ có 2022-2027; hãy bổ sung năm còn thiếu")
    md = dates.strftime("%m-%d")
    day, month = dates.day.to_numpy(), dates.month.to_numpy()
    off = np.full(len(dates), 99)
    for t in TET:
        d = (dates - t).days.to_numpy()
        off = np.where(np.abs(d) <= 21, d, off)
    return pd.DataFrame({
        "hol_0101": md == "01-01",
        "hol_3004": md == "04-30",
        "hol_0105": md == "05-01",
        "hol_0209": md == "09-02",
        "hol_gioto": dates.isin(GIO_TO),
        "tet_pre": (off >= -5) & (off <= -1),
        "tet_day": off == 0,
        "tet_post": (off >= 1) & (off <= 5),
        "tet_post_far": (off >= 6) & (off <= 21),
        "year_end": (month == 12) & (day >= 24),
        "early_june": (month == 6) & (day <= 10),
        "post_quockhanh": (month == 9) & (day >= 3) & (day <= 7),
    }, index=dates).astype(float)


def calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    c = holidays(dates)
    dow, mon = dates.dayofweek.to_numpy(), dates.month.to_numpy()
    c["dow"], c["month"] = dow.astype(float), mon.astype(float)
    c["weekend"] = (dow >= 5).astype(float)
    for nm, v, p in (("dow", dow, 7), ("month", mon - 1, 12)):
        c[f"{nm}_sin"], c[f"{nm}_cos"] = np.sin(2 * np.pi * v / p), np.cos(2 * np.pi * v / p)
    return c
