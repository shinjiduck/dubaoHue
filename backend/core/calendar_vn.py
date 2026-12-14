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


# ---------------------------------------------------------------- A2/A3 (14/12/2026): biến lịch bổ sung
# Tất cả tính thuần từ lịch (âm lịch Việt Nam + quy tắc ngày nghỉ) → biết trước, dùng được cho ngày tương lai.
LUNAR_COLS = ["am_mung1", "am_ram", "am_ram_lon", "am_ngay_sin", "am_ngay_cos"]
EXTRA_COLS = ["nghi_he", "cau_noi", "cuoi_tuan_dai"]


def lunar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """A2 – âm lịch: mùng 1, rằm, rằm lớn (rằm tháng Giêng, Phật đản 15/4, Vu Lan 15/7, Trung thu 15/8)
    và vị trí trong tháng âm (sin/cos, chu kỳ 30 ngày) – người Việt hay đi chùa/viếng lăng vào các ngày này."""
    from .lunar_vn import solar_to_lunar
    lu = [solar_to_lunar(d.day, d.month, d.year) for d in dates]
    ld = np.array([x[0] for x in lu])
    lm = np.array([x[1] for x in lu])
    leap = np.array([x[3] for x in lu])
    return pd.DataFrame({
        "am_mung1": ld == 1,
        "am_ram": ld == 15,
        "am_ram_lon": (ld == 15) & np.isin(lm, [1, 4, 7, 8]) & ~leap,
        "am_ngay_sin": np.sin(2 * np.pi * (ld - 1) / 30),
        "am_ngay_cos": np.cos(2 * np.pi * (ld - 1) / 30),
    }, index=dates).astype(float)


def extra(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """A3 – nghỉ hè của học sinh (01/06–20/08, theo khung năm học của Bộ GD&ĐT), ngày cầu nối (ngày thường
    kẹp giữa ngày lễ và cuối tuần – nhiều người xin nghỉ thêm) và cuối tuần dài (cuối tuần sát ngày lễ/cầu nối)."""
    pad = pd.date_range(dates.min() - pd.Timedelta(days=3), dates.max() + pd.Timedelta(days=3))
    md = pad.strftime("%m-%d")
    hol = pd.Series(np.isin(md, ["01-01", "04-30", "05-01", "09-02"]) | pad.isin(GIO_TO), index=pad)
    wk = pd.Series(pad.dayofweek >= 5, index=pad)
    prev_h, next_h = hol.shift(1, fill_value=False), hol.shift(-1, fill_value=False)
    prev_w, next_w = wk.shift(1, fill_value=False), wk.shift(-1, fill_value=False)
    bridge = ~wk & ~hol & ((next_h & prev_w) | (prev_h & next_w))
    off = hol | bridge
    near = off.shift(1, fill_value=False) | off.shift(-1, fill_value=False) | \
        off.shift(2, fill_value=False) | off.shift(-2, fill_value=False)
    long_we = wk & near
    m, d = dates.month.to_numpy(), dates.day.to_numpy()
    return pd.DataFrame({
        "nghi_he": (m == 6) | (m == 7) | ((m == 8) & (d <= 20)),
        "cau_noi": bridge.reindex(dates).to_numpy(),
        "cuoi_tuan_dai": long_we.reindex(dates).to_numpy(),
    }, index=dates).astype(float)


def calendar_ext(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Biến lịch bổ sung A2 + A3 (dùng thêm vào `calendar`, cấu hình `lich2`)."""
    return lunar(dates).join(extra(dates))
