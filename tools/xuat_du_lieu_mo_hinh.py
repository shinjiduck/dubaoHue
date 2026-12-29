"""Xuất bảng dữ liệu ĐÚNG NHƯ MÔ HÌNH NHẬN (trước log1p + z-score) để thầy rà soát, không cần cài neuralforecast.

Dùng chung hàm core/ với code huấn luyện: load_hue (đọc, bỏ 01–09/11/2022, đánh dấu ngày bất thường),
calendar (17 biến lịch), event_features_known (3 cờ sự kiện). Mỗi dòng = 1 ngày × 1 di tích.
Chạy:  python tools/xuat_du_lieu_mo_hinh.py   →  data/model_inputs_daily.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from core.calendar_vn import calendar  # noqa: E402
from core.data import load_hue  # noqa: E402
from core.events import event_features_known  # noqa: E402

# 4 fold kiểm định chéo dùng khi tối ưu (giống FOLD_DEF trong notebooks/bo_tuning.py); test không thuộc fold nào
FOLDS = [("2024-11-01", "2025-02-28"), ("2025-03-01", "2025-06-30"), ("2025-07-01", "2025-09-30"), ("2025-10-01", "2026-01-26")]


def bang():
    p = load_hue(ROOT / "data", events_csv=ROOT / "events.csv")
    d = p.y.index
    cal = calendar(d).drop(columns=["dow", "month"])       # mô hình chỉ dùng dạng sin/cos của thứ và tháng
    fold = pd.Series(0, index=d)
    for i, (a, b) in enumerate(FOLDS, 1):
        fold[a:b] = i
    out = []
    for s in p.destinations:
        y, abn = p.y[s], p.abnormal[s]
        # ngày bất thường: đầu vào thay bằng trung vị 28 ngày bình thường TRƯỚC đó (chỉ nhìn quá khứ)
        med = y.where(~abn & (y > 0)).shift(1).rolling(28, min_periods=7).median()
        out.append(pd.DataFrame({"date": d, "site": s, "split": p.split.to_numpy(), "cv_fold": fold.to_numpy(),
                                 "visitors": y.to_numpy(), "abnormal": abn.astype(int).to_numpy(),
                                 "visitors_input": y.where(~abn, med).fillna(y).to_numpy()})
                   .join(cal.join(event_features_known(d, s, p.events)).reset_index(drop=True)))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")                # cửa sổ lệnh Windows mặc định không in được tiếng Việt
    t = bang()
    f = ROOT / "data" / "model_inputs_daily.csv"
    t.round(6).to_csv(f, index=False, encoding="utf-8-sig")
    print(f, t.shape)
    print(t.groupby(["site", "split"]).agg(days=("date", "size"), abnormal=("abnormal", "sum"), mean=("visitors", "mean"),
                                         median=("visitors", "median"), max=("visitors", "max")).round(0))
    print(t.filter(regex="^evt_").groupby(t.site).sum())
