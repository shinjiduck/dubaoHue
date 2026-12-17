"""Xuất bảng kết quả để viết bài: đọc forecasts.csv.gz của notebook SOTA (một hoặc nhiều đợt chạy) → Excel.

Chỉ số (thang số khách gốc, bỏ ngày bất thường – giống Cell 11 notebook):
  MAE, MSE, RMSE, MAPE, sMAPE, R², MASE  : tính RIÊNG từng di tích rồi trung bình 4 di tích
  R²_gộp, RMSE_gộp                       : xếp 4 di tích thành một cột (cách bài DEFI 2026)
Hai cách đặt chân trời h:
  "1..h"      trung bình các ngày 1…h (cách khóa luận, mặc định)
  "ngày h"    đúng ngày thứ h (cách bài DEFI 2026)

Chạy (từ thư mục repo):
  backend/.venv/Scripts/python tools/xuat_ket_qua.py <ra.xlsx> <nhãn>=<forecasts.csv.gz> [<nhãn>=<file> ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from core.data import load_hue  # noqa: E402

HORIZONS = [1, 7, 14, 30]
panel = load_hue(ROOT / "data", events_csv=ROOT / "events.csv")
Y, ABN = panel.y, panel.abnormal
TR = panel.dates("train")
SCALE = {s: (Y[s] - Y[s].shift(7)).abs()[TR][~ABN[s][TR] & ~ABN[s].shift(7, fill_value=False)[TR]].mean()
         for s in Y.columns}


def site_metrics(g):
    y, p = g.actual.to_numpy(), g.yhat.to_numpy()
    e = np.abs(y - p)
    den = np.abs(y) + np.abs(p)
    mse = (e ** 2).mean()
    return pd.Series({"MAE": e.mean(), "MSE": mse, "RMSE": np.sqrt(mse),
                      "MAPE": 100 * np.mean(e[y > 0] / y[y > 0]),
                      "sMAPE": 100 * np.mean(np.where(den > 0, 2 * e / np.where(den > 0, den, 1), 0)),
                      "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                      "MASE": e.mean() / SCALE[g.name[-1]]})


def pooled(g):
    y, p = g.actual.to_numpy(), g.yhat.to_numpy()
    sse = ((y - p) ** 2).sum()
    return pd.Series({"R2_gop": 1 - sse / ((y - y.mean()) ** 2).sum(), "RMSE_gop": np.sqrt(sse / len(y))})


def table(fc, kind):
    """kind = '1..h' (trung bình ngày 1…h) hoặc 'ngày h' (đúng ngày thứ h)."""
    sel = (lambda h: fc.horizon <= h) if kind == "1..h" else (lambda h: fc.horizon == h)
    w = pd.concat([fc[sel(h)].assign(h=h) for h in HORIZONS], ignore_index=True)
    gk = ["nguon", "split", "model", "exog", "h"]
    site = w.groupby(gk + ["unique_id"])[["actual", "yhat"]].apply(site_metrics)
    mean = site.groupby(gk).mean()
    out = mean.join(w.groupby(gk)[["actual", "yhat"]].apply(pooled)).reset_index()
    return out.assign(chan_troi=kind), site.reset_index().assign(chan_troi=kind)


def main():
    out = Path(sys.argv[1])
    fcs = []
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        f = pd.read_csv(path, parse_dates=["ds", "cutoff"])
        fcs.append(f[~f.abnormal.astype(bool) & f.yhat.notna()].assign(nguon=label))
    fc = pd.concat(fcs, ignore_index=True)
    fc["model"] = fc.model.astype(str)
    a1, s1 = table(fc, "1..h")
    a2, s2 = table(fc, "ngày h")
    cols = ["nguon", "split", "model", "exog", "chan_troi", "h", "MAE", "MSE", "RMSE", "MAPE", "sMAPE", "R2",
            "R2_gop", "RMSE_gop", "MASE"]
    allm = pd.concat([a1, a2])[cols]
    # bảng gọn để chép vào bài: tập test, mỗi (mô hình, cấu hình) một hàng, các cột = chỉ số × chân trời
    wide = {}
    for kind in ("1..h", "ngày h"):
        t = allm[(allm.split == "test") & (allm.chan_troi == kind)]
        wide[kind] = t.pivot_table(index=["nguon", "model", "exog"], columns="h",
                                   values=["sMAPE", "MAE", "RMSE", "MAPE", "R2", "R2_gop"]).round(3)
    with pd.ExcelWriter(out) as xw:
        pd.DataFrame({"Ghi chú": [
            "Chỉ số trên thang số khách gốc, bỏ ngày bất thường (0 khách hoặc < 15% trung vị 28 ngày trước).",
            "MAE, MSE, RMSE, MAPE, sMAPE, R2, MASE: tính riêng từng di tích rồi lấy trung bình 4 di tích.",
            "R2_gop, RMSE_gop: xếp 4 di tích thành một cột rồi tính (cách bài DEFI 2026); ȳ = trung bình chung.",
            "chan_troi '1..h': trung bình sai số các ngày 1…h (khóa luận). 'ngày h': đúng ngày thứ h (bài DEFI 2026).",
            "MASE = MAE / MAE của Seasonal Naive-7 trong mẫu (train).",
            "Nguồn: " + "; ".join(sys.argv[2:])]}).to_excel(xw, sheet_name="Ghi chu", index=False)
        wide["1..h"].to_excel(xw, sheet_name="Test_1..h")
        wide["ngày h"].to_excel(xw, sheet_name="Test_ngay_h")
        allm.to_excel(xw, sheet_name="Tat_ca", index=False)
        pd.concat([s1, s2]).to_excel(xw, sheet_name="Tung_di_tich", index=False)
    print("Đã ghi", out)
    return allm


if __name__ == "__main__":
    A = main()
    pd.set_option("display.width", 220)
    t = A[(A.split == "test") & (A.chan_troi == "1..h") & A.exog.isin(["lich+sukien", "goc"])]
    print(t.pivot_table(index=["nguon", "model", "exog"], columns="h", values=["sMAPE", "R2", "R2_gop"]).round(3)
          .to_string())
