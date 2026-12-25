"""Bảng kết quả GRU/LSTM (mặc định, tối ưu PSO / GA theo 4 fold, PSO + Wavelet) trên tập test, so với các mô hình khác của khóa luận.

Nguồn dự báo:
  results/gru_eval/_parts/GRU_{toiuu,macdinh}_test/forecasts.csv.gz        (5 seed, chạy máy nhà 22/12/2026)
  results/_tu_gpu_v3/results/sota_gpu_v3/forecasts.csv.gz                  (TimesFM-3, Chronos-2, SN7)
  results/_tu_gpu_v3/results/sota_gpu_5seed/forecasts.csv.gz               (NF chọn theo 4 fold, 5 seed)
  results/lstm_eval/_parts/LSTM_*_test/forecasts.csv.gz                    (LSTM, 5 seed; có file nào đọc file đó)
Ra: results/gru_eval/bang_gru.xlsx và in các bảng.
Chạy: backend/.venv/Scripts/python tools/bao_cao_gru.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tools"))
import xuat_ket_qua as xk  # noqa: E402  (site_metrics, pooled, table)
from core.metrics import dm_test  # noqa: E402

OUT = ROOT / "results" / "gru_eval"
V3 = ROOT / "results/_tu_gpu_v3/results"


def doc(path, chon=None, ten=None):
    f = pd.read_csv(path, parse_dates=["ds", "cutoff"])
    f = f[f.split == "test"]
    if chon is not None:
        f = f[[(m, e) in chon for m, e in zip(f.model, f.exog)]]
    if ten:
        f = f.assign(model=ten)
    return f


gru_t = doc(OUT / "_parts/GRU_toiuu_test/forecasts.csv.gz", {("GRU", "lich+sukien")}, "GRU PSO")
gru_m = doc(OUT / "_parts/GRU_macdinh_test/forecasts.csv.gz", {("GRU", "lich+sukien")}, "GRU mặc định")
fm = doc(V3 / "sota_gpu_v3/forecasts.csv.gz",
         {("TimesFM-3", "lich+sukien"), ("Chronos-2", "lich+sukien"), ("SeasonalNaive7", "goc")})
nf = doc(V3 / "sota_gpu_5seed/forecasts.csv.gz",
         {("NBEATSx", "lich+sukien"), ("TSMixerx", "lich+sukien"), ("NHITS", "lich+sukien"),
          ("iTransformer", "lich+sukien"), ("TimeXer", "lich+sukien")})
lstm = [doc(f, {("LSTM", "lich+sukien")}, ten) for f, ten in
        [(ROOT / "results/lstm_eval/_parts/LSTM_toiuu_test/forecasts.csv.gz", "LSTM PSO"),
         (ROOT / "results/lstm_eval/_parts/LSTM_macdinh_test/forecasts.csv.gz", "LSTM mặc định")] if f.exists()]
# GA (24/12/2026): cùng không gian, 4 fold, 60 lần học như PSO; chấm test 5 seed
ga = [doc(f, {(m, "lich+sukien")}, ten) for f, m, ten in
      [(OUT / "_parts/GRU_ga_test/forecasts.csv.gz", "GRU", "GRU GA"),
       (ROOT / "results/lstm_eval/_parts/LSTM_ga_test/forecasts.csv.gz", "LSTM", "LSTM GA")] if f.exists()]
# Wavelet (25/12/2026): tham số PSO giữ nguyên + 5 thành phần wavelet nhân quả làm biến quá khứ (cấu hình lich+sukien+wl)
ga += [doc(f, {(m, "lich+sukien+wl")}, ten) for f, m, ten in
       [(ROOT / "results/wavelet/_parts/GRU_wl_test/forecasts.csv.gz", "GRU", "GRU PSO+WL"),
        (ROOT / "results/wavelet/_parts/LSTM_wl_test/forecasts.csv.gz", "LSTM", "LSTM PSO+WL")] if f.exists()]
ALL = pd.concat([gru_t, gru_m, fm, nf, *lstm, *ga], ignore_index=True)
ALL["model"] = ALL.model.astype(str)
ALL["nguon"] = "khoa_luan"
OK = ALL[~ALL.abnormal.astype(bool) & ALL.yhat.notna()]

# ---------------------------------------------------------------- 1) bảng test (giao thức khóa luận: bỏ ngày bất thường)
bang = {}
for kind in ["1..h", "ngày h"]:
    a, _ = xk.table(OK, kind)
    bang[kind] = a
    print(f"\n=== Test, chân trời {kind} (bỏ ngày bất thường) ===")
    for chi_so in ["sMAPE", "R2", "R2_gop", "RMSE_gop"]:
        t = a.pivot_table(index="model", columns="h", values=chi_so).sort_values(1 if chi_so != "R2" and
                                                                                 chi_so != "R2_gop" else 30,
                                                                                 ascending=chi_so not in
                                                                                 ("R2", "R2_gop"))
        print(f"\n{chi_so}\n{t.round(3 if 'R2' in chi_so else 2).to_string()}")


# ---------------------------------------------------------------- 2) DM (sai số trung bình 1…h theo ngày gốc), 16 ô
def window_loss(g, h):
    x = g[g.horizon <= h].assign(e=lambda d: (d.actual - d.yhat).abs())
    agg = x.groupby("cutoff").e.agg(["mean", "size"])
    return agg.loc[agg["size"] == h, "mean"]


def dm_dem(m1, m2):
    w = l_ = 0
    for s in OK.unique_id.unique():
        for h in xk.HORIZONS:
            a = window_loss(OK[(OK.model == m1) & (OK.unique_id == s)], h)
            b = window_loss(OK[(OK.model == m2) & (OK.unique_id == s)], h)
            a, b = a.align(b, join="inner")
            st, p = dm_test(np.zeros(len(a)), a.values, b.values, h)
            w += int(st < 0 and p < .05)
            l_ += int(st > 0 and p < .05)
    return w, l_


CO = set(ALL.model)
cap = [("GRU PSO", "GRU mặc định"), ("LSTM PSO", "LSTM mặc định"), ("LSTM mặc định", "GRU mặc định"),
       ("LSTM PSO", "GRU PSO"), ("GRU PSO", "TimesFM-3"), ("GRU PSO", "NBEATSx"), ("GRU PSO", "TSMixerx"),
       ("GRU PSO", "SeasonalNaive7"), ("LSTM mặc định", "SeasonalNaive7"), ("LSTM PSO", "TimesFM-3"),
       ("LSTM PSO", "NBEATSx"), ("LSTM PSO", "TSMixerx"), ("LSTM PSO", "SeasonalNaive7"),
       ("GRU GA", "GRU mặc định"), ("GRU PSO", "GRU GA"), ("LSTM GA", "LSTM mặc định"),
       ("LSTM PSO", "LSTM GA"), ("GRU GA", "SeasonalNaive7"), ("LSTM GA", "SeasonalNaive7"),
       ("GRU GA", "TimesFM-3"), ("LSTM GA", "TimesFM-3"),
       ("GRU PSO+WL", "GRU PSO"), ("LSTM PSO+WL", "LSTM PSO"), ("GRU PSO+WL", "GRU mặc định"),
       ("LSTM PSO+WL", "LSTM mặc định"), ("GRU PSO+WL", "TimesFM-3"), ("LSTM PSO+WL", "TimesFM-3"),
       ("GRU PSO+WL", "SeasonalNaive7"), ("LSTM PSO+WL", "SeasonalNaive7"),
       ("GRU mặc định", "SeasonalNaive7"), ("GRU mặc định", "TimesFM-3"), ("LSTM mặc định", "TimesFM-3")]
dm_rows = [(a, b, *dm_dem(a, b)) for a, b in cap if a in CO and b in CO]
DM = pd.DataFrame(dm_rows, columns=["mo_hinh", "so_voi", "thang", "thua"])
print("\n=== DM test (16 ô = 4 di tích × 4 h), thắng/thua có ý nghĩa 5% ===\n" + DM.to_string(index=False))

# ---------------------------------------------------------------- 3) bảng tổng hợp: mặc định / PSO / GA / PSO+Wavelet
import json  # noqa: E402


def _j(p):
    p = ROOT / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _dm(a, b):
    """Thắng/thua của a so với b (cặp ghi ngược b–a thì đảo lại)."""
    r = DM[(DM.mo_hinh == a) & (DM.so_voi == b)]
    if len(r):
        return f"{int(r.thang.iloc[0])}/{int(r.thua.iloc[0])}"
    r = DM[(DM.mo_hinh == b) & (DM.so_voi == a)]
    return f"{int(r.thua.iloc[0])}/{int(r.thang.iloc[0])}" if len(r) else ""


t1 = bang["1..h"]
th = []
for M, m in [("GRU", "gru"), ("LSTM", "lstm")]:
    pso = _j(f"results/pso_{m}/{M}__lich_sukien__pso_cv_expanding_v2_best.json")
    ga = _j(f"results/ga_{m}/{M}__lich_sukien__ga_cv_expanding_v2_best.json")
    wl = _j(f"results/wavelet/cv_{M}_pso_wl.json")
    folds = {"mặc định": pso and pso["default_fold_smape"], "PSO": pso and pso["fold_smape"],
             "GA": ga and ga["fold_smape"], "PSO+WL": wl and wl["fold_smape"]}
    for v, f in folds.items():
        ten = f"{M} {v}"
        if ten not in CO:
            continue
        g = t1[t1.model == ten].set_index("h")
        th.append({"mo_hinh": M, "cach": v,
                   "cv4_TB": round(float(np.mean(f)), 2) if f else None,
                   **{f"cv_{n}": x for n, x in zip(["Tet", "30_4_he", "He", "Lu_dong"], f or [None] * 4)},
                   **{f"test_sMAPE_h{h}": round(g.at[h, "sMAPE"], 2) for h in xk.HORIZONS},
                   "test_MAE_h30": round(g.at[30, "MAE"], 1), "test_R2_h30": round(g.at[30, "R2"], 3),
                   "test_R2gop_h30": round(g.at[30, "R2_gop"], 3),
                   "DM_vs_macdinh": "" if v == "mặc định" else _dm(ten, f"{M} mặc định"),
                   "DM_vs_PSO": {"GA": _dm(ten, f"{M} PSO"), "PSO+WL": _dm(ten, f"{M} PSO")}.get(v, ""),
                   "DM_vs_SN7": _dm(ten, "SeasonalNaive7"), "DM_vs_TimesFM3": _dm(ten, "TimesFM-3")})
TH = pd.DataFrame(th)
print("\n=== Tổng hợp (cv = sMAPE 4 fold; test = sMAPE ngày 1…h, 5 seed; DM = thắng/thua trên 16 ô) ===\n"
      + TH.to_string(index=False))
# Wavelet: bản không wavelet chạy lại cùng số luồng (đối chứng, xem KET_QUA_GRU_LSTM_PSO_GA.md mục 4)
DC = pd.DataFrame([{"mo_hinh": M, "cv4_khong_wl": (_j(f"results/wavelet/cv_{M}_pso_khong_wl.json") or {}).get("cv_smape"),
                    "cv4_co_wl": (_j(f"results/wavelet/cv_{M}_pso_wl.json") or {}).get("cv_smape")} for M in ("GRU", "LSTM")])

with pd.ExcelWriter(OUT / "bang_gru.xlsx") as xw:
    TH.to_excel(xw, sheet_name="Tong_hop", index=False)
    DC.to_excel(xw, sheet_name="Wavelet_doi_chung", index=False)
    for kind, a in bang.items():
        a.to_excel(xw, sheet_name=f"Test_{'1..h' if kind == '1..h' else 'ngay_h'}".replace(".", "_"), index=False)
    DM.to_excel(xw, sheet_name="DM", index=False)
print(f"\n→ {OUT / 'bang_gru.xlsx'}")
