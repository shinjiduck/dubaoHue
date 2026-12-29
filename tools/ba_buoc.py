"""BẢNG 3 BƯỚC cho bài báo tối ưu: GRU, LSTM cải thiện bao nhiêu sau từng bước (tiếng Anh, để đưa vào Bài 1).
  S0  Baseline        chỉ chuỗi lượt khách, tham số mặc định             results/ba_buoc/_parts/<M>_goc_lich_<tập>
  S1  + Calendar      thêm biến lịch                                      (cùng thư mục S0, cột exog = lich)
  S2  + Events        thêm sự kiện có kế hoạch                            results/<m>_eval/_parts/<M>_macdinh_<tập>
  S3  + PSO           tối ưu siêu tham số bằng PSO                        results/<m>_eval/_parts/<M>_toiuu_<tập>
Cùng giao thức, 5 seed. Chân trời h = gộp các ngày 1…h; MAE…sMAPE riêng từng di tích rồi trung bình, R2 = gộp 4 di tích.
DM (4 di tích × 4 chân trời = 16 ca, mức 5%): mỗi bước so với bước ngay trước và so với S0.
Bước chưa có kết quả thì bỏ qua và báo ra. Chạy: PYTHONUTF8=1 backend/.venv/Scripts/python tools/ba_buoc.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from core.metrics import dm_test  # noqa: E402

R, HS = ROOT / "results", (1, 7, 14, 30)
STEPS = {"S0 Baseline": ("goc", "ba_buoc/_parts/{M}_goc_lich_{s}"), "S1 + Calendar": ("lich", "ba_buoc/_parts/{M}_goc_lich_{s}"),
         "S2 + Events": ("lich+sukien", "{m}_eval/_parts/{M}_macdinh_{s}"), "S3 + PSO": ("lich+sukien", "{m}_eval/_parts/{M}_toiuu_{s}")}


def load(M, step, split):
    ex, tpl = STEPS[step]
    p = R / tpl.format(M=M, m=M.lower(), s=split) / "forecasts.csv.gz"
    if not p.exists():
        return None
    f = pd.read_csv(p, parse_dates=["ds", "cutoff"])
    f = f[(f.model == M) & (f.exog == ex) & (f.split == split) & ~f.abnormal.astype(bool) & f.yhat.notna()]
    assert len(f) > 20000, (p, ex, len(f))
    return f


def metrics(f, h):
    f = f[f.horizon <= h]
    rows = []
    for _, g in f.groupby("unique_id"):
        e, y, p = g.actual - g.yhat, g.actual, g.yhat
        rows.append([e.abs().mean(), (e**2).mean(), (e**2).mean()**.5, 100 * (e.abs() / y).mean(),
                     200 * (e.abs() / (y.abs() + p.abs())).mean()])
    r2 = 1 - ((f.actual - f.yhat)**2).sum() / ((f.actual - f.actual.mean())**2).sum()
    return dict(zip(["MAE", "MSE", "RMSE", "MAPE", "sMAPE"], np.mean(rows, axis=0))) | {"R2": r2}


def dm(a, b):
    """(thắng, thua) của a so với b trên 16 ca."""
    w = l = 0
    for h in HS:
        s = []
        for f in (a, b):       # chỉ giữ ngày gốc có ĐỦ h ngày hợp lệ (giống paper1_pso_rnn.py)
            g = f[f.horizon <= h].assign(e=lambda d: (d.actual - d.yhat).abs()).groupby(["unique_id", "cutoff"]).e.agg(["mean", "size"])
            s.append(g.loc[g["size"] == h, "mean"])
        j = pd.concat(s, axis=1, keys="ab", join="inner")
        for u in j.index.levels[0]:
            g = j.loc[u]
            st, p = dm_test(np.zeros(len(g)), g.a.to_numpy(), g.b.to_numpy(), h)
            w, l = w + (p < .05 and st < 0), l + (p < .05 and st > 0)
    return f"{w}/{l}"


rows, tests, cvs = [], [], []
for M in ("GRU", "LSTM"):
    for split in ("validation", "test"):
        F = {s: load(M, s, split) for s in STEPS}
        for s, f in F.items():
            if f is None:
                print("CHƯA CÓ:", M, s, split)
                continue
            rows += [{"Model": M, "Step": s, "Split": split, "h": h} | metrics(f, h) for h in HS]
        if split == "test":
            have = [s for s in STEPS if F[s] is not None]
            for i, s in enumerate(have[1:], 1):
                tests.append({"Model": M, "Step": s, "Compared with": have[i - 1], "Wins/losses (of 16)": dm(F[s], F[have[i - 1]])})
                if i > 1:
                    tests.append({"Model": M, "Step": s, "Compared with": have[0], "Wins/losses (of 16)": dm(F[s], F[have[0]])})
    for s, ex in (("S0 Baseline", "goc"), ("S1 + Calendar", "lich"), ("S2 + Events", "lich+sukien")):
        p = R / f"ba_buoc/cv_{M}_{ex}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            cvs.append({"Model": M, "Step": s, "CV sMAPE": d["cv_smape"], "Folds": d["fold_smape"]})
    b = json.loads(next((R / f"pso_{M.lower()}").glob("*_best.json")).read_text(encoding="utf-8"))
    cvs.append({"Model": M, "Step": "S3 + PSO", "CV sMAPE": round(b["val_smape_subset"], 3), "Folds": b["fold_smape"]})

    # đối chứng môi trường: chạy lại S2 phải trùng kết quả cũ
    p = R / f"ba_buoc/_parts/{M}_doichung_test/forecasts.csv.gz"
    if p.exists():
        k = ["unique_id", "ds", "horizon", "cutoff"]
        n = pd.read_csv(p, parse_dates=["ds", "cutoff"]).query("model == @M")
        j = n.merge(load(M, "S2 + Events", "test"), on=k, suffixes=("_moi", "_cu"))
        print(f"ĐỐI CHỨNG {M}: dự báo lệch lớn nhất {(j.yhat_moi / j.yhat_cu - 1).abs().max():.2%} so với lần chạy cũ")

T, D, C = pd.DataFrame(rows), pd.DataFrame(tests), pd.DataFrame(cvs)
with pd.ExcelWriter(R / "ba_buoc" / "three_steps_EN.xlsx") as x:
    T.to_excel(x, sheet_name="Accuracy", index=False)
    C.assign(Folds=C.Folds.astype(str)).to_excel(x, sheet_name="CV_4_folds", index=False)
    D.to_excel(x, sheet_name="DM_tests", index=False)
print(T[T.Split == "test"].round(3).to_string(index=False), "\n\n", C.to_string(index=False), "\n\n", D.to_string(index=False))
