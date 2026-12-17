"""Thực nghiệm nhỏ: Đại Nội với mô hình cổ điển (học sâu, học máy, thống kê).

Mô hình (đều UNIVARIATE – chỉ dùng chuỗi số vé quá khứ, không biến ngoại sinh; siêu tham số mặc định, không dò):
  Học sâu   LSTM, GRU, BiGRU (GRU hai chiều)   – cửa sổ 60 ngày → 30 ngày tới (MIMO), trung bình 3 seed
  Học máy   RandomForest, XGBoost              – 28 ngày gần nhất → 30 ngày tới (mỗi đầu ra một bước)
  Thống kê  ARIMA (chọn bậc theo AIC), SARIMA tuần, AR-GARCH(1,1)
  Mốc       Seasonal Naive-7

GIAO THỨC giống hệt notebooks/sota_baseline_colab.py để so sánh được:
  - Hai pha: validation (học trên train) và test (học trên train + validation).
  - Ngày mục tiêu cuối được học = ngày đầu tập chấm − 30 → mọi ngày gốc đều sau dữ liệu học (không rò rỉ).
  - Rolling-origin từng ngày: tại ngày gốc t, chỉ thấy số vé ≤ t, dự báo t+1…t+30; tham số giữ cố định.
  - Ngày bất thường (0 vé / < 15% trung vị 28 ngày trước): đầu vào thay bằng trung vị 28 ngày trước, không dùng
    làm mục tiêu học, không tính vào chỉ số.
  - Chỉ số trên thang số vé gốc: MAE, MSE, RMSE, MAPE, sMAPE, R² (+ MASE). Chân trời h = gộp các bước 1…h.

Chạy (từ thư mục backend):  .venv\\Scripts\\python -m experiments.tn_dainoi
Kết quả: results/tn_dainoi/ (forecasts.csv.gz, metrics.csv, metrics_by_step.csv, bang_ket_qua.txt)
"""
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from core.data import load_hue

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "tn_dainoi"
OUT.mkdir(parents=True, exist_ok=True)
SITE = "Đại Nội"
H = 30
HORIZONS = [1, 7, 14, 30]
SEED = 42
DL_SEEDS = [42, 43, 44]
QUICK = os.environ.get("QUICK") == "1"          # chạy thử nhanh: ngày gốc cách 10 ngày, ít epoch
ONLY = [m for m in os.environ.get("ONLY", "").split(",") if m]

# ------------------------------------------------------------------ dữ liệu + ngoại lai (như Cell 3–4 notebook)
panel = load_hue(ROOT / "data", events_csv=ROOT / "events.csv")
Y = panel.y[SITE].copy()
ABN = panel.abnormal[SITE].copy()
med = Y.where(~ABN & (Y > 0)).shift(1).rolling(28, min_periods=7).median()   # chỉ nhìn quá khứ
Y_IN = Y.where(~ABN, med).fillna(Y)
LOG = np.log1p(Y_IN)
TR, VA, TE = (panel.dates(k) for k in ("train", "validation", "test"))


def learn_dates(known, eval_start):
    return known[known <= eval_start - pd.Timedelta(days=H)]


PHASES = {"validation": (learn_dates(TR, VA.min()), VA),
          "test": (learn_dates(TR.union(VA), TE.min()), TE)}


def cutoffs_for(ev):
    c = pd.date_range(ev.min() - pd.Timedelta(days=H), ev.max() - pd.Timedelta(days=1))
    return c[::10] if QUICK else c


def frame(cuts, preds):
    """preds[i] = 30 giá trị log1p cho ngày gốc cuts[i] → bảng dài (cutoff, ds, step, yhat số vé)."""
    rows = [pd.DataFrame({"cutoff": c, "ds": pd.date_range(c + pd.Timedelta(days=1), periods=H),
                          "step": np.arange(1, H + 1), "yhat": np.clip(np.expm1(np.asarray(p, float)[:H]), 0, None)})
            for c, p in zip(cuts, preds)]
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ mẫu học có giám sát (học máy, học sâu)
def windows(series, fit, L):
    """Mẫu (X = L ngày đến t, Y = t+1…t+30) với t+30 ≤ ngày cuối được học; bỏ mẫu có mục tiêu bất thường."""
    v, idx = series.to_numpy(), series.index
    last = idx.get_loc(fit.max())
    first = idx.get_loc(fit.min())
    X, T = [], []
    for i in range(first + L - 1, last - H + 1):
        if ABN.iloc[i + 1:i + H + 1].any():
            continue
        X.append(v[i - L + 1:i + 1])
        T.append(v[i + 1:i + H + 1])
    return np.array(X, np.float32), np.array(T, np.float32)


def inputs(series, cuts, L):
    return np.array([series.loc[:c].to_numpy()[-L:] for c in cuts], np.float32)


def zfit(fit):
    """Chuẩn hoá z cho log1p, thống kê CHỈ trên ngày được học."""
    mu, sd = LOG.loc[fit].mean(), LOG.loc[fit].std()
    return (LOG - mu) / sd, mu, sd


# ------------------------------------------------------------------ mô hình
def seasonal_naive7(fit, cuts):
    # ŷ(t+k) = y(t+k − 7·⌈k/7⌉): cùng thứ, gần nhất đã biết tại t (vị trí −1 của chuỗi ≤ t là ngày t)
    return frame(cuts, [[LOG.loc[:c].iloc[-1 + k - 7 * int(np.ceil(k / 7))] for k in range(1, H + 1)]
                        for c in cuts])


def random_forest(fit, cuts):
    from sklearn.ensemble import RandomForestRegressor
    z, mu, sd = zfit(fit)
    X, T = windows(z, fit, 28)
    m = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=8, random_state=SEED).fit(X, T)
    return frame(cuts, m.predict(inputs(z, cuts, 28)) * sd + mu)


def xgboost(fit, cuts):
    from xgboost import XGBRegressor
    z, mu, sd = zfit(fit)
    X, T = windows(z, fit, 28)
    m = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                     tree_method="hist", n_jobs=8, random_state=SEED).fit(X, T)   # 30 đầu ra, mỗi cây một bước
    return frame(cuts, m.predict(inputs(z, cuts, 28)) * sd + mu)


def rnn_model(kind):
    """LSTM / GRU / BiGRU: 1 lớp hồi quy 64 đơn vị → lớp tuyến tính ra 30 ngày (MIMO, dự báo 1 lần cả 30 bước)."""
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            cell = nn.LSTM if kind == "LSTM" else nn.GRU
            self.rnn = cell(1, 64, batch_first=True, bidirectional=(kind == "BiGRU"))
            self.drop = nn.Dropout(0.2)
            self.head = nn.Linear(64 * (2 if kind == "BiGRU" else 1), H)

        def forward(self, x):
            o, _ = self.rnn(x.unsqueeze(-1))
            return self.head(self.drop(o[:, -1]))

    def run(fit, cuts):
        torch.set_num_threads(8)
        z, mu, sd = zfit(fit)
        X, T = windows(z, fit, 60)
        n_va = max(int(len(X) * 0.15), 1)            # 15% mẫu CUỐI (theo thời gian) để dừng sớm, không xáo trộn
        Xtr, Ttr, Xva, Tva = map(torch.tensor, (X[:-n_va], T[:-n_va], X[-n_va:], T[-n_va:]))
        Xc = torch.tensor(inputs(z, cuts, 60))
        preds = []
        for sd_ in DL_SEEDS:                         # trung bình 3 seed: mạng nhỏ dao động theo khởi tạo
            torch.manual_seed(sd_)
            np.random.seed(sd_)
            net = Net()
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            best, best_state, wait = np.inf, None, 0
            for ep in range(20 if QUICK else 300):
                net.train()
                perm = torch.randperm(len(Xtr))
                for b in range(0, len(Xtr), 32):
                    i = perm[b:b + 32]
                    opt.zero_grad()
                    loss = nn.functional.mse_loss(net(Xtr[i]), Ttr[i])
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v = nn.functional.mse_loss(net(Xva), Tva).item()
                if v < best - 1e-5:
                    best, best_state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait >= 25:
                        break
            net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                preds.append(net(Xc).numpy())
        return frame(cuts, np.mean(preds, axis=0) * sd + mu)

    return run


def _arima_rolling(res, cuts):
    """Tham số giữ cố định, chỉ cập nhật trạng thái bộ lọc Kalman tới ngày gốc t rồi dự báo 30 bước."""
    out = []
    for c in cuts:
        r = res.apply(LOG.loc[:c].to_numpy())
        out.append(r.forecast(H))
    return out


def arima(fit, cuts):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = LOG.loc[fit].to_numpy()
    best = None
    for d in (0, 1):                                 # chọn (p, d, q) theo AIC trên dữ liệu học
        for p in range(4):
            for q in range(4):
                try:
                    with warnings.catch_warnings():       # cảnh báo hội tụ ở vài bậc thử: bỏ qua, AIC sẽ loại
                        warnings.simplefilter("ignore")
                        r = SARIMAX(y, order=(p, d, q), trend="c" if d == 0 else "n").fit(disp=False)
                except Exception:
                    continue
                if best is None or r.aic < best[0]:
                    best = (r.aic, (p, d, q), r)
    print(f"    ARIMA chọn bậc {best[1]} (AIC {best[0]:.1f})", flush=True)
    return frame(cuts, _arima_rolling(best[2], cuts))


def sarima(fit, cuts):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = LOG.loc[fit].to_numpy()
    best = None
    for d in (0, 1):                                 # (p, d, q) × (1, 0, 1)₇ – thêm thành phần mùa vụ theo tuần
        for p in range(3):
            for q in range(3):
                try:
                    with warnings.catch_warnings():       # cảnh báo hội tụ ở vài bậc thử: bỏ qua, AIC sẽ loại
                        warnings.simplefilter("ignore")
                        r = SARIMAX(y, order=(p, d, q), seasonal_order=(1, 0, 1, 7),
                                trend="c" if d == 0 else "n").fit(disp=False)
                except Exception:
                    continue
                if best is None or r.aic < best[0]:
                    best = (r.aic, (p, d, q), r)
    print(f"    SARIMA chọn bậc {best[1]}×(1,0,1)7 (AIC {best[0]:.1f})", flush=True)
    return frame(cuts, _arima_rolling(best[2], cuts))


def ar_garch(fit, cuts):
    """AR (trễ 1…7, 14) cho TRUNG BÌNH + GARCH(1,1) cho PHƯƠNG SAI, ước lượng đồng thời (MLE).
    Lưu ý: GARCH mô hình hoá độ biến động; dự báo điểm (để tính MAE, sMAPE…) đến từ phần AR."""
    from arch import arch_model
    y = LOG * 10                                     # nhân 10 cho thang số phù hợp với bộ tối ưu của arch
    am = arch_model(y, mean="AR", lags=[1, 2, 3, 4, 5, 6, 7, 14], vol="GARCH", p=1, q=1, rescale=False)
    res = am.fit(first_obs=fit.min(), last_obs=fit.max() + pd.Timedelta(days=1), disp="off")
    res = am.fix(res.params)                         # tham số cố định, dùng dữ liệu tới từng ngày gốc
    f = res.forecast(horizon=H, start=cuts.min(), reindex=False, method="analytic").mean
    return frame(cuts, (f.loc[cuts].to_numpy() / 10))


MODELS = {"SeasonalNaive7": ("Mốc", seasonal_naive7),
          "LSTM": ("Học sâu", rnn_model("LSTM")), "GRU": ("Học sâu", rnn_model("GRU")),
          "BiGRU": ("Học sâu", rnn_model("BiGRU")),
          "RandomForest": ("Học máy", random_forest), "XGBoost": ("Học máy", xgboost),
          "ARIMA": ("Thống kê", arima), "SARIMA": ("Thống kê", sarima), "AR-GARCH": ("Thống kê", ar_garch)}
if ONLY:
    MODELS = {k: v for k, v in MODELS.items() if k in ONLY}

# ------------------------------------------------------------------ chạy
FC = []
for phase, (fit, ev) in PHASES.items():
    cuts = cutoffs_for(ev)
    assert cuts.min() >= fit.max(), "RÒ RỈ: ngày gốc trước ngày cuối được học"
    print(f"{phase}: học {fit.min().date()} → {fit.max().date()} ({len(fit)} ngày), "
          f"chấm {ev.min().date()} → {ev.max().date()}, {len(cuts)} ngày gốc", flush=True)
    for name, (grp, fn) in MODELS.items():
        t0 = time.time()
        fc = fn(fit, cuts)
        fc = fc[fc.ds.isin(ev)].assign(model=name, nhom=grp, split=phase)
        FC.append(fc)
        print(f"  {name:15s} {time.time() - t0:6.1f}s", flush=True)

# Kiểm tra rò rỉ: sửa số vé SAU ngày gốc c → dự báo tại c phải giữ nguyên (với mọi mô hình, pha test)
fit, ev = PHASES["test"]
c = pd.DatetimeIndex([cutoffs_for(ev)[len(cutoffs_for(ev)) // 2]])
saved = LOG.copy()
for name, (grp, fn) in MODELS.items():
    a = fn(fit, c).yhat.to_numpy()
    LOG.loc[LOG.index > c[0]] += 3.0
    b = fn(fit, c).yhat.to_numpy()
    LOG = saved.copy()
    assert np.allclose(a, b, rtol=1e-4), f"RÒ RỈ ở {name}"
print(f"KIỂM TRA RÒ RỈ OK: sửa dữ liệu sau {c[0].date()} → dự báo mọi mô hình giữ nguyên", flush=True)

FC = pd.concat(FC, ignore_index=True)
FC["actual"] = Y.reindex(FC.ds).to_numpy()
FC["abnormal"] = ABN.reindex(FC.ds).to_numpy()
FC.to_csv(OUT / "forecasts.csv.gz", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ chỉ số (như Cell 11 notebook)
SCALE = (Y - Y.shift(7)).abs()[TR][~ABN[TR] & ~ABN.shift(7, fill_value=False)[TR]].mean()


def metrics(g):
    y, p = g.actual.to_numpy(), g.yhat.to_numpy()
    e = np.abs(y - p)
    den = np.abs(y) + np.abs(p)
    mse = (e ** 2).mean()
    return pd.Series({"n": len(g), "MAE": e.mean(), "MSE": mse, "RMSE": np.sqrt(mse),
                      "MAPE": 100 * np.mean(e[y > 0] / y[y > 0]),
                      "sMAPE": 100 * np.mean(np.where(den > 0, 2 * e / np.where(den > 0, den, 1), 0)),
                      "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), "MASE": e.mean() / SCALE})


ok = FC[~FC.abnormal.astype(bool) & FC.yhat.notna()]
COLS = ["MAE", "MSE", "RMSE", "MAPE", "sMAPE", "R2", "MASE"]
MET = (pd.concat([ok[ok.step <= h].assign(horizon=h) for h in HORIZONS])
       .groupby(["split", "nhom", "model", "horizon"]).apply(metrics).reset_index())
MET.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
ok.groupby(["split", "nhom", "model", "step"]).apply(metrics).reset_index() \
  .to_csv(OUT / "metrics_by_step.csv", index=False, encoding="utf-8-sig")

order = list(MODELS)
lines = []
for phase in PHASES:
    for h in HORIZONS:
        t = MET[(MET.split == phase) & (MET.horizon == h)].set_index("model").reindex(order).dropna(how="all")
        t = t[["nhom"] + COLS]
        lines.append(f"\n=== {SITE} – {phase} – dự báo {h} ngày (trung bình sai số ngày 1…{h}) ===")
        lines.append(t.to_string(formatters={"MAE": "{:,.0f}".format, "MSE": "{:,.0f}".format,
                                             "RMSE": "{:,.0f}".format, "MAPE": "{:.2f}".format,
                                             "sMAPE": "{:.2f}".format, "R2": "{:.3f}".format,
                                             "MASE": "{:.3f}".format}))
    piv = MET[MET.split == phase].pivot(index="model", columns="horizon", values="sMAPE").reindex(order).dropna()
    lines.append(f"\n--- Tóm tắt sMAPE (%) {phase}, h = 1/7/14/30 ---\n" + piv.round(2).to_string())
txt = "\n".join(lines)
(OUT / "bang_ket_qua.txt").write_text(txt, encoding="utf-8")
print(txt)
