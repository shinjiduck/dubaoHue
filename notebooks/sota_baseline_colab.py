# %% [markdown]
# # Baseline SOTA: dự báo lượt vé tham quan 4 di tích Huế
#
# **Phạm vi giai đoạn này:** (1) tiền xử lý, (2) chạy baseline với siêu tham số **mặc định** của thư viện.
# Chưa tối ưu siêu tham số, chưa phân rã chuỗi.
#
# **Mô hình** (không dùng các mô hình thầy đã dùng: ETS, SARIMAX, ARIMAX, TBATS, RandomForest, ARX-Ridge,
# LSTM, GRU, MLP, 1D-CNN, Transformer gốc, TFT):
#
# | Nhóm | Mô hình | Thư viện |
# |---|---|---|
# | Học sâu (huấn luyện) | PatchTST, iTransformer, TimeMixer, TimeXer, TSMixerx, N-HiTS, NBEATSx | `neuralforecast` (Nixtla) |
# | Foundation model (zero-shot) | Chronos-2, TimesFM 3.0 | `chronos-forecasting` (Amazon), `timesfm` (Google) |
# | Mốc so sánh | Seasonal Naive-7 | tự viết |
#
# **Chân trời:** 1, 7, 14, 30 ngày. **Đánh giá:** rolling-origin, MAE, RMSE, MASE, sMAPE cho từng di tích × chân trời.
#
# Chạy trên Colab: *Runtime → Change runtime type → T4 GPU*, rồi *Run all* (~30–60 phút).

# %% [markdown]
# ## Cell 1. Cài thư viện và lấy dữ liệu
# Dữ liệu, bảng lịch Việt Nam và `events.csv` lấy từ repo của khóa luận để dùng **cùng một nguồn** với các bước B1/B2.

# %%
# COLAB: !pip install -q neuralforecast "chronos-forecasting>=2.0" "timesfm[torch]"
# COLAB: !git clone -q https://github.com/shinjiduck/dubaoHue.git /content/dubaoHue 2>/dev/null || git -C /content/dubaoHue pull -q

# %% [markdown]
# ## Cell 2. Cấu hình chung và cố định seed

# %%
import logging
import os
import random
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

ROOT = Path(os.environ.get("DUBAOHUE_ROOT", "/content/dubaoHue"))   # thư mục repo
sys.path.insert(0, str(ROOT / "backend"))                         # để import core.* của repo
OUT = Path(os.environ.get("SOTA_OUT", ROOT / "results" / "sota"))
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
HORIZONS = [1, 7, 14, 30]
H = max(HORIZONS)          # mỗi mô hình dự báo 1 lần 30 bước; chân trời k = bước thứ k
INPUT_SIZE = 2 * H         # độ dài cửa sổ quá khứ = 60 ngày (bắt buộc khai báo trong neuralforecast; 2·h là giá trị hay dùng trong tài liệu Nixtla)
QUICK = os.environ.get("QUICK") == "1"   # chỉ để chạy thử nhanh trên CPU; trên Colab để False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed=SEED):
    """Cố định mọi nguồn ngẫu nhiên để chạy lại ra cùng kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


set_seed()
print("Thiết bị:", DEVICE, "| QUICK =", QUICK)

# %% [markdown]
# ## Cell 3. Đọc dữ liệu, chuẩn hoá ngày, kiểm tra ngày thiếu
# Dùng `core.data` của repo (đã có test):
# - Cột `date` đọc theo định dạng `%Y-%m-%d` → `datetime64`; sắp xếp theo di tích, ngày.
# - Kiểm tra: ngày trùng, giá trị âm, ngày thiếu, nội địa + quốc tế = tổng.
# - Ngày thiếu (nếu có) được điền bằng **giá trị ngày trước** (ffill) — chỉ dùng quá khứ, không rò rỉ.
# - Bỏ 01–09/11/2022 (đầu chuỗi, nhiều ngày 0 khách) → train còn 966 ngày.

# %%
from core.data import load_hue, read_files, validate  # noqa: E402

raw = read_files(sorted((ROOT / "data").glob("hue_*_daily_visitors_clean.csv")))
errors, warns = validate(raw)
print("Lỗi:", errors or "không có", "| Cảnh báo:", warns or "không có")
for name, g in raw.groupby("destination"):
    full = pd.date_range(g.date.min(), g.date.max())
    print(f"{name:10s} {g.date.min().date()} → {g.date.max().date()}  {len(g)} dòng, thiếu {len(full.difference(g.date))} ngày")

panel = load_hue(ROOT / "data", events_csv=ROOT / "events.csv")
SITES = panel.destinations
Y = panel.y.copy()                       # bảng rộng: hàng = ngày, cột = di tích (số vé gốc)
print(Y.shape, Y.index.min().date(), "→", Y.index.max().date())

# %% [markdown]
# ## Cell 4. Xử lý ngoại lai
# **Ngoại lai = ngày bất thường**: 0 vé, hoặc < 15% trung vị 28 ngày **trước đó** (bão lũ, đóng cửa…).
# Không dùng IQR/z-score vì ngày đông đột biến (Tết, 30/4) là tín hiệu thật, không phải lỗi.
#
# Cách xử lý:
# 1. **Đầu vào mô hình**: thay giá trị ngày bất thường bằng trung vị 28 ngày trước đó (chỉ nhìn quá khứ).
# 2. **Huấn luyện**: đánh dấu `available_mask = 0` → các ngày này không được tính vào hàm mất mát.
# 3. **Đánh giá**: không tính các ngày này vào chỉ số (không ai dự báo được ngày đóng cửa vì bão).

# %%
ABN = panel.abnormal.copy()
Y_IN = Y.copy()
for s in SITES:
    med = Y[s].where(~ABN[s] & (Y[s] > 0)).shift(1).rolling(28, min_periods=7).median()
    Y_IN[s] = Y[s].where(~ABN[s], med).fillna(Y[s])   # đầu chuỗi chưa đủ 28 ngày thì giữ nguyên

print("Số ngày bất thường:", ABN.sum().to_dict())
for s in SITES:
    d = ABN.index[ABN[s]]
    print(f"  {s}: " + ", ".join(x.strftime("%d/%m/%y") for x in d))

# %% [markdown]
# ## Cell 5. Biến ngoại sinh (đều **biết trước** được cho ngày tương lai)
# - Lịch Việt Nam (`core.calendar_vn`): 1/1, 30/4, 1/5, 2/9, Giỗ Tổ, Tết (trước / mùng 1 / sau / 6–21 ngày sau),
#   cuối năm, đầu tháng 6, sau Quốc khánh.
# - Cuối tuần; thứ trong tuần và tháng mã hoá sin/cos (tránh coi thứ 7 "lớn hơn" thứ 2).
# - Sự kiện có kế hoạch từ `events.csv`: **Festival Huế** (`festival`), nghỉ lễ dài (`holiday_break`), miễn phí vé (`free_entry`).
#   Loại không biết trước (bão, đóng cửa) **không** dùng làm biến tương lai.

# %%
from core.calendar_vn import calendar  # noqa: E402
from core.events import event_features_known  # noqa: E402

ALL_DATES = pd.date_range(Y.index.min(), Y.index.max() + pd.Timedelta(days=H))   # +H ngày để có biến cho cửa sổ cuối
cal = calendar(ALL_DATES).drop(columns=["dow", "month"])    # chỉ giữ dạng sin/cos của thứ và tháng
EX = []
for s in SITES:
    e = event_features_known(ALL_DATES, s, panel.events)
    EX.append(cal.join(e).assign(unique_id=s).rename_axis("ds").reset_index())
EX = pd.concat(EX, ignore_index=True)
EXOG = [c for c in EX.columns if c not in ("unique_id", "ds")]
EX[EXOG] = EX[EXOG].astype("float32")
print(len(EXOG), "biến ngoại sinh:", EXOG)

# %% [markdown]
# ## Cell 6. Chia train / validation / test theo thời gian và chuẩn hoá
# - Chia theo thời gian, không xáo trộn (cột `split` của dữ liệu): train → validation → test.
# - Biến đổi `log1p` (giảm lệch phải), rồi **z-score theo từng di tích với trung bình/độ lệch chuẩn tính trên train**.
# - Giao thức: chấm **validation** thì mô hình học trên train; chấm **test** thì học lại trên train + validation.

# %%
TR, VA, TE = (panel.dates(k) for k in ("train", "validation", "test"))
for k, d in zip(("train", "validation", "test"), (TR, VA, TE)):
    print(f"{k:10s} {d.min().date()} → {d.max().date()}  {len(d)} ngày")

LOG = np.log1p(Y_IN)
MU = LOG.loc[TR].mean()           # chỉ fit trên train
SD = LOG.loc[TR].std()
Z = (LOG - MU) / SD


def to_raw(site, z):
    """Đảo chuẩn hoá: z → số vé."""
    return np.clip(np.expm1(np.asarray(z) * SD[site] + MU[site]), 0, None)


LONG = (Z.rename_axis("ds").reset_index().melt("ds", var_name="unique_id", value_name="y")
        .merge(ABN.rename_axis("ds").reset_index().melt("ds", var_name="unique_id", value_name="abn"))
        .merge(EX, on=["unique_id", "ds"]))
LONG["available_mask"] = (~LONG.pop("abn")).astype("float32")
LONG = LONG.sort_values(["unique_id", "ds"], ignore_index=True)
LONG.head()

# %% [markdown]
# ## Cell 7. Rolling-origin
# Với mỗi ngày gốc *t* (cutoff), mô hình chỉ thấy dữ liệu ≤ *t* và dự báo *t+1 … t+30*.
# Dự báo cho ngày *s* ở chân trời *k* lấy từ cutoff *t = s − k*. Cutoff trượt từng ngày qua cả tập chấm,
# tham số mô hình giữ cố định (không huấn luyện lại ở mỗi cutoff) — giống giao thức B1/B2.

# %%
def cutoffs_for(eval_dates):
    c = pd.date_range(eval_dates.min() - pd.Timedelta(days=H), eval_dates.max() - pd.Timedelta(days=1))
    return c[::30] if QUICK else c


def keep_eval(fc, eval_dates):
    """Giữ các dự báo có ngày đích nằm trong tập chấm và bước thuộc HORIZONS."""
    fc["horizon"] = (fc.ds - fc.cutoff).dt.days
    return fc[fc.horizon.isin(HORIZONS) & fc.ds.isin(eval_dates)].reset_index(drop=True)


def seasonal_naive7(eval_dates):
    """ŷ(t+k) = giá trị cùng thứ gần nhất đã biết tại t = y(t+k − 7·⌈k/7⌉)."""
    rows = []
    for k in HORIZONS:
        lag = 7 * int(np.ceil(k / 7))
        for s in SITES:
            p = Y_IN[s].shift(lag).reindex(eval_dates)
            rows.append(pd.DataFrame({"unique_id": s, "ds": eval_dates, "horizon": k,
                                      "cutoff": eval_dates - pd.Timedelta(days=k), "yhat": p.values}))
    return pd.concat(rows, ignore_index=True)

# %% [markdown]
# ## Cell 8. Các mô hình neuralforecast với siêu tham số mặc định
# Chỉ khai báo các tham số **bắt buộc** (`h`, `input_size`, `n_series` cho mô hình đa biến) và seed.
# Biến ngoại sinh được đưa vào theo khả năng của từng mô hình (đọc từ thuộc tính của lớp):
# - Nhận biến tương lai (`futr_exog`): iTransformer, TSMixerx, N-HiTS, NBEATSx.
# - Chỉ nhận biến quá khứ (`hist_exog`): TimeXer (thiết kế gốc dùng biến ngoại sinh quá khứ).
# - Không nhận biến ngoại sinh: PatchTST, TimeMixer (chỉ dùng chuỗi số vé).
#
# TSMixer được dùng ở bản **TSMixerx** (cùng kiến trúc, thêm biến ngoại sinh) của neuralforecast.

# %%
from neuralforecast import NeuralForecast  # noqa: E402
from neuralforecast.models import NBEATSx, NHITS, PatchTST, TimeMixer, TimeXer, TSMixerx, iTransformer  # noqa: E402

MODEL_CLASSES = [PatchTST, iTransformer, TimeMixer, TimeXer, TSMixerx, NHITS, NBEATSx]


def build(cls):
    kw = dict(h=H, input_size=INPUT_SIZE, random_seed=SEED, logger=False,
              enable_progress_bar=False, enable_model_summary=False)
    if cls.MULTIVARIATE:
        kw["n_series"] = len(SITES)
    if cls.EXOGENOUS_FUTR:
        kw["futr_exog_list"] = EXOG
    elif cls.EXOGENOUS_HIST:
        kw["hist_exog_list"] = EXOG
    if QUICK:
        kw["max_steps"] = 10
    return cls(**kw)


def rolling_nf(nf, model, hist, cutoffs):
    """Dự báo rolling-origin với mô hình đã huấn luyện.
    Mô hình đơn biến: gộp mọi cutoff vào 1 lần predict (mỗi cặp di tích × cutoff là 1 chuỗi riêng).
    Mô hình đa biến: cần đủ 4 di tích cùng lúc nên lặp từng cutoff."""
    name, mv = type(model).__name__, model.MULTIVARIATE
    groups = [[c] for c in cutoffs] if mv else [cutoffs[i:i + 64] for i in range(0, len(cutoffs), 64)]
    ctx = pd.Timedelta(days=INPUT_SIZE + H)
    out = []
    for grp in groups:
        parts, futs = [], []
        for c in grp:
            d = hist[(hist.ds <= c) & (hist.ds > c - ctx)].copy()
            f = EX[(EX.ds > c) & (EX.ds <= c + pd.Timedelta(days=H))].copy()
            d["site"], f["site"] = d.unique_id, f.unique_id
            if not mv:
                tag = "|" + c.strftime("%Y-%m-%d")
                d["unique_id"], f["unique_id"] = d.unique_id + tag, f.unique_id + tag
            d["cutoff"] = f["cutoff"] = c
            parts.append(d)
            futs.append(f)
        df, fut = pd.concat(parts), pd.concat(futs)
        p = nf.predict(df=df.drop(columns=["site", "cutoff"]),
                       futr_df=fut.drop(columns=["site", "cutoff"]) if model.EXOGENOUS_FUTR else None)
        p = p.reset_index() if "unique_id" not in p.columns else p
        key = fut[["unique_id", "ds", "site", "cutoff"]]
        p = p.merge(key, on=["unique_id", "ds"])
        out.append(pd.DataFrame({"unique_id": p.site, "ds": p.ds, "cutoff": p.cutoff, "z": p[name]}))
    fc = pd.concat(out, ignore_index=True)
    fc["yhat"] = [to_raw(s, z) for s, z in zip(fc.unique_id, fc.z)]
    return fc.drop(columns="z")

# %% [markdown]
# ## Cell 9. Foundation model zero-shot: Chronos-2 và TimesFM 3.0
# Không huấn luyện. Ở mỗi cutoff, đưa toàn bộ lịch sử số vé (đã xử lý ngoại lai) đến ngày *t*.
# Mỗi mô hình chạy 2 kiểu: chỉ chuỗi số vé, và **+ biến ngoại sinh tương lai** (lịch, sự kiện) — cả hai mô hình
# đều hỗ trợ sẵn biến biết trước cho tương lai.
# Lưu ý: trọng số TimesFM 3.0 chỉ dùng cho mục đích phi thương mại (nghiên cứu, khoá luận: được phép).

# %%
def contexts(cutoffs):
    """Danh sách (di tích, cutoff, chuỗi lịch sử ≤ t, biến ngoại sinh từ đầu chuỗi đến t+H)."""
    items = []
    for c in cutoffs:
        for s in SITES:
            hist = Y_IN[s].loc[:c]
            ex = EX[(EX.unique_id == s) & (EX.ds >= hist.index[0]) & (EX.ds <= c + pd.Timedelta(days=H))]
            items.append((s, c, hist, ex))
    return items


def to_frame(items, preds):
    rows = []
    for (s, c, _, _), p in zip(items, preds):
        rows.append(pd.DataFrame({"unique_id": s, "cutoff": c,
                                  "ds": pd.date_range(c + pd.Timedelta(days=1), periods=H),
                                  "yhat": np.clip(np.asarray(p, dtype=float)[:H], 0, None)}))
    return pd.concat(rows, ignore_index=True)


_FM = {}


def chronos2(cutoffs, with_cov):
    from chronos import Chronos2Pipeline
    if "chronos" not in _FM:
        _FM["chronos"] = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEVICE)
    items = contexts(cutoffs)
    df, fut = [], []
    for i, (s, c, hist, ex) in enumerate(items):
        e = ex.set_index("ds")[EXOG]
        d = pd.DataFrame({"item_id": i, "timestamp": hist.index, "target": hist.values})
        f = pd.DataFrame({"item_id": i, "timestamp": pd.date_range(c + pd.Timedelta(days=1), periods=H)})
        if with_cov:
            d = d.join(e, on="timestamp")
            f = f.join(e, on="timestamp")
        df.append(d)
        fut.append(f)
    p = _FM["chronos"].predict_df(pd.concat(df), future_df=pd.concat(fut) if with_cov else None,
                                  prediction_length=H, quantile_levels=[0.5])
    p = p.sort_values(["item_id", "timestamp"])
    preds = [g["predictions"].to_numpy() for _, g in p.groupby("item_id", sort=True)]
    return to_frame(items, preds)


def timesfm3(cutoffs, with_cov):
    from timesfm import TimesFM3Forecaster
    if "timesfm" not in _FM:
        _FM["timesfm"] = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device=DEVICE)
    items = contexts(cutoffs)
    ctx = [h.to_numpy(dtype=np.float32) for _, _, h, _ in items]
    cov = [ex[EXOG].to_numpy(dtype=np.float32).T for *_, ex in items] if with_cov else None
    out = _FM["timesfm"].predict_batch(contexts=ctx, horizon=H, past_future_covariates=cov)
    return to_frame(items, [o.forecast for o in out])


FOUNDATION = {"Chronos-2": lambda c: chronos2(c, False), "Chronos-2+exog": lambda c: chronos2(c, True),
              "TimesFM-3": lambda c: timesfm3(c, False), "TimesFM-3+exog": lambda c: timesfm3(c, True)}

# %% [markdown]
# ## Cell 10. Chạy tất cả mô hình trên validation và test

# %%
PHASES = {"validation": (TR, VA), "test": (TR.union(VA), TE)}   # (dữ liệu huấn luyện, tập chấm)
# Chỉ dùng khi chạy song song trên máy nhiều nhân: ONLY = danh sách mô hình của tiến trình này,
# FC_CSV = file dự báo đã gộp từ các tiến trình. Trên Colab để trống cả hai.
ONLY = [m for m in os.environ.get("ONLY", "").split(",") if m]
FC_CSV = os.environ.get("FC_CSV")
if os.environ.get("PHASE"):                      # chạy riêng validation hoặc test
    PHASES = {os.environ["PHASE"]: PHASES[os.environ["PHASE"]]}
RUN_NF = [c for c in MODEL_CLASSES if not ONLY or c.__name__ in ONLY]
RUN_FM = {k: f for k, f in FOUNDATION.items() if not ONLY or k in ONLY}

FC, TIMES = [], []
for phase, (fit_dates, eval_dates) in PHASES.items():
    cut = cutoffs_for(eval_dates)
    hist = LONG[LONG.ds <= eval_dates.max()]
    if FC_CSV:
        continue
    FC.append(seasonal_naive7(eval_dates).assign(model="SeasonalNaive7", split=phase))
    for cls in RUN_NF:
        set_seed()
        t0 = time.time()
        model = build(cls)
        nf = NeuralForecast(models=[model], freq="D")
        nf.fit(df=LONG[LONG.ds.isin(fit_dates)])      # chỉ dữ liệu trước tập chấm
        fc = keep_eval(rolling_nf(nf, model, hist, cut), eval_dates)
        FC.append(fc.assign(model=cls.__name__, split=phase))
        TIMES.append((phase, cls.__name__, time.time() - t0))
        print(f"{phase:10s} {cls.__name__:12s} {time.time() - t0:6.0f}s", flush=True)
    for name, fn in RUN_FM.items():
        t0 = time.time()
        fc = keep_eval(fn(cut), eval_dates)
        FC.append(fc.assign(model=name, split=phase))
        TIMES.append((phase, name, time.time() - t0))
        print(f"{phase:10s} {name:14s} {time.time() - t0:6.0f}s", flush=True)

if FC_CSV:
    FC = pd.read_csv(FC_CSV, parse_dates=["ds", "cutoff"]).drop(columns=["actual", "abnormal"], errors="ignore")
else:
    FC = pd.concat(FC, ignore_index=True)
FC["actual"] = [Y.at[d, s] for d, s in zip(FC.ds, FC.unique_id)]
FC["abnormal"] = [bool(ABN.at[d, s]) for d, s in zip(FC.ds, FC.unique_id)]
FC.to_csv(OUT / "forecasts.csv", index=False, encoding="utf-8-sig")
if TIMES:
    pd.DataFrame(TIMES, columns=["split", "model", "seconds"]).to_csv(OUT / "run_times.csv", index=False)
print(FC.groupby(["split", "model"]).size().unstack(0))

# %% [markdown]
# ### Kiểm tra chống rò rỉ
# Làm hỏng toàn bộ số vé **sau** ngày gốc *t* (cộng thêm một lượng lớn): nếu dự báo tại *t* không đổi
# thì mô hình chắc chắn không nhìn thấy tương lai. Kiểm tra với mô hình neuralforecast cuối cùng và Chronos-2.

# %%
c = cut[len(cut) // 2]
if RUN_NF and not FC_CSV:
    broken = hist.copy()
    broken.loc[broken.ds > c, "y"] += 5.0
    p1, p2 = rolling_nf(nf, model, hist, [c]), rolling_nf(nf, model, broken, [c])
    assert np.allclose(p1.yhat, p2.yhat), "RÒ RỈ: dự báo thay đổi khi sửa dữ liệu tương lai"
    print(f"OK: {type(model).__name__} không dùng dữ liệu sau ngày gốc {c.date()}")
if "Chronos-2+exog" in RUN_FM and not FC_CSV:
    q1 = chronos2(pd.DatetimeIndex([c]), True)
    _saved = Y_IN.copy()
    Y_IN.loc[Y_IN.index > c] *= 10
    q2 = chronos2(pd.DatetimeIndex([c]), True)
    Y_IN = _saved
    assert np.allclose(q1.yhat, q2.yhat, rtol=1e-4), "RÒ RỈ ở Chronos-2"
    print(f"OK: Chronos-2 không dùng dữ liệu sau ngày gốc {c.date()}")

# %% [markdown]
# ## Cell 11. Chỉ số đánh giá
# - **MAE**, **RMSE**: theo số vé.
# - **MASE** = MAE / MAE của Seasonal Naive-7 *trong mẫu* (trên train, ngày thường) — < 1 nghĩa là tốt hơn mốc mùa vụ.
# - **sMAPE** = 100/n · Σ 2|y − ŷ| / (|y| + |ŷ|) — chỉ số xếp hạng chính.
# Ngày bất thường không được tính.

# %%
SCALE = {s: (Y[s] - Y[s].shift(7)).abs()[TR][~ABN[s][TR] & ~ABN[s].shift(7, fill_value=False)[TR]].mean()
         for s in SITES}


def metrics(g):
    y, p = g.actual.to_numpy(), g.yhat.to_numpy()
    e = np.abs(y - p)
    den = np.abs(y) + np.abs(p)
    return pd.Series({"n": len(g), "MAE": e.mean(), "RMSE": np.sqrt((e ** 2).mean()),
                      "MASE": e.mean() / SCALE[g.name[2]],
                      "sMAPE": 100 * np.mean(np.where(den > 0, 2 * e / np.where(den > 0, den, 1), 0))})


ok = FC[~FC.abnormal & FC.yhat.notna()]
MET = ok.groupby(["split", "model", "unique_id", "horizon"]).apply(metrics).reset_index()
MET = MET.rename(columns={"unique_id": "destination"})
MET.to_csv(OUT / "metrics_by_site.csv", index=False, encoding="utf-8-sig")

AVG = MET.groupby(["split", "model", "horizon"])[["MAE", "RMSE", "MASE", "sMAPE"]].mean().reset_index()
AVG.to_csv(OUT / "metrics_mean_4_sites.csv", index=False, encoding="utf-8-sig")

for sp in [s for s in ("validation", "test") if s in set(AVG.split)]:
    t = AVG[AVG.split == sp].pivot(index="model", columns="horizon", values="sMAPE").round(2)
    t = t.sort_values(30)
    t.to_csv(OUT / f"smape_{sp}.csv", encoding="utf-8-sig")
    print(f"\nsMAPE (%) trung bình 4 di tích – {sp}")
    print(t.to_string())

# %% [markdown]
# ## Cell 12. Bảng chi tiết từng di tích × chân trời (test)

# %%
for m in ("sMAPE", "MASE"):
    t = MET[MET.split == "test"].pivot_table(index="model", columns=["destination", "horizon"], values=m).round(2)
    t.to_csv(OUT / f"{m.lower()}_test_by_site.csv", encoding="utf-8-sig")
    print(f"\n{m} – test")
    print(t.to_string())

# %% [markdown]
# ## Cell 13. Biểu đồ
# 1. sMAPE test theo chân trời cho mọi mô hình.
# 2. Thực tế và dự báo trên test: mỗi chân trời 1 hình, 4 di tích; vẽ Seasonal Naive-7 và mô hình
#    **tốt nhất trên validation** ở chân trời đó (chọn theo validation, không nhìn test).

# %%
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

t = AVG[AVG.split == "test"].pivot(index="model", columns="horizon", values="sMAPE").sort_values(30)
fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
w = 0.2
for j, k in enumerate(HORIZONS):
    ax.bar(np.arange(len(t)) + (j - 1.5) * w, t[k], width=w, color=PALETTE[j], edgecolor="white", label=f"h = {k}")
ax.set_xticks(np.arange(len(t)), t.index, rotation=30, ha="right")
ax.set_ylabel("sMAPE (%) – thấp hơn là tốt hơn")
ax.set_title("sMAPE trên test, trung bình 4 di tích", loc="left")
ax.grid(axis="y", color="#e6e6e6")
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=4)
fig.tight_layout()
fig.savefig(OUT / "smape_test_bar.png")
plt.show()

val = AVG[(AVG.split == "validation") & (AVG.model != "SeasonalNaive7")]
BEST = val.loc[val.groupby("horizon").sMAPE.idxmin()].set_index("horizon").model
print("Mô hình tốt nhất trên validation:", BEST.to_dict())

for k in HORIZONS:
    fig, axes = plt.subplots(len(SITES), 1, figsize=(10, 2.3 * len(SITES)), dpi=130, sharex=True)
    for ax, s in zip(axes, SITES):
        g = FC[(FC.split == "test") & (FC.unique_id == s) & (FC.horizon == k)]
        a = g[g.model == "SeasonalNaive7"].sort_values("ds")
        b = g[g.model == BEST[k]].sort_values("ds")
        ax.plot(a.ds, a.actual, color="#191919", lw=1.4, label="Thực tế")
        ax.plot(a.ds, a.yhat, color="#9c9c9c", lw=1.0, label="Seasonal Naive-7")
        ax.plot(b.ds, b.yhat, color=PALETTE[0], lw=1.3, label=BEST[k])
        ax.set_title(s, loc="left", fontsize=9)
        ax.grid(axis="y", color="#e6e6e6")
    axes[0].legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.45))
    fig.suptitle(f"Test – chân trời {k} ngày", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / f"actual_vs_forecast_h{k}.png")
    plt.show()

# %% [markdown]
# ## Cell 14. Tải kết quả về máy (Colab)

# %%
print("Các file kết quả:", sorted(p.name for p in OUT.iterdir()))
# COLAB: !cd /content/dubaoHue/results && zip -qr /content/sota_results.zip sota
# COLAB: from google.colab import files; files.download("/content/sota_results.zip")
