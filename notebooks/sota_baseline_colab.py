# %% [markdown]
# # Dự báo lượt vé tham quan 4 di tích Huế – mô hình SOTA
#
# **Phạm vi:** (1) tiền xử lý, (2) mô hình với siêu tham số **mặc định** của thư viện (chưa tối ưu, chưa phân rã chuỗi).
#
# **Thiết kế thực nghiệm đồng nhất** (theo góp ý GVHD): mọi mô hình dùng **cùng** cách chia train/validation/test,
# cùng tiền xử lý, cùng rolling-origin và cùng chỉ số.
# - **Thực nghiệm 1:** so sánh mọi mô hình trên **dữ liệu gốc** (chỉ chuỗi số vé) → tìm mô hình tốt nhất.
# - **Thực nghiệm 2:** tác động của biến ngoại sinh – mỗi mô hình nhận được biến chạy 4 cấu hình:
#   không biến, chỉ **lịch**, chỉ **sự kiện**, **lịch + sự kiện** → biết đóng góp đến từ nhóm biến nào.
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
# **Chân trời:** 1, 7, 14, 30 ngày. **Đánh giá:** rolling-origin, MAE, RMSE, MASE, sMAPE cho từng di tích × chân trời; chân trời h = trung bình các ngày 1…h.
#
# Chạy trên Colab: *Runtime → Change runtime type → T4 GPU*, rồi *Run all*.

# %% [markdown]
# ## Cell 1. Cài thư viện và lấy dữ liệu
# Dữ liệu, bảng lịch Việt Nam và `events.csv` lấy từ repo của khóa luận để dùng **cùng một nguồn** dữ liệu.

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
H = max(HORIZONS)          # mỗi mô hình dự báo 1 lần 30 bước; lưu đủ 30 bước, chân trời h = các bước 1…h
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
# ### Cell 4b. (Tuỳ chọn A1) Tách nội địa / quốc tế – `SPLIT=ndqt`
# Khách nội địa và quốc tế có mùa vụ ngược nhau (nội địa đỉnh tháng 6–7 và cuối tuần; quốc tế đỉnh tháng 1–3, 11,
# gần như không đổi theo thứ) và gần như không tương quan. Chế độ `ndqt`:
# - Mô hình dự báo **8 chuỗi con** (`"Đại Nội|nd"`, `"Đại Nội|qt"`, …) thay vì 4 chuỗi tổng.
# - Mỗi chuỗi con xử lý giống hệt chuỗi tổng: log1p + z-score riêng, ngày bất thường thay bằng trung vị 28 ngày trước.
# - **Ngày bất thường xác định trên chuỗi TỔNG** (quy tắc đã chốt) rồi áp cho cả 2 chuỗi con. Ngày miễn vé (nội địa ≈ 0,
#   quốc tế bình thường) KHÔNG bị che: đây là sự kiện biết trước, có cờ `evt_free_entry` để mô hình học.
# - Dự báo xong đổi về số vé rồi **cộng: tổng = nội địa + quốc tế** (`to_sites`), chấm trên TỔNG như cũ
#   → so trực tiếp được với chế độ `tong` (mặc định).
#
# Quy ước tên: `SITES` = 4 di tích (dùng để CHẤM), `SER` = các chuỗi mô hình thấy (= SITES nếu không tách).
# `Y_IN`, `ABN_IN`, `LOG` theo SER; `Y`, `ABN` (thực tế, ngày bị loại khi chấm) luôn theo SITES.

# %%
SPLIT = os.environ.get("SPLIT", "tong")
assert SPLIT in ("tong", "ndqt"), "SPLIT phải là tong hoặc ndqt"
Y_IN_TOT = Y_IN                                   # chuỗi tổng đã xử lý ngoại lai – Seasonal Naive-7 luôn dùng chuỗi này
if SPLIT == "ndqt":
    SER = [f"{s}|{p}" for s in SITES for p in ("nd", "qt")]
    sub = {}
    for p, col in (("nd", "domestic_visitors"), ("qt", "international_visitors")):
        w = raw.pivot(index="date", columns="destination", values=col).reindex(Y.index).astype(float)
        assert not w[SITES].isna().any().any(), f"thiếu {col}"
        for s in SITES:
            sub[f"{s}|{p}"] = w[s]
    Y_SUB = pd.DataFrame(sub)[SER]
    assert np.allclose(Y_SUB[[f"{s}|nd" for s in SITES]].to_numpy() + Y_SUB[[f"{s}|qt" for s in SITES]].to_numpy(),
                       Y[SITES].to_numpy()), "nội địa + quốc tế ≠ tổng"
    ABN_IN = pd.DataFrame({k: ABN[k.split("|")[0]] for k in SER})   # ngày bất thường của di tích → cả 2 chuỗi con
    Y_IN = Y_SUB.copy()
    for k in SER:   # cùng cách thay như chuỗi tổng; trung vị tính trên ngày bình thường > 0 của chính chuỗi con
        med = Y_SUB[k].where(~ABN_IN[k] & (Y_SUB[k] > 0)).shift(1).rolling(28, min_periods=7).median()
        Y_IN[k] = Y_SUB[k].where(~ABN_IN[k], med).fillna(Y_SUB[k])
else:
    SER, ABN_IN = list(SITES), ABN


def site_of(k):
    """Tên di tích của một chuỗi mô hình ("Đại Nội|nd" → "Đại Nội")."""
    return k.split("|")[0]


def to_sites(fc):
    """Gộp dự báo chuỗi con về TỔNG của di tích (số vé gốc): ŷ_tổng = ŷ_nội địa + ŷ_quốc tế, theo từng (ngày gốc, ngày đích).
    Chế độ tong: trả nguyên. Kiểm tra mỗi (di tích, ngày gốc, ngày đích) có đủ 2 chuỗi con mới cộng."""
    if SPLIT == "tong":
        return fc
    fc = fc.assign(unique_id=fc.unique_id.map(site_of))
    g = fc.groupby(["unique_id", "ds", "cutoff"], as_index=False).agg(yhat=("yhat", "sum"), n=("yhat", "size"))
    assert (g.n == 2).all(), "thiếu chuỗi con khi cộng nội địa + quốc tế"
    return g.drop(columns="n")


print("Chế độ chuỗi:", SPLIT, "|", len(SER), "chuỗi mô hình:", SER)

# %% [markdown]
# ## Cell 5. Biến ngoại sinh – tách 2 nhóm để đo đóng góp riêng (đều **biết trước** cho ngày tương lai)
# - **Lịch** (`core.calendar_vn`): 1/1, 30/4, 1/5, 2/9, Giỗ Tổ, Tết (trước / mùng 1 / sau / 6–21 ngày sau),
#   cuối năm, đầu tháng 6, sau Quốc khánh, cuối tuần, thứ trong tuần và tháng (mã hoá sin/cos).
# - **Sự kiện** (`events.csv`, loại có kế hoạch): Festival Huế (`festival`), nghỉ lễ dài (`holiday_break`),
#   miễn phí vé (`free_entry`). Loại không biết trước (bão, đóng cửa) **không** dùng làm biến.
#
# 4 cấu hình biến ngoại sinh: `goc` (không biến – dữ liệu gốc), `lich`, `sukien`, `lich+sukien`.
# A2/A3 (14/12/2026) thêm `lich2` = lịch + âm lịch (mùng 1, rằm, rằm lớn, vị trí trong tháng âm) + nghỉ hè, ngày cầu
# nối, cuối tuần dài; và `lich2+sukien`. Hai cấu hình này chỉ chạy khi gọi tên qua EXOGS (mặc định vẫn 4 cấu hình cũ).

# %%
from core.calendar_vn import calendar, calendar_ext  # noqa: E402
from core.events import event_features_known  # noqa: E402

ALL_DATES = pd.date_range(Y.index.min(), Y.index.max() + pd.Timedelta(days=H))   # +H ngày để có biến cho cửa sổ cuối
cal = calendar(ALL_DATES).drop(columns=["dow", "month"])    # chỉ giữ dạng sin/cos của thứ và tháng
cal2 = calendar_ext(ALL_DATES)                               # A2/A3: biến lịch bổ sung (đều biết trước)
EX = []
for k in SER:   # mỗi chuỗi mô hình nhận biến lịch + sự kiện của di tích nó thuộc về
    e = event_features_known(ALL_DATES, site_of(k), panel.events)
    EX.append(cal.join(cal2).join(e).assign(unique_id=k).rename_axis("ds").reset_index())
EX = pd.concat(EX, ignore_index=True)
CAL_COLS = list(cal.columns)
CAL2_COLS = list(cal2.columns)
EVT_COLS = [c for c in EX.columns if c.startswith("evt_")]
EX[CAL_COLS + CAL2_COLS + EVT_COLS] = EX[CAL_COLS + CAL2_COLS + EVT_COLS].astype("float32")
EXOG_SETS = {"goc": [], "lich": CAL_COLS, "sukien": EVT_COLS, "lich+sukien": CAL_COLS + EVT_COLS,
             "lich2": CAL_COLS + CAL2_COLS, "lich2+sukien": CAL_COLS + CAL2_COLS + EVT_COLS}
EXOG_NAME = {"goc": "Không (dữ liệu gốc)", "lich": "Lịch", "sukien": "Sự kiện", "lich+sukien": "Lịch + sự kiện",
             "lich2": "Lịch mở rộng (A2/A3)", "lich2+sukien": "Lịch mở rộng + sự kiện"}
EXOG_DEFAULT = ["goc", "lich", "sukien", "lich+sukien"]     # cấu hình chạy khi không đặt EXOGS

# ---- Dự báo thời tiết GFS (chỉ TimesFM-3/Chronos-2; xem docs/Du_lieu_du_bao_thoi_tiet.md) ----------------------
# Khác biến lịch: giá trị của một ngày đích PHỤ THUỘC NGÀY GỐC t (dự báo phát hành ở t). Vì vậy không nằm trong EX
# mà được tạo riêng cho từng ngày gốc trong contexts() (Cell 9) bằng wx_for(t):
#   - ngày d ≤ t (phần lịch sử): dự báo 1 ngày phát hành ở d−1 (đã biết từ trước t);
#   - ngày t+k, k = 1…15: dự báo phát hành ĐÚNG ngày gốc t (thiếu bản phát hành t thì dùng bản t−1 với k+1);
#   - k > 15 (GFS không có) hoặc thiếu: giá trị trung tính 0 + cờ tt_thieu = 1.
# Không bao giờ dùng thời tiết thực đo của ngày tương lai, không dùng bản phát hành sau t (kiểm tra ở Cell 9).
# Biến: tt_mua = log1p(mưa mm), tt_tmax = nhiệt độ cao nhất; chuẩn hoá z bằng hằng số tính trên dự báo 1 ngày của
# các ngày trước 01/10/2024 (trước fold sớm nhất) → cùng một phép biến đổi cho mọi fold/pha, không nhìn tập chấm.
WX_COLS = ["tt_mua", "tt_tmax", "tt_thieu"]
GFS = pd.read_csv(ROOT / "data" / "gfs_hue_du_bao.csv", parse_dates=["ngay_goc", "ngay_dich"])
GFS["mua"] = np.log1p(GFS.mua_mm.clip(lower=0))
_ref = GFS[(GFS.k == 1) & (GFS.ngay_dich < "2024-10-01")]
WX_STATS = {c: (_ref[c].mean(), _ref[c].std()) for c in ("mua", "tmax_c")}
GFS["tt_mua"] = (GFS.mua - WX_STATS["mua"][0]) / WX_STATS["mua"][1]
GFS["tt_tmax"] = (GFS.tmax_c - WX_STATS["tmax_c"][0]) / WX_STATS["tmax_c"][1]
GFS_BY = {o: g.set_index("k")[["tt_mua", "tt_tmax"]] for o, g in GFS.groupby("ngay_goc")}


def _wx_past():
    """Phần lịch sử: ngày d nhận dự báo 1 ngày phát hành ở d−1 (thiếu thì bản d−2 với k=2)."""
    k1 = GFS[GFS.k == 1].set_index("ngay_dich")[["tt_mua", "tt_tmax"]]
    k2 = GFS[GFS.k == 2].set_index("ngay_dich")[["tt_mua", "tt_tmax"]]
    p = k1.reindex(ALL_DATES).combine_first(k2.reindex(ALL_DATES))
    p["tt_thieu"] = p.tt_mua.isna().astype(float)
    return p.fillna(0.0)


WX_PAST = _wx_past()


def wx_for(c, start, end):
    """Biến thời tiết cho các ngày start…end NHÌN TỪ NGÀY GỐC c (chỉ dùng bản phát hành ≤ c)."""
    c = pd.Timestamp(c)
    out = WX_PAST.loc[start:min(c, pd.Timestamp(end))].copy()
    fut = pd.date_range(c + pd.Timedelta(days=1), pd.Timestamp(end))
    if len(fut):
        f = pd.DataFrame({"tt_mua": 0.0, "tt_tmax": 0.0, "tt_thieu": 1.0}, index=fut)
        for lag in (0, 1):                                 # bản phát hành c, thiếu thì c−1
            o = c - pd.Timedelta(days=lag)
            if o in GFS_BY:
                g = GFS_BY[o]
                ks = np.array([(d - o).days for d in fut])
                ok = np.isin(ks, g.index)
                f.loc[fut[ok], ["tt_mua", "tt_tmax"]] = g.loc[ks[ok]].to_numpy()
                f.loc[fut[ok], "tt_thieu"] = 0.0
                break
        out = pd.concat([out, f])
    return out.astype("float32")


EXOG_SETS |= {"lich+sukien+tt": CAL_COLS + EVT_COLS + WX_COLS, "lich2+sukien+tt": CAL_COLS + CAL2_COLS + EVT_COLS + WX_COLS}
EXOG_NAME |= {"lich+sukien+tt": "Lịch + sự kiện + dự báo thời tiết", "lich2+sukien+tt": "Lịch mở rộng + sự kiện + thời tiết"}
# ---- Phân rã wavelet (25/12/2026, GVHD: PSO → GA → Wavelet) ------------------------------------------------------
# Biến đổi wavelet Haar "à trous" NHÂN QUẢ (Renaud, Starck & Murtagh 2005, "Wavelet-based combined signal filtering
# and prediction"): tách chuỗi (log1p + z-score) x thành các thành phần theo thang thời gian:
#     c0 = x;   c_j(t) = ½·(c_{j−1}(t) + c_{j−1}(t − 2^{j−1}));   d_j = c_{j−1} − c_j     (j = 1…J)
#     x = d_1 + d_2 + … + d_J + c_J   (cộng lại đúng bằng chuỗi gốc)
# d_1 ~ dao động 1–2 ngày, d_2 ~ 2–4 ngày, d_3 ~ 4–8 ngày (nhịp tuần), d_4 ~ 8–16 ngày, c_4 = xu hướng (trung bình
# trượt ~16 ngày). Khác DWT thông thường (dùng cả hai phía + xử lý biên → giá trị tại t phụ thuộc tương lai = RÒ RỈ),
# ở đây mỗi bước chỉ lấy t và t − 2^{j−1} → giá trị tại t CHỈ phụ thuộc x(≤ t). Vì vậy tính một lần trên cả chuỗi
# vẫn tương đương tính lại ở từng ngày gốc (kiểm tra bằng wl_leak_check ngay dưới).
# Các thành phần là biến QUÁ KHỨ (hist_exog: tương lai chưa biết) → chỉ dùng cho mô hình nhận hist_exog (GRU, LSTM…).
WL_J = int(os.environ.get("WL_LEVELS", "4"))
WL_COLS = [f"wl_d{j}" for j in range(1, WL_J + 1)] + [f"wl_c{WL_J}"]


def wavelet_causal(x, J=WL_J):
    """x: pd.Series theo ngày → DataFrame các cột WL_COLS. Đầu chuỗi (chưa có t − 2^{j−1}) dùng chính c(t)."""
    c, out = x.astype("float64"), {}
    for j in range(1, J + 1):
        prev = c.shift(2 ** (j - 1))
        cn = 0.5 * (c + prev.fillna(c))
        out[f"wl_d{j}"] = c - cn
        c = cn
    out[f"wl_c{J}"] = c
    return pd.DataFrame(out, index=x.index)


def wl_leak_check():
    """Wavelet tính trên cả chuỗi phải GIỐNG HỆT wavelet tính trên chuỗi cắt tại ngày gốc c (ở mọi ngày ≤ c);
    đối chứng: sửa x(c) thì thành phần tại c phải đổi."""
    x = pd.Series(np.random.default_rng(0).normal(size=400), index=pd.date_range("2024-01-01", periods=400))
    full = wavelet_causal(x)
    for c in x.index[[20, 150, 399]]:
        assert np.allclose(full.loc[:c], wavelet_causal(x.loc[:c])), "RÒ RỈ: wavelet tại t dùng dữ liệu sau t"
    y = x.copy()
    y.iloc[150] += 1
    assert not np.allclose(full.iloc[150], wavelet_causal(y).iloc[150]), "phép thử wavelet không đủ nhạy"
    assert np.allclose(full.sum(axis=1), x), "các thành phần wavelet không cộng lại bằng chuỗi gốc"
    print(f"KIỂM TRA WAVELET OK: nhân quả (không dùng dữ liệu sau t), {len(WL_COLS)} thành phần cộng lại = chuỗi gốc")


wl_leak_check()
EXOG_SETS |= {"lich+sukien+wl": CAL_COLS + EVT_COLS + WL_COLS}
EXOG_NAME |= {"lich+sukien+wl": "Lịch + sự kiện + thành phần wavelet (quá khứ)"}
print("Dự báo thời tiết GFS:", GFS.ngay_goc.nunique(), "ngày gốc; chuẩn hoá", {k: tuple(round(x, 2) for x in v) for k, v in WX_STATS.items()})
print(len(CAL_COLS), "biến lịch:", CAL_COLS)
print(len(CAL2_COLS), "biến lịch bổ sung A2/A3 (cấu hình lich2):", CAL2_COLS)
print(len(EVT_COLS), "biến sự kiện:", EVT_COLS)

# %% [markdown]
# ## Cell 6. Chia train / validation / test theo thời gian và chuẩn hoá
# - Chia theo thời gian, không xáo trộn (cột `split` của dữ liệu): train → validation → test.
# - Biến đổi `log1p` (giảm lệch phải), rồi **z-score theo từng di tích với trung bình/độ lệch chuẩn tính trên train**.
# - Giao thức **giống nhau cho mọi mô hình và mọi cấu hình**: chấm **validation** thì mô hình học trên train;
#   chấm **test** thì học lại trên train + validation.

# %%
TR, VA, TE = (panel.dates(k) for k in ("train", "validation", "test"))
for k, d in zip(("train", "validation", "test"), (TR, VA, TE)):
    print(f"{k:10s} {d.min().date()} → {d.max().date()}  {len(d)} ngày")

LOG = np.log1p(Y_IN)


def to_raw(site, z):
    """Đảo chuẩn hoá: z → số vé (dùng MU, SD của lần chuẩn hoá gần nhất – xem make_long)."""
    return np.clip(np.expm1(np.asarray(z) * SD[site] + MU[site]), 0, None)


def make_long(fit_dates, log=None):
    """Chuẩn hoá z-score với trung bình/độ lệch chuẩn tính CHỈ trên `fit_dates` (dữ liệu được học), rồi chuyển
    sang dạng dài cho neuralforecast. Gọi lại mỗi khi đổi dữ liệu học (mỗi pha validation/test, mỗi fold BO)
    → không bao giờ dùng thống kê của ngày mô hình chưa được học. Đặt luôn MU, SD toàn cục cho to_raw()."""
    global MU, SD, Z
    log = LOG if log is None else log
    MU, SD = log.loc[fit_dates].mean(), log.loc[fit_dates].std()
    Z = (log - MU) / SD
    lg = (Z.rename_axis("ds").reset_index().melt("ds", var_name="unique_id", value_name="y")
          .merge(ABN_IN.rename_axis("ds").reset_index().melt("ds", var_name="unique_id", value_name="abn"))
          .merge(EX, on=["unique_id", "ds"]))
    # thành phần wavelet nhân quả của chuỗi đã chuẩn hoá (Cell 5); chỉ mô hình có cột wl_* trong cấu hình mới dùng
    W = pd.concat([wavelet_causal(Z[k]).assign(unique_id=k) for k in Z.columns]).rename_axis("ds").reset_index()
    lg = lg.merge(W.astype({c: "float32" for c in WL_COLS}), on=["unique_id", "ds"])
    lg["available_mask"] = (~lg.pop("abn")).astype("float32")
    return lg.sort_values(["unique_id", "ds"], ignore_index=True)


def learn_dates(known, eval_start, window=0):
    """Giao thức đã chốt: ngày mục tiêu cuối được học = ngày đầu tập chấm − H (30 ngày).
    Mọi ngày gốc dự báo (từ ngày đầu tập chấm − H trở đi) đều ≥ ngày cuối được học → trọng số mô hình không
    chứa thông tin nào sau ngày gốc. window > 0: chỉ giữ `window` ngày gần nhất (cửa sổ trượt cố định)."""
    d = known[known <= eval_start - pd.Timedelta(days=H)]
    return d[-window:] if window else d


LONG = make_long(learn_dates(TR, VA.min()))
LONG.head()

# %% [markdown]
# ## Cell 7. Rolling-origin
# Với mỗi ngày gốc *t* (cutoff), mô hình chỉ thấy dữ liệu ≤ *t* và dự báo *t+1 … t+30*.
# Dự báo cho ngày *s* ở bước *k* lấy từ cutoff *t = s − k*. Cutoff trượt từng ngày qua cả tập chấm,
# tham số mô hình giữ cố định (không huấn luyện lại ở mỗi cutoff). Lưu **đủ 30 bước**: kết quả "dự báo h ngày"
# là sai số trung bình trên **các ngày 1, 2, …, h** (không chỉ riêng ngày thứ h) – xem Cell 11.

# %%
def cutoffs_for(eval_dates):
    c = pd.date_range(eval_dates.min() - pd.Timedelta(days=H), eval_dates.max() - pd.Timedelta(days=1))
    return c[::30] if QUICK else c


def keep_eval(fc, eval_dates):
    """Giữ các dự báo có ngày đích nằm trong tập chấm, ĐỦ cả 30 bước (cột `horizon` = bước k = 1…30).
    Chỉ số "chân trời h" tính sau trên các bước 1…h (Cell 11), nên phải giữ mọi bước."""
    fc["horizon"] = (fc.ds - fc.cutoff).dt.days
    return fc[fc.horizon.between(1, H) & fc.ds.isin(eval_dates)].reset_index(drop=True)


def seasonal_naive7(eval_dates):
    """ŷ(t+k) = giá trị cùng thứ gần nhất đã biết tại t = y(t+k − 7·⌈k/7⌉)."""
    rows = []
    for k in range(1, H + 1):
        lag = 7 * int(np.ceil(k / 7))
        for s in SITES:
            p = Y_IN_TOT[s].shift(lag).reindex(eval_dates)   # mốc so sánh: luôn trên chuỗi tổng
            rows.append(pd.DataFrame({"unique_id": s, "ds": eval_dates, "horizon": k,
                                      "cutoff": eval_dates - pd.Timedelta(days=k), "yhat": p.values}))
    return pd.concat(rows, ignore_index=True)

# %% [markdown]
# ## Cell 8. Các mô hình neuralforecast với siêu tham số mặc định
# Chỉ khai báo các tham số **bắt buộc** (`h`, `input_size`, `n_series` cho mô hình đa biến) và seed – giống nhau
# cho mọi cấu hình biến ngoại sinh. Cách mỗi mô hình nhận biến ngoại sinh (do thiết kế của mô hình):
# - Nhận biến tương lai (`futr_exog`): iTransformer, TSMixerx, N-HiTS, NBEATSx.
# - Chỉ nhận biến quá khứ (`hist_exog`): TimeXer (thiết kế gốc của TimeXer dùng biến ngoại sinh quá khứ).
# - **Không nhận biến ngoại sinh**: PatchTST, TimeMixer → chỉ có ở Thực nghiệm 1.
#
# TSMixer được dùng ở bản **TSMixerx** (cùng kiến trúc, thêm cổng nhận biến ngoại sinh); ở cấu hình `goc`
# không truyền biến nào nên tương đương TSMixer.

# %%
from neuralforecast import NeuralForecast  # noqa: E402
from neuralforecast.models import GRU, LSTM, NBEATSx, NHITS, PatchTST, TimeMixer, TimeXer, TSMixerx, iTransformer  # noqa: E402

MODEL_CLASSES = [PatchTST, iTransformer, TimeMixer, TimeXer, TSMixerx, NHITS, NBEATSx]
# Mô hình bổ sung, chỉ chạy khi gọi tên qua ONLY / BO_MODEL (không nằm trong bộ chính):
# GRU (16/12/2026) – để so với GRU của bài DEFI 2026 dưới cùng giao thức; nhận cả biến tương lai (lịch, sự kiện).
# LSTM (22/12/2026, GVHD: so PSO trên GRU và LSTM) – cùng cấu trúc mã hoá–giải mã như GRU.
EXTRA_CLASSES = [GRU, LSTM]


def supports_exog(cls):
    return bool(cls.EXOGENOUS_FUTR or cls.EXOGENOUS_HIST)


# Siêu tham số đã tối ưu bằng BO (notebooks/bo_tuning.py): file JSON {"Mô hình|cấu hình": {tham số: giá trị}}.
# Để trống = siêu tham số mặc định (Thực nghiệm 1/2).
import json  # noqa: E402

TUNED = json.loads(Path(os.environ["BO_PARAMS"]).read_text(encoding="utf-8")) if os.environ.get("BO_PARAMS") else {}


def build(cls, cols, params=None, exog_name=None, seed=SEED):
    """params: siêu tham số ghi đè mặc định (BO truyền vào khi thử; nếu None thì lấy từ TUNED nếu có).
    Hàm mất mát lưu trong JSON dạng chữ ("MAE", "HuberLoss", "MSE") → đổi thành đối tượng của neuralforecast."""
    kw = dict(h=H, input_size=INPUT_SIZE, random_seed=seed, logger=False,
              enable_progress_bar=False, enable_model_summary=False)
    if cls.MULTIVARIATE:
        kw["n_series"] = len(SER)
    wl = [c for c in cols if c in WL_COLS]            # thành phần wavelet: chỉ biết tới ngày gốc → biến quá khứ
    cols = [c for c in cols if c not in WL_COLS]
    if cols and cls.EXOGENOUS_FUTR:
        kw["futr_exog_list"] = cols
    elif cols and cls.EXOGENOUS_HIST:
        kw["hist_exog_list"] = cols
    if wl:
        assert cls.EXOGENOUS_HIST, f"{cls.__name__} không nhận biến quá khứ (hist_exog) → không dùng được wavelet"
        kw["hist_exog_list"] = kw.get("hist_exog_list", []) + wl
    if params is None and exog_name is not None:
        params = TUNED.get(f"{cls.__name__}|{exog_name}")
    kw.update(params or {})
    if isinstance(kw.get("loss"), str):
        from neuralforecast.losses import pytorch as nf_losses
        kw["loss"] = getattr(nf_losses, kw["loss"])()
    if QUICK:
        kw["max_steps"] = 10
    return cls(**kw)


def rolling_nf(nf, model, hist, cutoffs):
    """Dự báo rolling-origin với mô hình đã huấn luyện.
    Mô hình đơn biến: gộp mọi cutoff vào 1 lần predict (mỗi cặp di tích × cutoff là 1 chuỗi riêng).
    Mô hình đa biến: cần đủ 4 di tích cùng lúc nên lặp từng cutoff."""
    name, mv = type(model).__name__, model.MULTIVARIATE
    need_futr = bool(getattr(model, "futr_exog_list", None))
    groups = [[c] for c in cutoffs] if mv else [cutoffs[i:i + 64] for i in range(0, len(cutoffs), 64)]
    ctx = pd.Timedelta(days=model.input_size + H)   # input_size có thể khác 60 khi đã tối ưu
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
                       futr_df=fut.drop(columns=["site", "cutoff"]) if need_futr else None)
        p = p.reset_index() if "unique_id" not in p.columns else p
        key = fut[["unique_id", "ds", "site", "cutoff"]]
        p = p.merge(key, on=["unique_id", "ds"])
        out.append(pd.DataFrame({"unique_id": p.site, "ds": p.ds, "cutoff": p.cutoff, "z": p[name]}))
    fc = pd.concat(out, ignore_index=True)
    fc["yhat"] = [to_raw(s, z) for s, z in zip(fc.unique_id, fc.z)]
    return to_sites(fc.drop(columns="z"))         # chế độ ndqt: cộng nội địa + quốc tế về tổng di tích

# %% [markdown]
# ## Cell 9. Foundation model zero-shot: Chronos-2 và TimesFM 3.0
# Không huấn luyện (zero-shot). Ở mỗi cutoff, đưa lịch sử số vé (đã xử lý ngoại lai) đến ngày *t*;
# với cấu hình có biến, đưa thêm biến ngoại sinh từ đầu chuỗi đến *t + 30* (đều là biến biết trước).
# Lưu ý: trọng số TimesFM 3.0 chỉ dùng cho mục đích phi thương mại (nghiên cứu, khoá luận: được phép).

#
# **Tuỳ chọn khi dự báo** (không phải trọng số – mô hình vẫn zero-shot; chọn bằng kiểm định chéo 4 fold trong
# `notebooks/fm_tuning.py`, đọc qua biến môi trường FM_PARAMS = file JSON {"Mô hình|cấu hình": {tuỳ chọn}}):
# - `log`: đưa log1p(số vé) vào rồi đổi ngược bằng expm1 (đỉnh Tết/30-4 bớt lấn át).
# - `ctx`: chỉ đưa `ctx` ngày lịch sử gần nhất (0 = toàn bộ từ 11/2022).
# - Chronos-2 `cross`: dự báo chung 4 di tích của CÙNG một ngày gốc (cross-learning – mô hình nhìn các di tích
#   khác để dự báo một di tích). Chỉ gộp cùng ngày gốc → không ngày gốc nào thấy dữ liệu sau nó.
# - TimesFM-3 `sym` (trung bình đối xứng x và −x), `znorm` (chuẩn hoá z trước khi đưa vào), `detrend` (khử xu
#   hướng tuyến tính, mặc định bật), `revin` (tinh chỉnh RevIN lặp, mặc định bật).
FM_DEFAULT = {"Chronos-2": dict(log=False, ctx=0, cross=False),
              "TimesFM-3": dict(log=False, ctx=0, sym=False, znorm=False, detrend=True, revin=True)}
FM_TUNED = json.loads(Path(os.environ["FM_PARAMS"]).read_text(encoding="utf-8")) if os.environ.get("FM_PARAMS") else {}


def fm_opts(name, cols, opts=None):
    """Tuỳ chọn của mô hình nền tảng: opts truyền vào (fm_tuning) > FM_TUNED theo cấu hình biến > mặc định."""
    if opts is None:
        ex = next((k for k, v in EXOG_SETS.items() if v == cols), "goc")
        opts = FM_TUNED.get(f"{name}|{ex}", {})
    return FM_DEFAULT[name] | opts


# %%
def contexts(cutoffs, ctx=0, wx=False):
    """Danh sách (di tích, cutoff, chuỗi lịch sử ≤ t, biến ngoại sinh từ đầu chuỗi đến t+H).
    ctx > 0: chỉ giữ ctx ngày lịch sử gần nhất (biến ngoại sinh cắt theo cho khớp)."""
    items = []
    for c in cutoffs:
        for s in SER:
            hist = Y_IN[s].loc[:c]
            hist = hist.iloc[-ctx:] if ctx else hist
            ex = EX[(EX.unique_id == s) & (EX.ds >= hist.index[0]) & (EX.ds <= c + pd.Timedelta(days=H))]
            if wx:                                    # thời tiết: tạo riêng theo ngày gốc c (xem wx_for ở Cell 5)
                w = wx_for(c, ex.ds.min(), ex.ds.max())
                ex = ex.assign(**{k: w[k].reindex(ex.ds).to_numpy() for k in WX_COLS})
            items.append((s, c, hist, ex))
    return items


def to_frame(items, preds, log=False):
    rows = []
    for (s, c, _, _), p in zip(items, preds):
        p = np.asarray(p, dtype=float)[:H]
        p = np.expm1(p) if log else p                 # đưa vào log1p thì đổi ngược về số vé
        rows.append(pd.DataFrame({"unique_id": s, "cutoff": c,
                                  "ds": pd.date_range(c + pd.Timedelta(days=1), periods=H),
                                  "yhat": np.clip(p, 0, None)}))
    return to_sites(pd.concat(rows, ignore_index=True))   # chế độ ndqt: cộng nội địa + quốc tế về tổng di tích


_FM = {}


def chronos2(cutoffs, cols, opts=None):
    from chronos import Chronos2Pipeline
    o = fm_opts("Chronos-2", cols, opts)
    if "chronos" not in _FM:
        _FM["chronos"] = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEVICE)
    items = contexts(cutoffs, o["ctx"], wx=WX_COLS[0] in cols)
    df, fut = [], []
    for i, (s, c, hist, ex) in enumerate(items):
        y = np.log1p(hist.values) if o["log"] else hist.values
        d = pd.DataFrame({"item_id": i, "timestamp": hist.index, "target": y})
        f = pd.DataFrame({"item_id": i, "timestamp": pd.date_range(c + pd.Timedelta(days=1), periods=H)})
        if cols:
            e = ex.set_index("ds")[cols]
            d = d.join(e, on="timestamp")
            f = f.join(e, on="timestamp")
        df.append(d)
        fut.append(f)

    def run(idx, **kw):
        p = _FM["chronos"].predict_df(pd.concat([df[i] for i in idx]),
                                      future_df=pd.concat([fut[i] for i in idx]) if cols else None,
                                      prediction_length=H, quantile_levels=[0.5], **kw)
        return {k: g.sort_values("timestamp")["predictions"].to_numpy() for k, g in p.groupby("item_id")}

    if o["cross"]:
        # cross-learning: mỗi lần gọi CHỈ gồm 4 di tích của cùng 1 ngày gốc (items xếp theo ngày gốc, mỗi ngày 4 dòng)
        # batch_size đủ lớn để 4 chuỗi (+ biến ngoại sinh) nằm chung 1 lô → mô hình nhìn chéo giữa các di tích.
        res, n = {}, len(SER)
        for j in range(0, len(items), n):
            res |= run(range(j, j + n), cross_learning=True, batch_size=n * (1 + len(cols)))
    else:
        res = run(range(len(items)))
    return to_frame(items, [res[i] for i in range(len(items))], o["log"])


def timesfm3(cutoffs, cols, opts=None):
    from timesfm import TimesFM3Forecaster
    o = fm_opts("TimesFM-3", cols, opts)
    key = ("timesfm", o["detrend"], o["revin"])     # 2 tuỳ chọn này nằm trong cấu hình mô hình → nạp lại khi đổi
    if key not in _FM:
        _FM[key] = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device=DEVICE,
                                                      use_linear_detrending=o["detrend"],
                                                      use_iterative_cpm_revin=o["revin"])
    items = contexts(cutoffs, o["ctx"], wx=WX_COLS[0] in cols)
    ctx = [(np.log1p(h.to_numpy()) if o["log"] else h.to_numpy()).astype(np.float32) for _, _, h, _ in items]
    cov = [ex[cols].to_numpy(dtype=np.float32).T for *_, ex in items] if cols else None
    out = _FM[key].predict_batch(contexts=ctx, horizon=H, past_future_covariates=cov,
                                 use_symmetric_averaging=o["sym"], use_znorm=o["znorm"])
    return to_frame(items, [o_.forecast for o_ in out], o["log"])


FOUNDATION = {"Chronos-2": chronos2, "TimesFM-3": timesfm3}


def wx_leak_check():
    """Chống rò rỉ cho biến thời tiết: làm hỏng mọi bản dự báo phát hành SAU ngày gốc c → biến của c giữ nguyên;
    làm hỏng bản phát hành ĐÚNG c → biến tương lai phải đổi (phép thử đủ nhạy)."""
    global GFS_BY, WX_PAST
    c = pd.Timestamp("2025-01-15")
    a, b = c - pd.Timedelta(days=60), c + pd.Timedelta(days=H)
    base, saved, saved_p = wx_for(c, a, b), dict(GFS_BY), WX_PAST.copy()
    GFS_BY = {o: (g + 99 if o > c else g) for o, g in saved.items()}
    WX_PAST.loc[WX_PAST.index > c] += 99                  # phần lịch sử của ngày > c (phát hành ≥ c)
    same = wx_for(c, a, b).equals(base)
    GFS_BY = {o: (g + 99 if o == c else g) for o, g in saved.items()}
    diff = not wx_for(c, a, b).equals(base)
    GFS_BY, WX_PAST = saved, saved_p
    assert same, "RÒ RỈ: biến thời tiết ở ngày gốc c dùng bản dự báo phát hành sau c"
    assert diff, "Phép thử thời tiết không đủ nhạy"
    w = base.loc[c + pd.Timedelta(days=1):]
    assert w.tt_thieu.iloc[:15].eq(0).all() and w.tt_thieu.iloc[15:].eq(1).all()
    print(f"KIỂM TRA RÒ RỈ THỜI TIẾT OK (ngày gốc {c.date()}): k=1…15 lấy bản phát hành {c.date()}, k>15 = thiếu")


wx_leak_check()

# %% [markdown]
# ## Cell 10. Chạy mọi mô hình × mọi cấu hình biến ngoại sinh trên validation và test
# - **Thực nghiệm 1** = cấu hình `goc` của mọi mô hình.
# - **Thực nghiệm 2** = 4 cấu hình của mọi mô hình nhận được biến ngoại sinh.

# %%
# Cửa sổ huấn luyện: TRAIN_WINDOW = 0 → mở rộng (học mọi dữ liệu tới ngày đầu tập chấm − 30, mặc định);
# N > 0 → trượt cố định (chỉ học N ngày gần nhất, ví dụ 730 = 2 năm) – phải khớp với cách BO đã chọn tham số.
TRAIN_WINDOW = int(os.environ.get("TRAIN_WINDOW", "0"))
PHASES = {"validation": (learn_dates(TR, VA.min(), TRAIN_WINDOW), VA),            # (ngày được học, tập chấm)
          "test": (learn_dates(TR.union(VA), TE.min(), TRAIN_WINDOW), TE)}
for k, (f, e) in PHASES.items():   # kiểm tra cứng: học xong trước ngày gốc đầu tiên, không chạm tập chấm
    assert f.max() <= e.min() - pd.Timedelta(days=H), "RÒ RỈ: học quá ngày đầu tập chấm − 30"
    assert not f.isin(e).any() and not f.isin(TE).any(), "RÒ RỈ: dữ liệu học chứa ngày chấm/test"
    print(f"{k:10s} học {f.min().date()} → {f.max().date()} ({len(f)} ngày) | chấm {e.min().date()} → {e.max().date()}")
# Chỉ dùng khi chạy song song trên máy nhiều nhân: ONLY = mô hình, EXOGS = cấu hình, PHASE = tập chấm của
# tiến trình này; FC_CSV = file dự báo đã gộp từ các tiến trình. Trên Colab để trống tất cả.
SEEDS = [int(s) for s in os.environ.get("SEEDS", str(SEED)).split(",") if s]   # seed cho mô hình neuralforecast
print("Seed neuralforecast:", SEEDS)
ONLY = [m for m in os.environ.get("ONLY", "").split(",") if m]
EXOGS = [m for m in os.environ.get("EXOGS", "").split(",") if m] or EXOG_DEFAULT
FC_CSV = os.environ.get("FC_CSV")
if os.environ.get("PHASE"):
    PHASES = {os.environ["PHASE"]: PHASES[os.environ["PHASE"]]}

JOBS = []   # (tên mô hình, cấu hình, hàm tạo/hàm dự báo, là neuralforecast?)
for cls in MODEL_CLASSES + [c for c in EXTRA_CLASSES if c.__name__ in ONLY]:
    for ex in ([e for e, v in EXOG_SETS.items() if not set(v) & set(WX_COLS)] if supports_exog(cls) else ["goc"]):
        if set(EXOG_SETS[ex]) & set(WL_COLS) and not cls.EXOGENOUS_HIST:
            continue                                  # wavelet cần hist_exog
        JOBS.append((cls.__name__, ex, cls, True))
for name, fn in FOUNDATION.items():
    for ex in [e for e, v in EXOG_SETS.items() if not set(v) & set(WL_COLS)]:   # FM: không dùng wavelet
        JOBS.append((name, ex, fn, False))
JOBS = [j for j in JOBS if (not ONLY or j[0] in ONLY) and j[1] in EXOGS]
print(len(JOBS), "cặp mô hình × cấu hình:", [f"{m}[{e}]" for m, e, *_ in JOBS])

FC, TIMES, LAST_NF = [], [], None
for phase, (fit_dates, eval_dates) in PHASES.items():
    cut = cutoffs_for(eval_dates)
    assert cut.min() >= fit_dates.max(), "RÒ RỈ: có ngày gốc trước ngày cuối được học"
    LONG = make_long(fit_dates)                           # chuẩn hoá lại theo đúng dữ liệu học của pha này
    hist = LONG[LONG.ds <= eval_dates.max()]
    if FC_CSV:
        continue
    FC.append(seasonal_naive7(eval_dates).assign(model="SeasonalNaive7", exog="goc", split=phase))
    for name, ex, obj, is_nf in JOBS:
        set_seed()
        t0 = time.time()
        if is_nf:
            # Nhiều seed (SEEDS="42,43,44,45,46"): học lại với từng seed rồi lấy TRUNG BÌNH dự báo (ensemble seed)
            # → giảm dao động do khởi tạo ngẫu nhiên của mạng (1 seed lệch tới ~1 điểm sMAPE).
            fcs = []
            for sd in SEEDS:
                set_seed(sd)
                model = build(obj, EXOG_SETS[ex], exog_name=ex, seed=sd)
                nf = NeuralForecast(models=[model], freq="D")
                nf.fit(df=LONG[LONG.ds.isin(fit_dates)])      # chỉ dữ liệu trước tập chấm
                fcs.append(rolling_nf(nf, model, hist, cut))
            fc = fcs[0] if len(fcs) == 1 else \
                pd.concat(fcs).groupby(["unique_id", "ds", "cutoff"], as_index=False)["yhat"].mean()
            LAST_NF = (nf, model)
        else:
            fc = obj(cut, EXOG_SETS[ex])
        FC.append(keep_eval(fc, eval_dates).assign(model=name, exog=ex, split=phase))
        TIMES.append((phase, name, ex, time.time() - t0))
        print(f"{phase:10s} {name:12s} {ex:12s} {time.time() - t0:6.0f}s", flush=True)

if FC_CSV:
    FC = pd.read_csv(FC_CSV, parse_dates=["ds", "cutoff"]).drop(columns=["actual", "abnormal"], errors="ignore")
else:
    FC = pd.concat(FC, ignore_index=True)
FC["actual"] = [Y.at[d, s] for d, s in zip(FC.ds, FC.unique_id)]
FC["abnormal"] = [bool(ABN.at[d, s]) for d, s in zip(FC.ds, FC.unique_id)]
FC.to_csv(OUT / "forecasts.csv.gz", index=False, encoding="utf-8-sig")   # nén: đủ 30 bước nên file lớn
if TIMES:
    pd.DataFrame(TIMES, columns=["split", "model", "exog", "seconds"]).to_csv(OUT / "run_times.csv", index=False)
print(FC.groupby(["split", "model", "exog"]).size().unstack(0))

# %% [markdown]
# ### Kiểm tra chống rò rỉ
# Làm hỏng toàn bộ số vé **sau** ngày gốc *t*: nếu dự báo tại *t* không đổi thì mô hình chắc chắn không nhìn
# thấy tương lai. Kiểm tra với mô hình neuralforecast cuối cùng và với foundation model ở cấu hình đã chạy.

# %%
c = cut[len(cut) // 2]
if LAST_NF and not FC_CSV:
    nf, model = LAST_NF
    broken = hist.copy()
    broken.loc[broken.ds > c, "y"] += 5.0
    for k, g in broken.groupby("unique_id"):          # tính lại wavelet từ chuỗi đã sửa (để phép thử phủ cả wl_*)
        broken.loc[g.index, WL_COLS] = wavelet_causal(g.set_index("ds").y).to_numpy().astype("float32")
    p1, p2 = rolling_nf(nf, model, hist, [c]), rolling_nf(nf, model, broken, [c])
    assert np.allclose(p1.yhat, p2.yhat), "RÒ RỈ: dự báo thay đổi khi sửa dữ liệu tương lai"
    print(f"OK: {type(model).__name__} không dùng dữ liệu sau ngày gốc {c.date()}")
for name, ex, fn, is_nf in JOBS[-1:]:
    if is_nf or FC_CSV:
        continue
    q1 = fn(pd.DatetimeIndex([c]), EXOG_SETS[ex])
    _saved = Y_IN.copy()
    Y_IN.loc[Y_IN.index > c] *= 10
    q2 = fn(pd.DatetimeIndex([c]), EXOG_SETS[ex])
    Y_IN = _saved
    assert np.allclose(q1.yhat, q2.yhat, rtol=1e-4), f"RÒ RỈ ở {name}"
    print(f"OK: {name}[{ex}] không dùng dữ liệu sau ngày gốc {c.date()}")

# %% [markdown]
# ## Cell 11. Chỉ số đánh giá
# Theo yêu cầu của GVHD: MAE, MSE, RMSE, MAPE, sMAPE, R²; giữ thêm MASE. (y = thực tế, ŷ = dự báo, n = số cặp)
# - **MAE** = 1/n · Σ|y − ŷ| (vé/ngày). **MSE** = 1/n · Σ(y − ŷ)² (vé²). **RMSE** = √MSE (vé/ngày, phạt nặng sai lớn).
# - **MAPE** = 100/n · Σ|y − ŷ| / y — phóng to sai số ở ngày ít khách, thiên vị dự báo thấp → chỉ tham khảo.
# - **sMAPE** = 100/n · Σ 2|y − ŷ| / (|y| + |ŷ|) — **chỉ số xếp hạng chính**.
# - **R²** = 1 − Σ(y − ŷ)² / Σ(y − ȳ)², tính riêng từng di tích rồi lấy trung bình 4 di tích (gộp sẽ bị thổi phồng
#   vì Đại Nội đông hơn hẳn). R² < 0 = kém hơn đoán bằng ȳ của tập chấm (trên test SN7 có R² âm vì lặp đỉnh 30/4 trễ).
# - **MASE** = MAE / MAE của Seasonal Naive-7 *trong mẫu* (trên train, ngày thường) — < 1 nghĩa là tốt hơn mốc mùa vụ.
# - **R²_gộp, RMSE_gộp** (thêm 16/12/2026, để đối chiếu với bài DEFI 2026 của GVHD): xếp mọi cặp của 4 di tích thành
#   MỘT cột rồi tính (ȳ = trung bình chung 4 di tích). R²_gộp luôn cao hơn R² riêng vì SST chứa cả chênh lệch quy mô
#   giữa các di tích (Seasonal Naive-7: R² riêng âm nhưng R²_gộp ≈ 0,67) → báo kèm, ghi rõ cách tính.
# Ngày bất thường không được tính.
#
# **Chân trời h** (1, 7, 14, 30) = dự báo h ngày tới: chỉ số tính gộp trên mọi dự báo ở **bước 1…h**
# (ví dụ h = 7: các ngày 1, 2, …, 7). Với MAE, sMAPE, MASE, đây đúng bằng trung bình của chỉ số từng bước 1…h.
# Ngoài ra lưu chỉ số **theo từng bước k = 1…30** (`metrics_by_step.csv`) để xem sai số tăng dần theo ngày.

# %%
SCALE = {s: (Y[s] - Y[s].shift(7)).abs()[TR][~ABN[s][TR] & ~ABN[s].shift(7, fill_value=False)[TR]].mean()
         for s in SITES}
KEYS = ["split", "model", "exog", "unique_id", "horizon"]


def metrics(g):
    """Chỉ số của MỘT nhóm (tập × mô hình × cấu hình × di tích × chân trời). g gồm mọi cặp (ngày gốc, bước k) thuộc nhóm."""
    y, p = g.actual.to_numpy(), g.yhat.to_numpy()
    e = np.abs(y - p)
    den = np.abs(y) + np.abs(p)
    mse = (e ** 2).mean()
    return pd.Series({"n": len(g), "MAE": e.mean(), "MSE": mse, "RMSE": np.sqrt(mse),
                      # MAPE: ngày bất thường (0 vé) đã bị loại nên y > 0; vẫn chặn y = 0 cho an toàn
                      "MAPE": 100 * np.mean(e[y > 0] / y[y > 0]),
                      "sMAPE": 100 * np.mean(np.where(den > 0, 2 * e / np.where(den > 0, den, 1), 0)),
                      # R² = 1 − SSE/SST, SST quanh trung bình thực tế CỦA CHÍNH DI TÍCH đó (không gộp 4 di tích)
                      "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                      "MASE": e.mean() / SCALE[g.name[3]]})


ok = FC[~FC.abnormal & FC.yhat.notna()].rename(columns={"horizon": "step"})   # step = bước k = 1…30
COLS = ["MAE", "MSE", "RMSE", "MAPE", "sMAPE", "R2", "MASE"]



def pooled(g):
    """R² và RMSE GỘP 4 di tích (cách bài DEFI 2026): một cột chung, ȳ = trung bình chung."""
    y, p = g.actual.to_numpy(), g.yhat.to_numpy()
    sse = ((y - p) ** 2).sum()
    return pd.Series({"R2_gop": 1 - sse / ((y - y.mean()) ** 2).sum(), "RMSE_gop": np.sqrt(sse / len(y))})


GK = ["split", "model", "exog", "horizon"]
# chỉ số theo từng bước k (ngày thứ k) – trung bình 4 di tích + R²/RMSE gộp
_st = ok.rename(columns={"step": "horizon"})
STEP = (_st.groupby(KEYS).apply(metrics).reset_index().groupby(GK)[COLS].mean()
        .join(_st.groupby(GK)[["actual", "yhat"]].apply(pooled)).reset_index().rename(columns={"horizon": "step"}))
STEP.to_csv(OUT / "metrics_by_step.csv", index=False, encoding="utf-8-sig")

# chân trời h = gộp các bước 1…h
WIN = pd.concat([ok[ok.step <= h].assign(horizon=h) for h in HORIZONS], ignore_index=True)
MET = WIN.groupby(KEYS).apply(metrics).reset_index().rename(columns={"unique_id": "destination"})
MET.to_csv(OUT / "metrics_by_site.csv", index=False, encoding="utf-8-sig")
AVG = MET.groupby(GK)[COLS].mean().join(WIN.groupby(GK)[["actual", "yhat"]].apply(pooled)).reset_index()
AVG.to_csv(OUT / "metrics_mean_4_sites.csv", index=False, encoding="utf-8-sig")

# %% [markdown]
# ## Cell 12. Thực nghiệm 1 – so sánh mọi mô hình trên dữ liệu gốc
# Mọi mô hình chỉ dùng chuỗi số vé (không biến ngoại sinh). Mô hình tốt nhất được chọn theo **validation**.

# %%
G = AVG[AVG.exog == "goc"]
for sp in [s for s in ("validation", "test") if s in set(G.split)]:
    t = G[G.split == sp].pivot(index="model", columns="horizon", values="sMAPE").round(2).sort_values(HORIZONS[-1])
    t.to_csv(OUT / f"tn1_smape_{sp}.csv", encoding="utf-8-sig")
    print(f"\nThực nghiệm 1 – sMAPE (%) trung bình 4 di tích – {sp}")
    print(t.to_string())
    # đủ 7 chỉ số (GVHD yêu cầu), hàng = mô hình × chân trời
    a = G[G.split == sp].set_index(["model", "horizon"])[COLS].round(4)
    a.to_csv(OUT / f"tn1_all_metrics_{sp}.csv", encoding="utf-8-sig")

# %% [markdown]
# ## Cell 13. Thực nghiệm 2 – tác động của biến ngoại sinh
# Với mỗi mô hình nhận được biến ngoại sinh: sMAPE ở 4 cấu hình, mức thay đổi so với dữ liệu gốc,
# và kiểm định Diebold–Mariano (16 trường hợp = 4 di tích × 4 chân trời, p < 0,05) so với cấu hình gốc.

# %%
from core.metrics import dm_test  # noqa: E402

E2 = AVG[AVG.model.isin(set(AVG[AVG.exog != "goc"].model))]   # chỉ các mô hình nhận được biến ngoại sinh
for sp in [s for s in ("validation", "test") if s in set(E2.split)]:
    t = (E2[E2.split == sp].pivot_table(index=["model", "horizon"], columns="exog", values="sMAPE")
         .reindex(columns=[e for e in EXOG_SETS if e in set(E2.exog)]).round(2))
    t.to_csv(OUT / f"tn2_smape_{sp}.csv", encoding="utf-8-sig")
    print(f"\nThực nghiệm 2 – sMAPE (%) – {sp}")
    print(t.to_string())

def window_loss(g, h):
    """Sai số tuyệt đối trung bình các bước 1…h của mỗi ngày gốc t (chỉ những t có đủ h ngày trong tập chấm)."""
    x = g[g.step <= h].assign(e=lambda d: (d.actual - d.yhat).abs())
    agg = x.groupby("cutoff").e.agg(["mean", "size"])
    return agg.loc[agg["size"] == h, "mean"]


def dm_window(g1, g2, h):
    """DM cho chân trời h: so chuỗi sai số trung bình 1…h theo ngày gốc. Truyền y = 0 và 'dự báo' = sai số
    trung bình vào dm_test, vì |0 − a| = a ⇒ dm_test tính đúng hiệu sai số d_t = L1_t − L2_t (độ trễ h)."""
    a, b = window_loss(g1, h), window_loss(g2, h)
    a, b = a.align(b, join="inner")
    return dm_test(np.zeros(len(a)), a.values, b.values, h)


rows = []
T = ok[ok.split == "test"]
for (m, ex), g in T[T.exog != "goc"].groupby(["model", "exog"]):
    base = T[(T.model == m) & (T.exog == "goc")]
    w = l = 0
    for s in SITES:
        for h in HORIZONS:
            st, p = dm_window(g[g.unique_id == s], base[base.unique_id == s], h)
            w += int(st < 0 and p < .05)
            l += int(st > 0 and p < .05)
    rows.append((m, ex, w, l))
DMX = pd.DataFrame(rows, columns=["model", "exog", "thang_goc", "thua_goc"])
DMX.to_csv(OUT / "tn2_dm_vs_goc_test.csv", index=False, encoding="utf-8-sig")
print("\nThực nghiệm 2 – số trường hợp thắng/thua cấu hình gốc có ý nghĩa (test, trên 16)")
print(DMX.pivot(index="model", columns="exog", values=["thang_goc", "thua_goc"]).to_string())

# %% [markdown]
# ## Cell 14. Biểu đồ
# 1. Thực nghiệm 1: sMAPE test theo chân trời cho mọi mô hình (dữ liệu gốc).
# 2. Thực nghiệm 2: sMAPE test theo 4 cấu hình biến ngoại sinh, mỗi chân trời 1 ô.
# 3. sMAPE test theo từng ngày k = 1…30 (dữ liệu gốc, và 4 cấu hình của mô hình tốt nhất).
# 4. Thực tế và dự báo trên test cho cấu hình **tốt nhất trên validation** (chọn theo validation, không nhìn test).

# %%
if "test" not in set(G.split):                    # chạy riêng pha validation (vd. từng phần trên GPU): biểu đồ cần test
    print("Chỉ có validation → bỏ qua biểu đồ (vẽ khi gộp cả test).")
    raise SystemExit(0)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

t = G[G.split == "test"].pivot(index="model", columns="horizon", values="sMAPE").sort_values(HORIZONS[-1])
fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
w = 0.2
for j, k in enumerate(HORIZONS):
    ax.bar(np.arange(len(t)) + (j - 1.5) * w, t[k], width=w, color=PALETTE[j], edgecolor="white", label=f"h = {k}")
ax.set_xticks(np.arange(len(t)), t.index, rotation=30, ha="right")
ax.set_ylabel("sMAPE (%) – thấp hơn là tốt hơn")
ax.set_title("Thực nghiệm 1: sMAPE trên test, dữ liệu gốc, trung bình 4 di tích", loc="left")
ax.grid(axis="y", color="#e6e6e6")
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=4)
fig.tight_layout()
fig.savefig(OUT / "tn1_smape_test.png")
plt.show()

E2t = E2[E2.split == "test"]
ms = [m for m in E2t.sort_values("sMAPE").model.unique()]
exs = [e for e in EXOG_SETS if e in set(E2t.exog)]
fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=150)
bw = 0.8 / max(len(exs), 1)   # max: tránh chia 0 khi chỉ chạy cấu hình gốc
for ax, k in zip(axes.flat, HORIZONS):
    for j, e in enumerate(exs):
        v = E2t[(E2t.horizon == k) & (E2t.exog == e)].set_index("model").sMAPE.reindex(ms)
        ax.bar(np.arange(len(ms)) + (j - (len(exs) - 1) / 2) * bw, v, width=bw, color=PALETTE[j],
               edgecolor="white", label=EXOG_NAME[e])
    ax.set_xticks(np.arange(len(ms)), ms, rotation=30, ha="right", fontsize=8)
    ax.set_title(f"Chân trời {k} ngày", loc="left")
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
axes[0, 0].set_ylabel("sMAPE (%)")
axes[1, 0].set_ylabel("sMAPE (%)")
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, ncol=len(exs), frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.955))
fig.suptitle("Thực nghiệm 2: sMAPE trên test theo cấu hình biến ngoại sinh", x=0.01, ha="left", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(OUT / "tn2_smape_test.png")
plt.show()

# sMAPE theo từng bước k: sai số tăng dần khi dự báo xa hơn
St = STEP[STEP.split == "test"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)
g0 = St[St.exog == "goc"]
order = g0[g0.step == H].sort_values("sMAPE").model.tolist()
for j, m in enumerate(order):
    v = g0[g0.model == m].sort_values("step")
    axes[0].plot(v.step, v.sMAPE, lw=2 if j < 2 else 1.2, color=PALETTE[j % len(PALETTE)] if m != "SeasonalNaive7"
                 else "#9c9c9c", ls="--" if m == "SeasonalNaive7" else "-", label=m)
axes[0].set_title("Thực nghiệm 1 – dữ liệu gốc", loc="left")
axes[0].legend(frameon=False, fontsize=7, ncol=2)
bm = order[0] if order[0] != "SeasonalNaive7" else order[1]
for j, e in enumerate([e for e in EXOG_SETS if e in set(St[St.model == bm].exog)]):
    v = St[(St.model == bm) & (St.exog == e)].sort_values("step")
    axes[1].plot(v.step, v.sMAPE, lw=1.8, color=PALETTE[j], label=EXOG_NAME[e])
axes[1].set_title(f"Thực nghiệm 2 – {bm} theo cấu hình", loc="left")
axes[1].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.set_xlabel("Ngày thứ k sau ngày gốc")
    ax.grid(color="#e6e6e6")
    ax.set_axisbelow(True)
axes[0].set_ylabel("sMAPE (%) trên test")
fig.tight_layout()
fig.savefig(OUT / "smape_by_step_test.png")
plt.show()

val = AVG[(AVG.split == "validation") & (AVG.model != "SeasonalNaive7")]
BEST = val.loc[val.groupby("horizon").sMAPE.idxmin()].set_index("horizon")[["model", "exog"]]
print("Cấu hình tốt nhất trên validation:\n", BEST.to_string())

for k in HORIZONS:
    if k not in BEST.index:
        continue
    bm, be = BEST.loc[k, "model"], BEST.loc[k, "exog"]
    fig, axes = plt.subplots(len(SITES), 1, figsize=(10, 2.3 * len(SITES)), dpi=130, sharex=True)
    for ax, s in zip(axes, SITES):
        g = FC[(FC.split == "test") & (FC.unique_id == s) & (FC.horizon == k)]
        a = g[g.model == "SeasonalNaive7"].sort_values("ds")
        b = g[(g.model == bm) & (g.exog == be)].sort_values("ds")
        ax.plot(a.ds, a.actual, color="#191919", lw=1.4, label="Thực tế")
        ax.plot(a.ds, a.yhat, color="#9c9c9c", lw=1.0, label="Seasonal Naive-7")
        ax.plot(b.ds, b.yhat, color=PALETTE[0], lw=1.3, label=f"{bm} [{EXOG_NAME[be]}]")
        ax.set_title(s, loc="left", fontsize=9)
        ax.grid(axis="y", color="#e6e6e6")
    axes[0].legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.45))
    fig.suptitle(f"Test – dự báo trước {k} ngày (ngày thứ {k}); mô hình chọn theo chân trời {k} ngày", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / f"actual_vs_forecast_h{k}.png")
    plt.show()

# %% [markdown]
# ## Cell 15. Tải kết quả về máy (Colab)

# %%
print("Các file kết quả:", sorted(p.name for p in OUT.iterdir()))
# COLAB: !cd /content/dubaoHue/results && zip -qr /content/sota_results.zip sota
# COLAB: from google.colab import files; files.download("/content/sota_results.zip")
