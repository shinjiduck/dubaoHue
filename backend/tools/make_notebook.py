"""Sinh notebook trình bày / chạy Colab từ code chính trong core/.

Notebook KHÔNG phải nơi sửa code: sửa trong backend/core rồi chạy lại script này để notebook cập nhật theo.
Chạy (trong thư mục backend):
    python -m tools.make_notebook            # chỉ sinh notebook
    python -m tools.make_notebook --execute  # sinh và chạy sẵn để bảng, biểu đồ hiện khi mở
"""
import argparse
import re
from pathlib import Path

import nbformat as nbf

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
OUT = ROOT / "notebooks" / "KLCK_dubaoHue.ipynb"
REPO = "shinjiduck/dubaoHue"

RELATIVE_IMPORT = re.compile(r"^from \.+[\w.]* import .*$|^from __future__ import .*$", re.M)

# (file trong core/, tiêu đề, giải thích) theo thứ tự phụ thuộc
MODULES = [
    ("calendar_vn.py", "3.1. Biến lịch", """
Tất cả biến lịch đều **biết trước**, nên dùng được cho cả ngày tương lai: thứ, tháng, ngày lễ cố định,
Giỗ Tổ, cửa sổ quanh Tết, và 4 cờ mở rộng theo góp ý GVHD (dư âm sau Tết, cuối năm, sau Quốc khánh, đầu tháng 6).
Thứ và tháng được mã hóa thêm bằng sin/cos để mô hình hiểu Chủ nhật nằm sát thứ Hai, tháng 12 sát tháng 1."""),
    ("events.py", "3.2. Biến sự kiện (`events.csv`)", """
Điểm mấu chốt để **không rò rỉ dữ liệu tương lai**:
- Sự kiện **biết trước** (nghỉ lễ, miễn phí vé, festival) đã được công bố, nên tra theo **ngày cần dự báo**.
- Sự kiện **không biết trước** (bão lũ, đóng cửa) chỉ được tra theo **ngày gốc t**, tức ngày đứng ra dự báo.
- `post_disaster` được suy ra từ chính số khách, nên **không bao giờ** làm biến đầu vào."""),
    ("weather.py", "3.3. Biến thời tiết", """
Thời tiết **thực tế** của ngày cần dự báo không thể biết trước, nên luôn dùng thời tiết **tại ngày gốc t**
(dịch lùi h ngày), giống cách dùng số khách quá khứ."""),
    ("data.py", "3.4. Đọc, kiểm tra dữ liệu và đánh dấu ngày bất thường", """
- Kiểm tra trùng ngày, giá trị âm, thiếu ngày, nội địa + quốc tế khác tổng.
- Bỏ 01–09/11/2022 (đầu chuỗi các lăng bằng 0), nên tập train còn 966 ngày, trùng với nghiên cứu gốc.
- **Ngày bất thường** = 0 khách, hoặc dưới 15% trung vị 28 ngày **trước đó** (chỉ nhìn quá khứ).
  Những ngày này không dùng làm mục tiêu huấn luyện và không tính vào chỉ số validation.
- `Panel` là bảng rộng: mỗi hàng là một ngày, mỗi cột là một di tích."""),
    ("features.py", "3.5. Ma trận đặc trưng trễ", """
Dự báo **trực tiếp**: với mỗi horizon h có một mô hình riêng. Để dự báo ngày s, mọi đặc trưng chỉ dùng
dữ liệu đến ngày s − h, vì thế **lag luôn ≥ h** (ví dụ h = 30 thì không dùng lag 21, 28).
Số khách được biến đổi `log1p` để giảm ảnh hưởng của các ngày đỉnh."""),
    ("metrics.py", "3.6. Chỉ số đánh giá và kiểm định Diebold–Mariano", """
- **sMAPE** (chỉ số xếp hạng chính): sai trung bình bao nhiêu %.
- **MAE**: sai trung bình bao nhiêu khách. **RMSE**: phạt nặng các lần sai lớn.
- **R²**: âm nghĩa là kém hơn cả việc đoán bằng số trung bình. **DA**: % ngày đoán đúng chiều tăng/giảm.
- **Diebold–Mariano**: hai mô hình chênh nhau có phải do ngẫu nhiên không. Thống kê âm nghĩa là mô hình thứ nhất tốt hơn."""),
    ("models/base.py", "3.7. Giao diện chung của mọi mô hình", """
Mọi mô hình đều có `fit(panel, h, train_end)` và `predict(panel, dates)`. Nhờ vậy thêm mô hình mới chỉ cần
viết một lớp, phần chạy thí nghiệm và phần web không phải sửa."""),
    ("models/baseline.py", "3.8. Mốc so sánh: Naive và Seasonal Naive-7", """
- **Naive**: ngày cần dự báo = ngày gốc.
- **Seasonal Naive-7**: = cùng thứ gần nhất đã biết (trễ là bội số của 7, không nhỏ hơn h)."""),
    ("models/statistical.py", "3.9. Mô hình thống kê: ETS và SARIMAX", """
Mỗi di tích một mô hình, học trên `log1p`. Tham số học một lần trên tập huấn luyện rồi **giữ cố định**;
khi đi qua tập chấm, bộ lọc Kalman chỉ cập nhật trạng thái tới ngày gốc t (hàm `h_step`).
- **ETS**: xu hướng tắt dần + mùa vụ tuần. Không nhận biến ngoài.
- **SARIMAX**: ARIMA + mùa vụ tuần + biến ngoài (ngày lễ; ở B2 thêm sự kiện, thời tiết). Bậc (p, q) chọn theo AIC."""),
    ("models/ml.py", "3.10. Học máy: Ridge, Random Forest, XGBoost", """
Một mô hình **chung cho 4 di tích** (có biến đánh dấu di tích), học trên ma trận trễ ở mục 3.5.
- **Ridge**: hồi quy tuyến tính có phạt, làm mốc tuyến tính.
- **Random Forest**: trung bình nhiều cây quyết định.
- **XGBoost**: các cây học nối tiếp, cây sau sửa lỗi cây trước."""),
    ("models/gru.py", "3.11. Học sâu: GRU", """
Mạng hồi quy GRU chung 4 di tích. Đầu vào: chuỗi 28 ngày tới ngày gốc (số khách chuẩn hóa + lịch, ở B2 thêm
thời tiết và sự kiện không biết trước) cùng thông tin của ngày cần dự báo (lịch, sự kiện biết trước, mã di tích).
Số epoch chọn bằng 120 ngày cuối của **chính tập huấn luyện**, sau đó học lại trên toàn bộ. Trung bình 3 seed."""),
    ("models/__init__.py", "3.12. Danh mục mô hình", "Bảng tra tên → lớp mô hình."),
]


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def module_source(rel):
    src = (BACKEND / "core" / rel).read_text(encoding="utf-8")
    src = RELATIVE_IMPORT.sub("", src)
    return re.sub(r"\n{3,}", "\n\n", src).strip()


def build():
    colab = f"https://colab.research.google.com/github/{REPO}/blob/main/notebooks/KLCK_dubaoHue.ipynb"
    cells = [
        md(f"""
# Dự báo lượng khách di tích Huế theo ngày

**Khóa luận cuối khóa – Nguyễn Hoàng Thảo** · GVHD: thầy Trần Thái Hòa

Dự báo số vé bán theo ngày cho **Đại Nội, lăng Tự Đức, lăng Minh Mạng, lăng Khải Định**, mốc 1, 7, 14, 30 ngày,
so sánh 8 mô hình qua các bước thí nghiệm:

| Bước | Nội dung |
|---|---|
| **B1 – Nền** | Số khách quá khứ + lịch cơ bản |
| **B2** | + lịch mở rộng, + sự kiện (`events.csv`), + thời tiết; thêm từng nhóm để biết nhóm nào giúp, nhóm nào gây nhiễu |

**Mục lục:** 1. Cài đặt · 2. Khám phá dữ liệu · 3. Code lõi · 4. Hàm chạy thí nghiệm · 5. Chạy thử nhanh ·
6. Kết quả đầy đủ B1, B2 · 7. Chạy lại toàn bộ · 8. Ghi chú và hạn chế

**Mở trên Colab:** [{colab}]({colab}) (hoặc mở file này từ Google Drive bằng Colab).
Bản này đã chạy sẵn nên chỉ cần đọc. Muốn chạy lại: *Runtime → Run all* (khoảng 3–5 phút cho phần chạy thử nhanh).

> Notebook được sinh tự động từ code chính (`backend/core/`) bằng `backend/tools/make_notebook.py`.
> Code đầy đủ kèm 52 test chống rò rỉ dữ liệu: https://github.com/{REPO}
"""),
        md("## 1. Cài đặt và tải dữ liệu"),
        code("""
# Cấu hình chạy
CHAY_THU_NHANH = True   # mục 5: chạy thử 4 mô hình, mốc 1 và 7 ngày, B1 so với B2 (khoảng 3–5 phút)
CHAY_DAY_DU = False     # mục 7: chạy lại toàn bộ 8 mô hình × 4 mốc × 5 biến thể (nhiều giờ trên Colab)
"""),
        code(f"""
import importlib.util, subprocess, sys
from pathlib import Path

# Colab có sẵn hầu hết thư viện; cài thêm nếu thiếu
for pkg in ("statsmodels", "xgboost", "torch", "sklearn"):
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "scikit-learn" if pkg == "sklearn" else pkg], check=True)

def tim_thu_muc_du_an():
    \"\"\"Tìm thư mục dự án (có data/, results/, events.csv). Không có thì tải về từ GitHub.

    Nếu repo GitHub chuyển sang riêng tư: tải thư mục dự án lên Google Drive rồi chạy
        from google.colab import drive; drive.mount('/content/drive')
    và sửa đường dẫn dưới đây thành thư mục đó.
    \"\"\"
    for c in (Path("."), Path(".."), Path("dubaoHue"), Path("/content/drive/MyDrive/dubaoHue")):
        if (c / "data" / "hue_dai_noi_daily_visitors_clean.csv").exists():
            return c.resolve()
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/{REPO}"], check=True)
    return Path("dubaoHue").resolve()

ROOT = tim_thu_muc_du_an()
DATA, RESULTS = ROOT / "data", ROOT / "results"
print("Thư mục dự án:", ROOT)
"""),
        code("""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 30)
plt.rcParams.update({"figure.figsize": (12, 4), "axes.grid": True, "grid.alpha": 0.3})
DI_TICH = ["Đại Nội", "Tự Đức", "Minh Mạng", "Khải Định"]
"""),
    ]

    # 3. Code lõi (đặt trước phần khám phá để có hàm đọc dữ liệu)
    core_cells = [md("""
## 3. Code lõi

Phần này là **toàn bộ code tính toán** của dự án, gom từ các file trong `backend/core/`.
Mỗi mục là một file, kèm giải thích ngắn.""")]
    for rel, title, note in MODULES:
        core_cells.append(md(f"### {title}\n*File gốc: `backend/core/{rel}`*\n{note}"))
        core_cells.append(code(module_source(rel)))

    explore = [
        md("""
## 2. Khám phá dữ liệu

4 di tích × 1.393 ngày (01/11/2022–24/08/2026), chia sẵn train 975 / validation 208 / test 210 ngày.
*(Các hàm đọc dữ liệu nằm ở mục 3, được chạy trước phần này.)*"""),
        code("""
df = read_files(sorted(DATA.glob("hue_*_daily_visitors_clean.csv")))
loi, canh_bao = validate(df)
print("Lỗi:", loi or "không có", "| Cảnh báo:", canh_bao or "không có")
panel = load_hue(DATA)
print("Sau khi bỏ 01–09/11/2022:", {s: len(panel.dates(s)) for s in ("train", "validation", "test")})
df.groupby("destination").visitors.agg(so_ngay="size", trung_binh="mean", lon_nhat="max",
                                        ngay_0_khach=lambda s: (s == 0).sum()).round(0)
"""),
        code("""
fig, ax = plt.subplots(figsize=(13, 4.5))
panel.y.rolling(7).mean().plot(ax=ax, lw=1)
for s, c in (("validation", "tab:orange"), ("test", "tab:green")):
    d = panel.dates(s); ax.axvspan(d[0], d[-1], color=c, alpha=0.08, label=s)
ax.set_title("Số vé bán (trung bình trượt 7 ngày); vùng tô: validation và test"); ax.set_ylabel("lượt/ngày")
ax.legend(ncol=6); plt.show()
"""),
        code("""
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
thu = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]
(panel.y.groupby(panel.y.index.dayofweek).mean().set_axis(thu)).plot(ax=axs[0], marker="o", title="Trung bình theo thứ")
panel.y.groupby(panel.y.index.month).mean().plot(ax=axs[1], marker="o", title="Trung bình theo tháng")
plt.tight_layout(); plt.show()
"""),
        md("""
**Phát hiện quan trọng: `visitors` là số vé bán, không phải số khách thực tế.** Ngày miễn phí vé, khách nội địa
vào cửa không mua vé nên gần như không được đếm, còn khách quốc tế vẫn bình thường:"""),
        code("""
ev = load_events(ROOT / "events.csv")
mien_phi = ev[ev.event_type == "free_entry"]
ngay = sorted({d for s, e in zip(mien_phi.date_start, mien_phi.date_end) for d in pd.date_range(s, e)})
dn = df[df.destination == "Đại Nội"].set_index("date")
dn.loc[dn.index.intersection(ngay), ["domestic_visitors", "international_visitors", "visitors"]]
"""),
    ]

    runner = [
        md("""
## 4. Hàm chạy thí nghiệm

Giao thức (giống hệt ở mọi bước):
- Với mỗi horizon h, mô hình chỉ học những ngày mục tiêu ≤ (ngày đầu tập chấm − h).
- Chấm **validation**: học trên train. Chấm **test**: học lại trên train + validation.
- Chỉ số tính trên thang số khách gốc; ngày bất thường không tính vào chỉ số."""),
        code("""
def chay_thi_nghiem(panel, models, horizons, in_tien_do=True):
    rows, preds = [], []
    for name in models:
        for h in horizons:
            model = REGISTRY[name]()
            for split in ("validation", "test"):
                dates = panel.dates(split)
                model.fit(panel, h, dates[0] - pd.Timedelta(days=h))
                p = model.predict(panel, dates)
                for dest in panel.destinations:
                    d = dates[~panel.abnormal.loc[dates, dest].to_numpy()]
                    y, o = panel.y.loc[d, dest], panel.y[dest].reindex(d - pd.Timedelta(days=h))
                    rows.append(dict(destination=dest, model=name, horizon=h, split=split, **scores(y, p.loc[d, dest], o)))
                    preds.append(pd.DataFrame(dict(date=dates, destination=dest, model=name, horizon=h, split=split,
                                                   actual=panel.y.loc[dates, dest].to_numpy(), predicted=p[dest].to_numpy())))
            if in_tien_do:
                r = pd.DataFrame(rows).query("model == @name and horizon == @h").groupby("split").sMAPE.mean()
                print(f"{name:15s} h={h:2d}  sMAPE validation {r['validation']:.2f}  test {r['test']:.2f}")
    return pd.DataFrame(rows), pd.concat(preds)


def bang_smape(metrics, split="test"):
    \"\"\"sMAPE trung bình 4 di tích: hàng = mô hình, cột = horizon.\"\"\"
    return metrics[metrics.split == split].groupby(["model", "horizon"]).sMAPE.mean().unstack().round(2)
"""),
    ]

    quick = [
        md("""
## 5. Chạy thử nhanh: B1 so với B2 (+ lịch + sự kiện)

Chạy 4 mô hình nhanh ở mốc 1 và 7 ngày, trên cùng dữ liệu và cùng cách chia, chỉ khác biến đầu vào.
(Lịch mở rộng nằm sẵn trong `calendar_vn`, nên ở đây B1 cũng đã có lịch mở rộng. Kết quả đầy đủ tách riêng
từng nhóm ở mục 6.)"""),
        code("""
if CHAY_THU_NHANH:
    MO_HINH, MOC = ["Naive", "SeasonalNaive7", "RandomForest", "XGBoost"], [1, 7]
    panel_b1 = load_hue(DATA)
    panel_b2 = load_hue(DATA, events_csv=ROOT / "events.csv")
    print("— Không có sự kiện —"); m1, f1 = chay_thi_nghiem(panel_b1, MO_HINH, MOC)
    print("— Có sự kiện —");       m2, f2 = chay_thi_nghiem(panel_b2, MO_HINH, MOC)
    so_sanh = pd.concat({"Không sự kiện": bang_smape(m1), "Có sự kiện": bang_smape(m2)}, axis=1)
    display(so_sanh)
"""),
    ]

    full = [
        md("""
## 6. Kết quả đầy đủ (đọc từ `results/`)

Kết quả của các lần chạy đầy đủ: 8 mô hình × 4 di tích × 4 mốc, trên cả validation và test.

### 6.1. B1 – Nền (sMAPE % trên test, trung bình 4 di tích)"""),
        code("""
B1 = pd.read_csv(RESULTS / "B1_metrics.csv")
thu_tu = ["Naive", "SeasonalNaive7", "ETS", "SARIMAX", "Ridge", "RandomForest", "XGBoost", "GRU"]
bang = bang_smape(B1).loc[thu_tu]
display(bang.style.highlight_min(axis=0, color="#c6efce").format("{:.2f}"))
print("Mô hình tốt nhất trên VALIDATION (dùng để chọn):", bang_smape(B1, "validation").idxmin().to_dict())
"""),
        code("""
ax = bang.T.plot(marker="o", figsize=(9, 4.5), title="B1: sMAPE theo mốc dự báo (test)")
ax.set_xlabel("horizon (ngày)"); ax.set_ylabel("sMAPE %"); ax.legend(ncol=2, fontsize=8); plt.show()
"""),
        md("""
**Đọc kết quả B1:**
- Mốc 1 ngày: các mô hình tốt đạt khoảng 12%, thấp hơn Naive khoảng 27%.
- Mốc dài: XGBoost, GRU (có biến lịch của ngày cần dự báo) giữ được khoảng 17–21%; ETS, SARIMAX (chỉ có chu kỳ tuần) lên 30–33%.
- GRU tốt nhất trên validation ở cả 4 mốc nên là mô hình được chọn; trên test XGBoost nhỉnh hơn ở 3 mốc, chênh lệch nhỏ.

### 6.2. Sai số dồn vào những ngày nào (B1, mốc 1 ngày)"""),
        code("""
F1 = pd.read_csv(RESULTS / "B1_forecast.csv", parse_dates=["date"]).query("split == 'test'")
def ngay_loai(t):
    r = ev[ev.event_type == t]
    return {d for s, e in zip(r.date_start, r.date_end) for d in pd.date_range(s, e)}
F1["nhom"] = np.where(F1.date.isin(ngay_loai("free_entry")), "miễn phí vé",
             np.where(F1.date.isin(ngay_loai("holiday_break")), "nghỉ lễ, Tết", "ngày thường"))
F1["sMAPE"] = 200 * (F1.predicted - F1.actual).abs() / (F1.actual + F1.predicted)
g = F1[(F1.horizon == 1) & F1.model.isin(["Naive", "SARIMAX", "XGBoost", "GRU"])]
display(g.groupby(["nhom", "model"]).sMAPE.mean().unstack().round(1)
        .assign(so_ngay=g.groupby("nhom").date.nunique()))
"""),
        md("""
Chỉ 18 ngày đặc biệt (khoảng 9% số ngày test) nhưng sai số gấp 2–4 lần ngày thường, chiếm khoảng 1/4 tổng sai số.
Đây là động lực cho B2.

### 6.3. B2 – Thêm từng nhóm biến (ablation)

Theo góp ý GVHD, mỗi biến thể chỉ thêm một nhóm so với B1, để biết nhóm nào giúp và nhóm nào gây nhiễu."""),
        code("""
AB = pd.read_csv(RESULTS / "B2_ablation_smape.csv")
cot = [c for c in AB.columns if c not in ("model", "horizon")]
for h in (1, 7, 14, 30):
    t = AB[AB.horizon == h].set_index("model")[cot].loc[thu_tu]
    print(f"Mốc {h} ngày (sMAPE % test, trung bình 4 di tích)")
    display(t.style.highlight_min(axis=1, color="#c6efce").format("{:.2f}"))
"""),
        code("""
# Mức thay đổi so với B1 (âm = tốt hơn), trung bình 4 mốc
delta = AB.set_index(["model", "horizon"])[cot].sub(AB.set_index(["model", "horizon"])["nền"], axis=0)
tb = delta.groupby("model").mean().loc[thu_tu].drop(columns="nền")
ax = tb.plot.barh(figsize=(10, 5), title="Thay đổi sMAPE so với B1 (điểm %, trung bình 4 mốc; âm = tốt hơn)")
ax.axvline(0, color="k", lw=0.8); plt.show()
"""),
        code("""
print("Số ca (4 di tích × 4 mốc = 16) tốt hơn / kém hơn B1 có ý nghĩa thống kê (DM, p < 0,05):")
display(pd.read_csv(RESULTS / "B2_ablation_dm.csv", header=[0, 1], index_col=0))
"""),
        md("""
### 6.4. Ví dụ: dự báo quanh dịp 30/4 và Tết 2026 ở Đại Nội (mốc 7 ngày)"""),
        code("""
def ve(tag, model, h, tu, den, ax, nhan):
    f = pd.read_csv(RESULTS / f"{tag}_forecast.csv", parse_dates=["date"])
    f = f[(f.model == model) & (f.horizon == h) & (f.split == "test") & (f.destination == "Đại Nội")]
    f = f.set_index("date").loc[tu:den]
    ax.plot(f.index, f.predicted, marker=".", label=f"{nhan}")
    return f.actual

for tu, den in (("2026-02-08", "2026-03-05"), ("2026-04-15", "2026-05-10")):
    fig, ax = plt.subplots(figsize=(12, 3.8))
    thuc = ve("B1", "XGBoost", 7, tu, den, ax, "XGBoost B1")
    ve("B2_evt", "XGBoost", 7, tu, den, ax, "XGBoost B2 (+lịch+sự kiện)")
    ax.plot(thuc.index, thuc, color="k", lw=2, label="thực tế")
    ax.set_title(f"Đại Nội, dự báo trước 7 ngày: {tu} → {den}"); ax.legend(); plt.show()
"""),
    ]

    rerun = [
        md("""
## 7. Chạy lại toàn bộ (mặc định tắt)

Đặt `CHAY_DAY_DU = True` ở mục 1 rồi chạy lại. Rất lâu (GRU, SARIMAX × 4 mốc × 5 biến thể). Trên máy cá nhân
nên dùng các script trong `backend/experiments/` (có chạy song song)."""),
        code("""
if CHAY_DAY_DU:
    # thời tiết và sự kiện không biết trước đã chuyển sang _luu_tru/ (không còn trong CSDL chính)
    SK = [ROOT / "events.csv", ROOT / "_luu_tru" / "events_khong_dung.csv"]
    TT = ROOT / "_luu_tru" / "weather_hue_daily.csv"
    bien_the = {"B1": {}, "B2_cal": {}, "B2_evt": {"events_csv": SK}, "B2_wth": {"weather_csv": TT},
                "B2": {"events_csv": SK, "weather_csv": TT}}
    ket_qua = {}
    for tag, kw in bien_the.items():
        print("=====", tag)
        ket_qua[tag], _ = chay_thi_nghiem(load_hue(DATA, **kw), list(REGISTRY), [1, 7, 14, 30])
    display(pd.concat({t: bang_smape(m) for t, m in ket_qua.items()}, axis=1))
"""),
        md("""
## 8. Ghi chú và hạn chế

- **Biến mục tiêu là số vé bán**, không phải số khách thực tế (xem mục 2).
- Siêu tham số đang để mặc định; tối ưu bằng GA/PSO so với Optuna là bước B4.
- Mới có 8/14 mô hình trong danh mục; chưa có phân rã MSTL/VMD/CEEMDAN (bước B3).
- Kiểm định DM bỏ qua những cặp dự báo lệch nhau không quá 1 khách ở mọi ngày (coi là trùng nhau). Vì vậy ETS,
  Naive, Seasonal Naive-7 (không nhận biến ngoài) không xuất hiện trong bảng thắng/thua ở 6.3.
- B1 chạy trên laptop, B2 chạy trên PC; sai số làm tròn giữa hai máy rất nhỏ so với mức thay đổi của B2,
  nhưng bản cuối cùng nên chạy lại cả B1 và B2 trên cùng một máy.
- Mục 5 là bản rút gọn để minh họa; con số chính thức lấy ở mục 6."""),
    ]

    nb = nbf.v4.new_notebook()
    nb.cells = cells + core_cells + explore + runner + quick + full + rerun
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}}
    return nb


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--execute", action="store_true")
    x = a.parse_args()
    nb = build()
    OUT.parent.mkdir(exist_ok=True)
    if x.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=3600, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT.parent)}}).execute()
    nbf.write(nb, OUT)
    print("Đã ghi", OUT, f"({len(nb.cells)} ô)")


if __name__ == "__main__":
    main()
