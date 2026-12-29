"""BÀI 1 – PSO CHO RNN: bảng + hình TIẾNG ANH (GVHD 25/12/2026).
GRU và LSTM, trước (mặc định) và sau khi tối ưu siêu tham số bằng PSO; chọn mô hình tốt nhất theo điểm 4 fold.

KHÔNG chạy lại mô hình: mọi số liệu đọc từ kết quả đã có (60 lần học, 4 fold, chấm test 5 seed):
  results/{gru,lstm}_eval/_parts/<MÔ HÌNH>_{macdinh,toiuu}_{validation,test}/forecasts.csv.gz   (dự báo)
  results/pso_{gru,lstm}/*_trials.csv, *_best.json                                                (lịch sử PSO)
  results/ba_buoc/  (thí nghiệm từng bước: chỉ chuỗi khách → + lịch → + sự kiện, đều tham số mặc định)
Quy ước chỉ số:
  - chân trời h = gộp mọi dự báo của các ngày 1…h; bỏ ngày bất thường;
  - MAE, MSE, RMSE, MAPE, sMAPE tính riêng từng di tích rồi trung bình 4 di tích;
  - R² = R² GỘP 4 di tích (ghi nhãn "R²"); bảng từng di tích dùng R² của chính di tích đó;
  - mô hình "tốt nhất" chọn theo điểm 4 fold (không nhìn test);
  - DM: sai số tuyệt đối trung bình các ngày 1…h theo ngày gốc, Newey–West + hiệu chỉnh HLN, mức 5%.
Ra: results/bai_bao_pso/paper1_PSO_RNN/ (tables.xlsx, figures/*.png 300 dpi, results_EN.docx)
Chạy: PYTHONUTF8=1 backend/.venv/Scripts/python tools/paper1_pso_rnn.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from core.metrics import dm_test  # noqa: E402

from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

R = ROOT / "results"
OUT = R / "bai_bao_pso"
HS = (1, 7, 14, 30)
METRICS = ["MAE", "MSE", "RMSE", "MAPE", "sMAPE", "R2"]
SITE_EN = {"Đại Nội": "Imperial City", "Tự Đức": "Tu Duc Tomb", "Minh Mạng": "Minh Mang Tomb",
           "Khải Định": "Khai Dinh Tomb"}
SITES = list(SITE_EN)
FOLDS = ["Fold 1: Tet 2025\n(Nov 2024–Feb 2025)", "Fold 2: Apr 30–early summer\n(Mar–Jun 2025)",
         "Fold 3: Summer\n(Jul–Sep 2025)", "Fold 4: Flood–winter\n(Oct 2025–Jan 2026)"]
FOLDS_1L = [f.replace("\n", " ") for f in FOLDS]
# màu: bảng màu phân loại mặc định (đã kiểm định mù màu) – xanh, cam; mặc định = xám trung tính; thực tế = gần đen
C_BLUE, C_ORANGE, C_GRAY, C_INK = "#257de0", "#f47230", "#9a9a9a", "#191919"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6})

# ====================================================================== 1. nạp dữ liệu
TAG = {"default": "macdinh", "PSO": "toiuu"}


def load(model, var, split):
    """Dự báo của một phương án (mô hình × default/PSO) trên một tập; trả (dự báo mô hình, dự báo SN7)."""
    f = pd.read_csv(R / f"{model.lower()}_eval/_parts/{model}_{TAG[var]}_{split}/forecasts.csv.gz",
                    parse_dates=["ds", "cutoff"])
    f = f[(f.split == split) & ~f.abnormal.astype(bool) & f.yhat.notna()]
    return f[f.model == model].copy(), f[f.model == "SeasonalNaive7"].copy()


FC = {}                       # (tên hiển thị, tập) → dự báo
for split in ("validation", "test"):
    for m in ("GRU", "LSTM"):
        for var in ("default", "PSO"):
            fm, sn = load(m, var, split)
            FC[(f"{m} (default)" if var == "default" else f"{m}-{var}", split)] = fm
    FC[("Seasonal Naive-7", split)] = sn
# 4 bước xây dựng mô hình, mỗi bước chỉ đổi MỘT thứ; bước "+ Events" chính là phương án "(default)", "+ PSO" là "-PSO"
STEP = ["Baseline", "+ Calendar", "+ Events", "+ PSO"]
for split in ("validation", "test"):
    for m in ("GRU", "LSTM"):
        f = pd.read_csv(R / f"ba_buoc/_parts/{m}_goc_lich_{split}/forecasts.csv.gz", parse_dates=["ds", "cutoff"])
        f = f[(f.model == m) & (f.split == split) & ~f.abnormal.astype(bool) & f.yhat.notna()]
        FC[(f"{m} Baseline", split)] = f[f.exog == "goc"].copy()
        FC[(f"{m} + Calendar", split)] = f[f.exog == "lich"].copy()
        FC[(f"{m} + Events", split)], FC[(f"{m} + PSO", split)] = FC[(f"{m} (default)", split)], FC[(f"{m}-PSO", split)]
for k, v in FC.items():
    assert len(v) > 20000, (k, len(v))          # mỗi phương án phải đủ 4 di tích × ~200 ngày gốc × 30 bước


def hist(model, algo):
    """Lịch sử tối ưu: các lần học theo thứ tự (điểm 4 fold), bộ tham số mặc định, best.json."""
    d = R / f"{algo.lower()}_{model.lower()}"
    t = pd.read_csv(next(d.glob("*_trials.csv")))
    b = json.loads(next(d.glob("*_best.json")).read_text(encoding="utf-8"))
    t = t[t.state == "COMPLETE"].sort_values("number").reset_index(drop=True)
    default = json.loads(t.user_attrs_params.iloc[0])
    return t, default, b


H = {(m, a): hist(m, a) for m, a in (("GRU", "PSO"), ("LSTM", "PSO"))}
for (m, a), (t, d, b) in H.items():
    assert len(t) == b["evals"] == 60, (m, a, len(t), b["evals"])   # đúng 60 lần học, mọi lần hoàn tất
    assert abs(t.value.min() - b["val_smape_subset"]) < 1e-9


# ====================================================================== 2. chỉ số
def _m(y, p):
    e = np.abs(y - p)
    den = np.abs(y) + np.abs(p)
    mse = np.mean(e ** 2)
    return {"MAE": e.mean(), "MSE": mse, "RMSE": np.sqrt(mse), "MAPE": 100 * np.mean(e[y > 0] / y[y > 0]),
            "sMAPE": 100 * np.mean(np.where(den > 0, 2 * e / np.where(den > 0, den, 1), 0)),
            "R2": 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)}


def metrics(f, h):
    """Chỉ số chân trời h (gộp ngày 1…h): trung bình 4 di tích, R² gộp; kèm bảng từng di tích."""
    g = f[f.horizon <= h]
    site = {s: _m(gs.actual.to_numpy(float), gs.yhat.to_numpy(float)) for s, gs in g.groupby("unique_id")}
    mean = pd.DataFrame(site).T.mean().to_dict()
    mean["R2"] = _m(g.actual.to_numpy(float), g.yhat.to_numpy(float))["R2"]
    return mean, site


def table_of(names, split):
    rows, srows = [], []
    for n in names:
        for h in HS:
            mean, site = metrics(FC[(n, split)], h)
            rows.append({"Model": n, "h": h} | mean)
            for s, d in site.items():
                srows.append({"Model": n, "h": h, "Site": SITE_EN[s]} | d)
    return pd.DataFrame(rows), pd.DataFrame(srows)


def by_step(names, split="test"):
    """sMAPE từng ngày dự báo k = 1…30 (không gộp), trung bình 4 di tích."""
    out = []
    for n in names:
        f = FC[(n, split)]
        for k, gk in f.groupby("horizon"):
            v = np.mean([_m(g.actual.to_numpy(float), g.yhat.to_numpy(float))["sMAPE"] for _, g in gk.groupby("unique_id")])
            out.append({"Model": n, "Lead day": k, "sMAPE": v})
    return pd.DataFrame(out)


def _wl(f, h):
    x = f[f.horizon <= h].assign(e=lambda d: (d.actual - d.yhat).abs())
    a = x.groupby("cutoff").e.agg(["mean", "size"])
    return a.loc[a["size"] == h, "mean"]


def dm(n1, n2, split="test"):
    """DM theo từng di tích × h: thống kê < 0 → n1 tốt hơn. Trả bảng dài + số ô thắng/thua có ý nghĩa 5%."""
    rows = []
    for s in SITES:
        for h in HS:
            a = _wl(FC[(n1, split)][FC[(n1, split)].unique_id == s], h)
            b = _wl(FC[(n2, split)][FC[(n2, split)].unique_id == s], h)
            a, b = a.align(b, join="inner")
            st, p = dm_test(np.zeros(len(a)), a.values, b.values, h)
            rows.append({"Model A": n1, "Model B": n2, "Site": SITE_EN[s], "h": h, "DM stat": st, "p-value": p,
                         "Result": "A better" if st < 0 and p < .05 else "B better" if st > 0 and p < .05 else "n.s."})
    d = pd.DataFrame(rows)
    return d, int((d.Result == "A better").sum()), int((d.Result == "B better").sum())


def pct(new, old, metric):
    """% cải thiện của new so với old (dương = tốt hơn). R²: tăng tuyệt đối không có ý nghĩa %, dùng chênh lệch."""
    return (new - old) if metric == "R2" else 100 * (old - new) / old


# ====================================================================== 3. tiện ích Word
class Doc:
    def __init__(self, title, subtitle):
        self.d = Document()
        st = self.d.styles["Normal"]
        st.font.name, st.font.size = "Times New Roman", Pt(11)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        for lv in (1, 2):
            hs = self.d.styles[f"Heading {lv}"]
            hs.font.name, hs.font.size = "Times New Roman", Pt(14 if lv == 1 else 12)
            hs.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
        s = self.d.sections[0]
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.0)
        p = self.d.add_paragraph()
        r = p.add_run(title)
        r.bold, r.font.size = True, Pt(16)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p = self.d.add_paragraph()
        r = p.add_run(subtitle)
        r.italic, r.font.size = True, Pt(10)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.nt = self.nf = 0

    def h(self, txt, lv=1):
        self.d.add_heading(txt, lv)

    def para(self, txt):
        p = self.d.add_paragraph(txt)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(6)

    def bullet(self, txt):
        self.d.add_paragraph(txt, style="List Bullet")

    def _shade(self, cell, fill):
        pr = cell._tc.get_or_add_tcPr()
        sh = OxmlElement("w:shd")
        sh.set(qn("w:val"), "clear"), sh.set(qn("w:color"), "auto"), sh.set(qn("w:fill"), fill)
        pr.append(sh)

    def table(self, caption, head, rows, widths, bold=None, note=None, size=9, shade_rows=()):
        self.nt += 1
        p = self.d.add_paragraph()
        r = p.add_run(f"Table {self.nt}. {caption}")
        r.bold, r.font.size = True, Pt(10)
        p.paragraph_format.keep_with_next = True
        t = self.d.add_table(rows=1, cols=len(head))
        t.style, t.alignment = "Table Grid", WD_TABLE_ALIGNMENT.CENTER
        for i, x in enumerate(head):
            c = t.rows[0].cells[i]
            c.text = ""
            rr = c.paragraphs[0].add_run(x)
            rr.bold, rr.font.size, rr.font.color.rgb = True, Pt(size), RGBColor(0xFF, 0xFF, 0xFF)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._shade(c, "1F3A5F")
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            for i, x in enumerate(row):
                cells[i].text = ""
                rr = cells[i].paragraphs[0].add_run(str(x))
                rr.font.size = Pt(size)
                rr.bold = bool(bold and bold(ri, i))
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
                if ri in shade_rows:
                    self._shade(cells[i], "F2F2F2")
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
        for row in t.rows[:-1]:                 # giữ cả bảng trên một trang (không cắt ngang)
            for c in row.cells:
                c.paragraphs[0].paragraph_format.keep_with_next = True
        if note:
            self.note(note)
        self.d.add_paragraph()

    def note(self, txt):
        p = self.d.add_paragraph()
        r = p.add_run(txt)
        r.italic, r.font.size, r.font.color.rgb = True, Pt(8.5), RGBColor(0x44, 0x44, 0x44)

    def fig(self, path, caption, w=16):
        self.nf += 1
        self.d.add_picture(str(path), width=Cm(w))
        self.d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        p = self.d.add_paragraph()
        r = p.add_run(f"Figure {self.nf}. {caption}")
        r.font.size = Pt(9.5)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def save(self, path):
        self.d.save(str(path))


def fmt(x, metric):
    if pd.isna(x):
        return "–"
    return f"{x:.4f}" if metric == "R2" else f"{x:,.0f}" if metric == "MSE" else f"{x:,.2f}"


METRIC_NOTE = ("MAE, MSE, RMSE (visitors/day), MAPE and sMAPE (%) are computed for each site and averaged over the "
               "four sites; R² is computed on the pooled forecasts of the four sites. Horizon h pools all forecasts "
               "for lead days 1…h issued from each forecast origin in the test period (27 Jan–24 Aug 2026); "
               "anomalous days (closures, unrecorded free-entry days) are excluded. Deep models: mean of 5 seeds.")

PARAMS = [("input_size", "Look-back window (days)", "{28, 56, 60, 84, 112, 168, 224, 280, 364}"),
          ("encoder_n_layers", "Encoder layers", "{1, 2, 3}"),
          ("encoder_hidden_size", "Encoder hidden units", "{32, 64, 128, 200, 256}"),
          ("encoder_dropout", "Encoder dropout", "[0, 0.5]"),
          ("decoder_layers", "Decoder (MLP) layers", "{1, 2, 3}"),
          ("decoder_hidden_size", "Decoder hidden units", "{32, 64, 128, 256}"),
          ("learning_rate", "Learning rate", "[1e-4, 1e-2] (log)"),
          ("max_steps", "Training steps", "{300, 500, 1000, 2000, 3000}"),
          ("windows_batch_size", "Windows per batch", "{128, 256, 512, 1024}"),
          ("num_lr_decays", "LR decays (−1 = none)", "{−1, 1, 3}"),
          ("loss", "Training loss", "{MAE, Huber, MSE}"),
          ("scaler_type", "Window scaler", "{identity, standard, robust}")]


def pval(v):
    if isinstance(v, str):
        return v
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return "–"
    if isinstance(v, (int, np.integer)):
        return str(v)
    return f"{v:.4g}" if abs(v) < 1e-3 else f"{v:.4f}" if abs(v) < 1 else f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"


def pv(p):
    return "–" if pd.isna(p) else "<0.001" if p < 1e-3 else f"{p:.3f}"


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def bars(ax, groups, series, colors, ylabel, title, fmt_s="{:.2f}", ylim0=True):
    """Cột nhóm: groups (nhãn trục x) × series {tên: list giá trị}; khe 2px giữa các cột; ghi số trên đầu cột."""
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    if not ylim0:                      # R²: dạng điểm nối đường (cột cắt trục sẽ phóng đại chênh lệch)
        for i, (name, vals) in enumerate(series.items()):
            ax.plot(x, vals, marker="o", ms=6, lw=1.8, color=colors[i], label=name, zorder=3,
                    markeredgecolor="white", markeredgewidth=1)
            for xi, v in zip(x, vals):
                off, ha = [((0, -11), "center"), ((0, 6), "center"), ((7, -3), "left")][i % 3]
                ax.annotate(fmt_s.format(v), (xi, v), xytext=off, textcoords="offset points",
                            ha=ha, fontsize=6.5, color="#333333")
        ax.set_xticks(x, groups)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9.5, loc="left")
        lo = min(min(v) for v in series.values())
        hi = max(max(v) for v in series.values())
        ax.set_ylim(lo - (hi - lo) * .35 - .002, hi + (hi - lo) * .35 + .002)
        return
    for i, (name, vals) in enumerate(series.items()):
        b = ax.bar(x - 0.4 + w * (i + .5), vals, w * 0.92, label=name, color=colors[i], zorder=3)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height(), fmt_s.format(v), ha="center", va="bottom",
                    fontsize=6.5 if n < 3 else 5.6, color="#333333", rotation=0 if n < 3 else 90)
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9.5, loc="left")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(max(v) for v in series.values()) * 1.12)


def convergence(ax, t, color, label, dots=True):
    x = np.arange(1, len(t) + 1)
    if dots:
        ax.scatter(x, t.value, s=9, color=color, alpha=.28, lw=0, zorder=2)
    ax.step(x, t.value.cummin(), where="post", color=color, lw=2, label=label, zorder=3)


def actual_vs(names, colors, path, title_extra=""):
    """Thực tế vs dự báo trước 1 ngày (lead day 1) trên tập test, 4 di tích."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True)
    for ax, s in zip(axes.flat, SITES):
        a = FC[(names[0], "test")]
        a = a[(a.unique_id == s) & (a.horizon == 1)].sort_values("ds")
        ax.plot(a.ds, a.actual, color=C_INK, lw=1.2, label="Actual", zorder=4)
        for n, c in zip(names, colors):
            g = FC[(n, "test")]
            g = g[(g.unique_id == s) & (g.horizon == 1)].sort_values("ds")
            ax.plot(g.ds, g.yhat, color=c, lw=1.0, alpha=.95, label=n, zorder=3)
        ax.set_title(SITE_EN[s], fontsize=9.5, loc="left")
        ax.set_ylabel("Visitors/day")
        ax.tick_params(axis="x", labelrotation=30)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("Actual vs 1-day-ahead forecasts, test period 27 Jan–24 Aug 2026" + title_extra, fontsize=10)
    save_fig(fig, path)


def metric_tables(doc, tab, names, delta_pairs):
    """Bảng 6 chỉ số cho từng h; thêm dòng % cải thiện cho mỗi cặp (mới, cũ)."""
    for h in HS:
        rows, shade = [], []
        t = tab[tab.h == h].set_index("Model")
        for n in names:
            rows.append([n] + [fmt(t.at[n, mtr], mtr) for mtr in METRICS])
        for new, old in delta_pairs:
            shade.append(len(rows))
            rows.append([f"Improvement {new} vs {old.split(' (')[0]} default"] +
                        [(f"{pct(t.at[new, mtr], t.at[old, mtr], mtr):+.4f}" if mtr == "R2" else
                          f"{pct(t.at[new, mtr], t.at[old, mtr], mtr):+.1f}%") for mtr in METRICS])
        cand = [n for n in names if n != "Seasonal Naive-7"]
        best = {mtr: (t.loc[cand, mtr].idxmax() if mtr == "R2" else t.loc[cand, mtr].idxmin()) for mtr in METRICS}
        doc.table(f"Test-set accuracy, horizon h = {h} day{'s' if h > 1 else ''} (lead days 1…{h}).",
                  ["Model", "MAE", "MSE", "RMSE", "MAPE (%)", "sMAPE (%)", "R²"], rows,
                  [5.2, 1.7, 2.2, 1.7, 1.8, 1.8, 1.6],
                  bold=lambda ri, ci, rows=rows, best=best: ci > 0 and ri < len(names) and rows[ri][0] == best[METRICS[ci - 1]],
                  shade_rows=shade, size=8.5)


# ====================================================================== 4. BÀI 1 – PSO cho GRU, LSTM
P1 = OUT / "paper1_PSO_RNN"
F1 = P1 / "figures"
F1.mkdir(parents=True, exist_ok=True)
N1 = ["GRU (default)", "GRU-PSO", "LSTM (default)", "LSTM-PSO", "Seasonal Naive-7"]
T1, S1 = table_of(N1, "test")
V1, VS1 = table_of(N1, "validation")
ST1 = by_step(N1[:4])
dm_g, gw, gl = dm("GRU-PSO", "GRU (default)")
dm_l, lw_, ll = dm("LSTM-PSO", "LSTM (default)")
dm_gl, glw, gll = dm("GRU-PSO", "LSTM-PSO")
dm_sn = [dm(n, "Seasonal Naive-7") for n in N1[:4]]
cv1 = []
for m in ("GRU", "LSTM"):
    t, d, b = H[(m, "PSO")]
    cv1 += [{"Model": f"{m} (default)", **dict(zip(FOLDS_1L, b["default_fold_smape"])),
             "Mean (CV score)": float(np.mean(b["default_fold_smape"]))},
            {"Model": f"{m}-PSO", **dict(zip(FOLDS_1L, b["fold_smape"])), "Mean (CV score)": float(np.mean(b["fold_smape"])),
             "Best found at evaluation": int(t.value.idxmin()) + 1}]
cv1 = pd.DataFrame(cv1)
sel = cv1[cv1.Model.str.endswith("PSO")].sort_values("Mean (CV score)").Model.iloc[0]   # chọn theo 4 fold

# ---- thí nghiệm từng bước
NS = [f"{m} {st}" for m in ("GRU", "LSTM") for st in STEP]
TS, SS = table_of(NS, "test")
TSV, SSV = table_of(NS, "validation")
cvs = []
for m in ("GRU", "LSTM"):
    b = H[(m, "PSO")][2]
    fs = [json.loads((R / f"ba_buoc/cv_{m}_{e}.json").read_text(encoding="utf-8"))["fold_smape"] for e in ("goc", "lich", "lich+sukien")]
    assert np.allclose(fs[2], b["default_fold_smape"], atol=.01), (m, fs[2], b["default_fold_smape"])   # khớp điểm mặc định trong lần PSO
    cvs += [{"Model": f"{m} {st}", **dict(zip(FOLDS_1L, f)), "Mean (CV score)": float(np.mean(f))}
            for st, f in zip(STEP, fs + [b["fold_smape"]])]
cvs = pd.DataFrame(cvs)
dms = {(m, i, j): dm(f"{m} {STEP[i]}", f"{m} {STEP[j]}")
       for m in ("GRU", "LSTM") for i, j in ((1, 0), (2, 1), (3, 2), (2, 0), (3, 0))}
dm_b = {m: dm(f"{m} Baseline", "Seasonal Naive-7") for m in ("GRU", "LSTM")}

# ---- hình bài 1
# màu theo THỨ TỰ bước: một sắc, nhạt → đậm
RAMP = {"GRU": ["#c3daf6", "#86b6ef", "#257de0", "#0f4283"], "LSTM": ["#fbd3bd", "#f7a27a", "#f47230", "#9c3a0c"]}
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
tt, sn_ = TS.set_index(["Model", "h"]), T1[T1.Model == "Seasonal Naive-7"].set_index("h")
for i, m in enumerate(("GRU", "LSTM")):
    for j, (mtr, lab) in enumerate((("sMAPE", "sMAPE (%)"), ("RMSE", "RMSE (visitors/day)"))):
        ax, w = axes[i, j], .2
        for k, st in enumerate(STEP):
            v = [tt.at[(f"{m} {st}", h), mtr] for h in HS]
            xs = np.arange(4) - .4 + w * (k + .5)
            ax.bar(xs, v, w * .92, color=RAMP[m][k], label=st, zorder=3)
            for x_, y_ in zip(xs, v):
                ax.text(x_, y_, f"{y_:.1f}" if j == 0 else f"{y_:.0f}", ha="center", va="bottom", fontsize=7, color="#333333",
                        zorder=6, bbox=dict(fc="white", ec="none", pad=.4, alpha=.8))
        for q, h in enumerate(HS):
            ax.plot([q - .42, q + .42], [sn_.at[h, mtr]] * 2, color=C_INK, lw=1.3, ls="--", zorder=5,
                    label="Seasonal Naive-7" if q == 0 else None)
        ax.set_xticks(range(4), [f"h={h}" for h in HS])
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(lab)
        ax.set_title(f"{m} – {mtr}", fontsize=9.5, loc="left")
        ax.set_ylim(0, max(TS[TS.Model.str.startswith(m)][mtr].max(), sn_[mtr].max()) * 1.1)
    axes[i, 1].legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1, .5))
fig.suptitle("Test-set error after each modelling step (horizon h = lead days 1…h)", fontsize=10)
save_fig(fig, F1 / "fig1_stepwise_improvement.png")

COL1 = {"GRU": C_BLUE, "LSTM": C_ORANGE}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, m in zip(axes, ("GRU", "LSTM")):
    t, d, b = H[(m, "PSO")]
    convergence(ax, t, COL1[m], f"{m}-PSO best so far")
    ax.axhline(t.value.iloc[0], color=C_GRAY, ls="--", lw=1.2, label=f"{m} default ({t.value.iloc[0]:.2f})")
    for r in range(1, 6):
        ax.axvline(10 * r + .5, color="#dddddd", lw=.6, zorder=0)
    ax.annotate(f"{t.value.min():.2f}", (len(t), t.value.min()), xytext=(-4, 5), textcoords="offset points",
                ha="right", fontsize=8)
    ax.set_title(f"{m}: PSO convergence (10 particles × 6 iterations)", fontsize=9.5, loc="left")
    ax.set_xlabel("Model evaluations (each = training on 4 CV folds)")
    ax.legend(fontsize=8, frameon=False)
axes[0].set_ylabel("4-fold CV sMAPE (%)")
save_fig(fig, F1 / "fig2_pso_convergence.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, m in zip(axes, ("GRU", "LSTM")):
    r = cv1.set_index("Model")
    bars(ax, [f.split(":")[0] for f in FOLDS] + ["Mean"],
         {f"{m} default": [r.at[f"{m} (default)", f] for f in FOLDS_1L] + [r.at[f"{m} (default)", "Mean (CV score)"]],
          f"{m}-PSO": [r.at[f"{m}-PSO", f] for f in FOLDS_1L] + [r.at[f"{m}-PSO", "Mean (CV score)"]]},
         [C_GRAY, COL1[m]], "sMAPE (%)", f"{m}: time-series cross-validation folds")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
save_fig(fig, F1 / "fig3_cv_folds.png")

fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.2))
for i, m in enumerate(("GRU", "LSTM")):
    for j, mtr in enumerate(("RMSE", "sMAPE", "R2")):
        t = T1.set_index(["Model", "h"])
        bars(axes[i, j], [f"h={h}" for h in HS],
             {f"{m} default": [t.at[(f"{m} (default)", h), mtr] for h in HS],
              f"{m}-PSO": [t.at[(f"{m}-PSO", h), mtr] for h in HS]},
             [C_GRAY, COL1[m]], {"RMSE": "RMSE (visitors/day)", "sMAPE": "sMAPE (%)", "R2": "R²"}[mtr],
             f"{m} – {'R²' if mtr == 'R2' else mtr}", "{:.3f}" if mtr == "R2" else "{:.0f}" if mtr == "RMSE" else "{:.2f}",
             ylim0=mtr != "R2")
        if j == 2:
            axes[i, j].legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, .5))
fig.suptitle("Test-set accuracy before and after PSO (horizon h = lead days 1…h)", fontsize=10)
save_fig(fig, F1 / "fig4_test_metrics_by_horizon.png")

fig, ax = plt.subplots(figsize=(8, 4))
for n in N1[:4]:
    g = ST1[ST1.Model == n]
    m = n.split("-")[0].split(" ")[0]
    ax.plot(g["Lead day"], g.sMAPE, color=COL1[m], lw=2 if "PSO" in n else 1.4, ls="-" if "PSO" in n else "--", label=n)
ax.set_xlabel("Lead day k")
ax.set_ylabel("sMAPE at lead day k (%)")
ax.set_title("Test-set error by lead day (not cumulative)", fontsize=9.5, loc="left")
ax.legend(fontsize=8, frameon=False, ncol=2)
save_fig(fig, F1 / "fig5_error_by_lead_day.png")

actual_vs(["GRU-PSO", "LSTM-PSO"], [C_BLUE, C_ORANGE], F1 / "fig6_actual_vs_forecast.png")

fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), sharex=True, sharey=True)
for ax, n in zip(axes, N1[:4]):
    g = FC[(n, "test")]
    g = g[g.horizon == 1]
    m = n.split("-")[0].split(" ")[0]
    ax.scatter(g.actual, g.yhat, s=5, alpha=.35, lw=0, color=COL1[m] if "PSO" in n else C_GRAY)
    lim = max(g.actual.max(), g.yhat.max()) * 1.03
    ax.plot([0, lim], [0, lim], color=C_INK, lw=.8)
    r2 = _m(g.actual.to_numpy(float), g.yhat.to_numpy(float))["R2"]
    ax.set_title(f"{n}  (R² = {r2:.3f})", fontsize=9, loc="left")
    ax.set_xlabel("Actual (visitors/day)")
axes[0].set_ylabel("Forecast (visitors/day)")
fig.suptitle("1-day-ahead forecasts vs actual, test period, four sites pooled", fontsize=10)
save_fig(fig, F1 / "fig7_scatter_actual_forecast.png")

# ---- Excel bài 1
with pd.ExcelWriter(P1 / "tables.xlsx") as xw:
    pd.DataFrame({"Notes": [
        "Paper 1 – PSO-optimised RNNs (GRU, LSTM) for daily visitor forecasting at four heritage sites in Hue.",
        METRIC_NOTE, "R2 in the pooled tables = pooled over the four sites; R2 in per-site sheets = per-site R2.",
        "Hyperparameters chosen by mean sMAPE over 4 expanding time-series CV folds (test set never used).",
        "Covariates: calendar + planned events (known in advance). 60 model evaluations per optimiser, PSO seed 42.",
        "Steps: Baseline (visitor series only) → + Calendar → + Events (= 'default' in the other sheets) → + PSO.",
        "DM: Diebold–Mariano test on mean absolute error over lead days 1…h per origin; HLN correction; 5% level."]}
    ).to_excel(xw, sheet_name="Notes", index=False)
    TS.round(4).to_excel(xw, sheet_name="Steps_test_mean", index=False)
    SS.round(4).to_excel(xw, sheet_name="Steps_test_per_site", index=False)
    TSV.round(4).to_excel(xw, sheet_name="Steps_validation_mean", index=False)
    SSV.round(4).to_excel(xw, sheet_name="Steps_validation_per_site", index=False)
    cvs.round(3).to_excel(xw, sheet_name="Steps_CV_4_folds", index=False)
    pd.concat([d[0] for d in dms.values()]).round(4).to_excel(xw, sheet_name="Steps_DM_tests", index=False)
    T1.round(4).to_excel(xw, sheet_name="Test_mean_4_sites", index=False)
    S1.round(4).to_excel(xw, sheet_name="Test_per_site", index=False)
    V1.round(4).to_excel(xw, sheet_name="Validation_mean_4_sites", index=False)
    VS1.round(4).to_excel(xw, sheet_name="Validation_per_site", index=False)
    cv1.round(3).to_excel(xw, sheet_name="CV_4_folds", index=False)
    ST1.round(3).to_excel(xw, sheet_name="Test_by_lead_day", index=False)
    pd.concat([dm_g, dm_l, dm_gl] + [d[0] for d in dm_sn]).round(4).to_excel(xw, sheet_name="DM_tests", index=False)
    pd.DataFrame([{"Parameter": p, "Description": dsc, "Search space": sp,
                   "GRU default": H[("GRU", "PSO")][1][p], "GRU-PSO": H[("GRU", "PSO")][2]["params"][p],
                   "LSTM default": H[("LSTM", "PSO")][1][p], "LSTM-PSO": H[("LSTM", "PSO")][2]["params"][p]}
                  for p, dsc, sp in PARAMS]).to_excel(xw, sheet_name="Hyperparameters", index=False)
    pd.concat([H[(m, "PSO")][0].assign(Model=m)[["Model", "number", "value", "user_attrs_seconds"]]
               .rename(columns={"number": "trial", "value": "cv_sMAPE", "user_attrs_seconds": "seconds"})
               for m in ("GRU", "LSTM")]).to_excel(xw, sheet_name="PSO_history", index=False)

# ---- Word bài 1
D = Doc("Improving RNN Forecasts of Heritage-Site Visitor Arrivals with Particle Swarm Optimisation",
        "Results package (tables and figures) – GRU and LSTM: baseline, calendar and event covariates, PSO hyperparameter optimisation")
D.h("1. Experimental setup")
for s in ["Data: daily ticketed visitors at four heritage sites in Hue (Imperial City, Tu Duc, Minh Mang, Khai Dinh "
          "tombs), 10 Nov 2022 – 24 Aug 2026. Train until 02 Jul 2025, validation 03 Jul 2025 – 26 Jan 2026, test "
          "27 Jan – 24 Aug 2026.",
          "Models: GRU and LSTM encoders with an MLP decoder (neuralforecast), one global model for the four sites, "
          "direct multi-step output of 30 days; covariates = calendar features + planned events (known in advance).",
          "Forecasting protocol: rolling origin, one origin per day; the model is trained once on data ending 30 days "
          "before the first evaluated day (no leakage), then parameters are fixed; for the test set the model is "
          "re-trained on train + validation. Anomalous days are replaced in the input and excluded from scoring.",
          "PSO objective: mean sMAPE over 4 expanding-window time-series CV folds placed in different seasons "
          "(Tet 2025, Apr 30–early summer, summer, flood–winter). The test set is never used for tuning or selection.",
          "PSO: 10 particles, 6 iterations = 60 model evaluations; inertia w = 0.7298, c1 = c2 = 1.49618 "
          "(Clerc–Kennedy constriction), |v| ≤ 0.25 per coordinate in the unit cube; particle 0 = library default; seed 42.",
          "Final evaluation: chosen hyperparameters trained with 5 random seeds, forecasts averaged."]:
    D.bullet(s)
D.table("Hyperparameter search space and selected values.",
        ["Hyperparameter", "Search space", "GRU default", "GRU-PSO", "LSTM default", "LSTM-PSO"],
        [[dsc, sp] + [pval(H[(m, "PSO")][1][p] if v == "d" else H[(m, "PSO")][2]["params"][p])
                      for m in ("GRU", "LSTM") for v in ("d", "p")] for p, dsc, sp in PARAMS],
        [4.0, 4.4, 2.0, 2.0, 2.0, 2.0], size=8)
D.h("2. Stepwise model construction")
d0 = H[("GRU", "PSO")][1]
d1 = H[("LSTM", "PSO")][1]
assert {k for k in d0 if d0[k] != d1[k]} == {"encoder_hidden_size"}   # mặc định chỉ khác số đơn vị encoder (200 và 128)
D.para(f"Both networks start from the same structure: a {d0['input_size']}-day look-back window, an encoder with "
       f"{d0['encoder_n_layers']} recurrent layers ({d0['encoder_hidden_size']} units for GRU, {d1['encoder_hidden_size']} for LSTM) and an MLP decoder with "
       f"{d0['decoder_layers']} layers of {d0['decoder_hidden_size']} units that outputs the 30 lead days at once. "
       "Four steps are then compared, each changing one element only:")
for s in ["Baseline: past visitor counts only, default hyperparameters.",
          "+ Calendar: adds 17 calendar features (public holidays, Tet periods, weekend, day of week and seasonal markers).",
          "+ Events: adds 3 flags for planned events (holiday breaks, free-entry days, festivals). This is the "
          "configuration called “default” in Sections 3–5.",
          "+ PSO: same covariates, hyperparameters optimised by PSO (Section 3)."]:
    D.bullet(s)
D.para("The step order and the covariate set used for tuning were fixed before this comparison and were not re-selected from it.")
for m in ("GRU", "LSTM"):
    rows, bb = [], []
    for h in HS:
        t = TS[TS.h == h].set_index("Model")
        for st in STEP:
            rows.append([f"h = {h}", st] + [fmt(t.at[f"{m} {st}", x], x) for x in METRICS])
            bb.append([t.at[f"{m} {st}", x] == (max if x == "R2" else min)(t.at[f"{m} {z}", x] for z in STEP) for x in METRICS])
    D.table(f"{m}: test-set accuracy after each step.", ["Horizon", "Step", "MAE", "MSE", "RMSE", "MAPE (%)", "sMAPE (%)", "R²"],
            rows, [1.8, 2.6, 1.7, 2.2, 1.7, 1.9, 2.0, 1.7], bold=lambda ri, ci, bb=bb: ci > 1 and bb[ri][ci - 2],
            shade_rows=[i for i in range(16) if (i // 4) % 2], size=8.5)
D.note(METRIC_NOTE + " Bold = best step at that horizon.")
D.fig(F1 / "fig1_stepwise_improvement.png", "Test-set sMAPE and RMSE after each modelling step (light to dark); the dashed "
      "line is the Seasonal Naive-7 benchmark at the same horizon.")
rc = cvs.set_index("Model")
D.table("4-fold cross-validation sMAPE (%) after each step (lower is better).",
        ["Model and step"] + [f.split(":")[0] for f in FOLDS] + ["Mean"],
        [[n] + [f"{rc.at[n, f]:.2f}" for f in FOLDS_1L] + [f"{rc.at[n, 'Mean (CV score)']:.2f}"] for n in rc.index],
        [3.8, 2.1, 2.1, 2.1, 2.1, 2.0])
D.table("DM tests between steps on the test set (4 sites × 4 horizons = 16 cases, 5% level).",
        ["Comparison", "GRU better / worse", "LSTM better / worse"],
        [[f"{STEP[i]} vs {STEP[j]}"] + [f"{dms[(m, i, j)][1]} / {dms[(m, i, j)][2]}" for m in ("GRU", "LSTM")]
         for i, j in ((1, 0), (2, 1), (3, 2), (2, 0), (3, 0))], [6, 4, 4],
        note="Better / worse = cases in which the first configuration is significantly more / less accurate; "
             "the remaining cases show no significant difference.")
q = lambda m, st, h=30: tt.at[(f"{m} {st}", h), "sMAPE"]  # noqa: E731
cs = lambda n: rc.at[n, "Mean (CV score)"]  # noqa: E731
D.para("At h = 30 the test sMAPE falls at every step: " + "; ".join(
    f"{m} " + " → ".join(f"{q(m, st):.2f}" for st in STEP) + f"% ({pct(q(m, STEP[3]), q(m, STEP[0]), 'sMAPE'):.1f}% lower overall)"
    for m in ("GRU", "LSTM")) + ". Covariates account for "
    + " and ".join(f"{100 * (q(m, STEP[0]) - q(m, STEP[2])) / (q(m, STEP[0]) - q(m, STEP[3])):.0f}% ({m})" for m in ("GRU", "LSTM"))
    + " of this reduction and PSO for the rest. "
    + f"On cross-validation the event flags help LSTM ({cs('LSTM + Calendar'):.2f} → {cs('LSTM + Events'):.2f}%) but not GRU "
      f"({cs('GRU + Calendar'):.2f} → {cs('GRU + Events'):.2f}%). The GRU baseline is less accurate than Seasonal Naive-7 "
      f"at h = 1 ({q('GRU', 'Baseline', 1):.2f}% vs {sn_.at[1, 'sMAPE']:.2f}%), so the network needs the covariates to be useful.")
assert cs("GRU + Events") > cs("GRU + Calendar") and cs("LSTM + Events") < cs("LSTM + Calendar") and q("GRU", "Baseline", 1) > sn_.at[1, "sMAPE"]
assert all(q(m, a) > q(m, b) for m in ("GRU", "LSTM") for a, b in zip(STEP, STEP[1:]))   # câu chữ phải khớp số liệu
D.h("3. Hyperparameter optimisation (cross-validation)")
r = cv1.set_index("Model")
D.table("4-fold time-series cross-validation sMAPE (%) before and after PSO (lower is better).",
        ["Model"] + [f.split(":")[0] for f in FOLDS] + ["Mean", "Best at eval."],
        [[n] + [f"{r.at[n, f]:.2f}" for f in FOLDS_1L] + [f"{r.at[n, 'Mean (CV score)']:.2f}",
                                                         pval(r.at[n, "Best found at evaluation"]) if n.endswith("PSO") else "–"]
         for n in r.index],
        [3.2, 2.0, 2.0, 2.0, 2.0, 1.8, 2.0], bold=lambda ri, ci: ci == 5 and ri % 2 == 1,
        note="Fold 1 = Nov 2024–Feb 2025 (Tet), Fold 2 = Mar–Jun 2025, Fold 3 = Jul–Sep 2025, Fold 4 = Oct 2025–Jan "
             "2026. Each fold trains on all data before it (expanding window). The mean is the PSO objective.")
gd, gp = r.at["GRU (default)", "Mean (CV score)"], r.at["GRU-PSO", "Mean (CV score)"]
ld, lp = r.at["LSTM (default)", "Mean (CV score)"], r.at["LSTM-PSO", "Mean (CV score)"]
D.para(f"PSO reduced the cross-validation sMAPE of GRU from {gd:.2f}% to {gp:.2f}% ({pct(gp, gd, 'sMAPE'):.1f}% relative) "
       f"and of LSTM from {ld:.2f}% to {lp:.2f}% ({pct(lp, ld, 'sMAPE'):.1f}%). By the cross-validation score, the selected "
       f"model is {sel}.")
D.fig(F1 / "fig2_pso_convergence.png", "PSO convergence: 4-fold CV sMAPE of every evaluated configuration (dots) and "
      "best so far (line); dashed line = library default. Vertical lines separate PSO iterations.")
D.fig(F1 / "fig3_cv_folds.png", "Cross-validation sMAPE per fold, default vs PSO-optimised hyperparameters.")
D.h("4. Test-set accuracy before and after PSO")
metric_tables(D, T1, N1, [("GRU-PSO", "GRU (default)"), ("LSTM-PSO", "LSTM (default)")])
D.note(METRIC_NOTE + " Bold = best among the four RNN variants. Improvement rows: relative reduction of the error "
       "(positive = PSO better); for R² the absolute increase.")
D.fig(F1 / "fig4_test_metrics_by_horizon.png", "RMSE, sMAPE and R² on the test set by horizon, default vs PSO.")
D.fig(F1 / "fig5_error_by_lead_day.png", "Test sMAPE at each lead day k = 1…30 (dashed = default, solid = PSO).", 13)
D.fig(F1 / "fig6_actual_vs_forecast.png", "Actual visitors and 1-day-ahead forecasts of GRU-PSO and LSTM-PSO, test period.")
D.fig(F1 / "fig7_scatter_actual_forecast.png", "1-day-ahead forecasts against actual values (four sites pooled).")
rows = []
for s in SITE_EN.values():
    for n in N1[:4]:
        g = S1[(S1.Site == s) & (S1.Model == n)].set_index("h")
        rows.append([s if n == N1[0] else "", n] + [f"{g.at[h, 'sMAPE']:.2f}" for h in HS] + [f"{g.at[h, 'R2']:.3f}" for h in (1, 30)])
D.table("Test-set sMAPE (%) and per-site R² by heritage site.", ["Site", "Model", "sMAPE h=1", "h=7", "h=14", "h=30",
                                                                 "R² h=1", "R² h=30"], rows,
        [3.0, 3.0, 1.7, 1.5, 1.5, 1.5, 1.6, 1.6], size=8)
D.h("5. Statistical significance (Diebold–Mariano)")
piv = lambda d: [[s] + [pv(d[(d.Site == s) & (d.h == h)]["p-value"].iloc[0]) +  # noqa: E731
                        {"A better": " (+)", "B better": " (−)", "n.s.": ""}[d[(d.Site == s) & (d.h == h)].Result.iloc[0]]
                        for h in HS] for s in SITE_EN.values()]
D.table("DM test p-values, GRU-PSO vs GRU default (test set).", ["Site", "h=1", "h=7", "h=14", "h=30"], piv(dm_g),
        [4, 2.5, 2.5, 2.5, 2.5], note="(+) = PSO significantly more accurate at 5%; (−) = default significantly more accurate.")
D.table("DM test p-values, LSTM-PSO vs LSTM default (test set).", ["Site", "h=1", "h=7", "h=14", "h=30"], piv(dm_l),
        [4, 2.5, 2.5, 2.5, 2.5], note="(+) = PSO significantly more accurate at 5%; (−) = default significantly more accurate.")
summ = [["GRU-PSO vs GRU default", gw, gl, 16 - gw - gl], ["LSTM-PSO vs LSTM default", lw_, ll, 16 - lw_ - ll],
        ["GRU-PSO vs LSTM-PSO", glw, gll, 16 - glw - gll]]
summ += [[f"{n} vs Seasonal Naive-7", w, l_, 16 - w - l_] for n, (_, w, l_) in zip(N1[:4], dm_sn)]
D.table("Summary of DM tests over 16 cases (4 sites × 4 horizons).", ["Comparison", "A better", "B better", "No sig. difference"],
        summ, [7, 2.5, 2.5, 3.5])
D.h("6. Key findings")
t30 = T1[T1.h == 30].set_index("Model")
t1 = T1[T1.h == 1].set_index("Model")
for s in [f"From the baseline to the final model, the test sMAPE at h = 30 fell by {pct(q('GRU', STEP[3]), q('GRU', STEP[0]), 'sMAPE'):.1f}% "
          f"(GRU) and {pct(q('LSTM', STEP[3]), q('LSTM', STEP[0]), 'sMAPE'):.1f}% (LSTM); the final models beat their baselines "
          f"in {dms[('GRU', 3, 0)][1]}/16 and {dms[('LSTM', 3, 0)][1]}/16 DM cases.",
          f"PSO improved both RNNs on cross-validation (GRU {gd:.2f} → {gp:.2f}%, LSTM {ld:.2f} → {lp:.2f}%) and on the "
          f"test set: at h = 30 the sMAPE fell from {t30.at['GRU (default)', 'sMAPE']:.2f}% to {t30.at['GRU-PSO', 'sMAPE']:.2f}% "
          f"(GRU) and from {t30.at['LSTM (default)', 'sMAPE']:.2f}% to {t30.at['LSTM-PSO', 'sMAPE']:.2f}% (LSTM); R² rose from "
          f"{t30.at['GRU (default)', 'R2']:.3f} to {t30.at['GRU-PSO', 'R2']:.3f} and from {t30.at['LSTM (default)', 'R2']:.3f} "
          f"to {t30.at['LSTM-PSO', 'R2']:.3f}.",
          f"DM tests: GRU-PSO beats GRU default in {gw}/16 cases (loses {gl}); LSTM-PSO beats LSTM default in {lw_}/16 "
          f"(loses {ll}), so most of the LSTM gain from PSO is not statistically significant site by site.",
          f"Model selection follows the cross-validation score: {sel} is selected "
          f"(GRU-PSO {gp:.2f}% vs LSTM-PSO {lp:.2f}%). On the test set the two PSO models are statistically "
          f"indistinguishable (DM: {glw} wins, {gll} losses out of 16).",
          f"GRU-PSO and LSTM-PSO are significantly more accurate than Seasonal Naive-7 in {dm_sn[1][1]}/16 and "
          f"{dm_sn[3][1]}/16 DM cases (sMAPE h = 1: "
          f"{t1.at['GRU-PSO', 'sMAPE']:.2f}% and {t1.at['LSTM-PSO', 'sMAPE']:.2f}% vs {t1.at['Seasonal Naive-7', 'sMAPE']:.2f}%)."]:
    D.bullet(s)
D.save(P1 / "results_EN.docx")


# ====================================================================== 6. in tóm tắt
pd.set_option("display.width", 220)
print("=== BÀI 1 – test ===\n", T1.round(3).to_string(index=False))
print("\nCV:\n", cv1.round(3).to_string(index=False), "\nChọn theo 4 fold:", sel)
print(f"DM GRU-PSO vs default {gw}/{gl}; LSTM-PSO vs default {lw_}/{ll}; GRU-PSO vs LSTM-PSO {glw}/{gll}")
print("→", P1)
