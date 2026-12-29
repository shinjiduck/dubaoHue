"""BÀI 2 – LSTM: PSO SO VỚI GA: bảng + hình TIẾNG ANH (GVHD 25/12/2026).
Chỉ LSTM; cùng mô hình, cùng không gian tìm kiếm, cùng ngân sách 60 lần học, so hai thuật toán tối ưu (LSTM-PSO vs LSTM-GA).

KHÔNG chạy lại mô hình: mọi số liệu đọc từ kết quả đã có (60 lần học/thuật toán, 4 fold, chấm test 5 seed):
  results/lstm_eval/_parts/LSTM_{macdinh,toiuu,ga}_{validation,test}/forecasts.csv.gz   (dự báo; toiuu = PSO)
  results/{pso,ga}_lstm/*_trials.csv, *_best.json                                        (lịch sử tối ưu)
Quy ước chỉ số:
  - chân trời h = gộp mọi dự báo của các ngày 1…h; bỏ ngày bất thường;
  - MAE, MSE, RMSE, MAPE, sMAPE tính riêng từng di tích rồi trung bình 4 di tích;
  - R² = R² GỘP 4 di tích (ghi nhãn "R²"); bảng từng di tích dùng R² của chính di tích đó;
  - DM: sai số tuyệt đối trung bình các ngày 1…h theo ngày gốc, Newey–West + hiệu chỉnh HLN, mức 5%.
Ra: results/bai_bao_pso/paper2_LSTM_PSO_vs_GA/ (tables.xlsx, figures/*.png 300 dpi, results_EN.docx)
Chạy: PYTHONUTF8=1 backend/.venv/Scripts/python tools/paper2_lstm_pso_ga.py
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
TAG = {"default": "macdinh", "PSO": "toiuu", "GA": "ga"}


def load(model, var, split):
    """Dự báo của một phương án (mô hình × default/PSO/GA) trên một tập; trả (dự báo mô hình, dự báo SN7)."""
    f = pd.read_csv(R / f"{model.lower()}_eval/_parts/{model}_{TAG[var]}_{split}/forecasts.csv.gz",
                    parse_dates=["ds", "cutoff"])
    f = f[(f.split == split) & ~f.abnormal.astype(bool) & f.yhat.notna()]
    return f[f.model == model].copy(), f[f.model == "SeasonalNaive7"].copy()


FC = {}                       # (tên hiển thị, tập) → dự báo
for split in ("validation", "test"):
    for m in ("LSTM",):
        for var in ("default", "PSO", "GA"):
            fm, sn = load(m, var, split)
            FC[(f"{m} (default)" if var == "default" else f"{m}-{var}", split)] = fm
    FC[("Seasonal Naive-7", split)] = sn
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


H = {(m, a): hist(m, a) for m, a in (("LSTM", "PSO"), ("LSTM", "GA"))}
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


# ====================================================================== 5. BÀI 2 – LSTM: PSO vs GA
# bảng p-value DM theo di tích × chân trời ((+) A tốt hơn, (−) B tốt hơn)
piv = lambda d: [[s] + [pv(d[(d.Site == s) & (d.h == h)]["p-value"].iloc[0]) +  # noqa: E731
                        {"A better": " (+)", "B better": " (−)", "n.s.": ""}[d[(d.Site == s) & (d.h == h)].Result.iloc[0]]
                        for h in HS] for s in SITE_EN.values()]
P2 = OUT / "paper2_LSTM_PSO_vs_GA"
F2 = P2 / "figures"
F2.mkdir(parents=True, exist_ok=True)
N2 = ["LSTM (default)", "LSTM-PSO", "LSTM-GA", "Seasonal Naive-7"]
COL2 = {"LSTM (default)": C_GRAY, "LSTM-PSO": C_BLUE, "LSTM-GA": C_ORANGE}
T2, S2 = table_of(N2, "test")
V2, VS2 = table_of(N2, "validation")
ST2 = by_step(N2[:3])
dm_pg, pgw, pgl = dm("LSTM-PSO", "LSTM-GA")
dm_pd, pdw, pdl = dm("LSTM-PSO", "LSTM (default)")
dm_gd, gdw, gdl = dm("LSTM-GA", "LSTM (default)")
dm_sn2 = [dm(n, "Seasonal Naive-7") for n in N2[:3]]
tp, dflt, bp = H[("LSTM", "PSO")]
tg, _, bg = H[("LSTM", "GA")]
cv2 = pd.DataFrame([
    {"Model": "LSTM (default)", **dict(zip(FOLDS_1L, bp["default_fold_smape"])), "Mean (CV score)": np.mean(bp["default_fold_smape"])},
    {"Model": "LSTM-PSO", **dict(zip(FOLDS_1L, bp["fold_smape"])), "Mean (CV score)": np.mean(bp["fold_smape"]),
     "Best found at evaluation": int(tp.value.idxmin()) + 1, "Training time (h)": tp.user_attrs_seconds.sum() / 3600},
    {"Model": "LSTM-GA", **dict(zip(FOLDS_1L, bg["fold_smape"])), "Mean (CV score)": np.mean(bg["fold_smape"]),
     "Best found at evaluation": int(tg.value.idxmin()) + 1, "Training time (h)": tg.user_attrs_seconds.sum() / 3600}])
dist = pd.DataFrame({"Optimiser": ["PSO"] * len(tp) + ["GA"] * len(tg), "cv_sMAPE": list(tp.value) + list(tg.value)})
dstat = dist.groupby("Optimiser").cv_sMAPE.describe()[["mean", "std", "min", "25%", "50%", "75%", "max"]]
# số lần học để đạt các ngưỡng (càng ít càng nhanh)
reach = {}
for thr in (21.0, 20.75, 20.5):
    reach[thr] = {a: (int(np.argmax(t.value.cummin().values <= thr)) + 1 if (t.value <= thr).any() else None)
                  for a, t in (("PSO", tp), ("GA", tg))}

# ---- hình bài 2
fig, ax = plt.subplots(figsize=(8, 4))
convergence(ax, tp, C_BLUE, f"PSO best so far ({tp.value.min():.2f})")
convergence(ax, tg, C_ORANGE, f"GA best so far ({tg.value.min():.2f})")
ax.axhline(tp.value.iloc[0], color=C_GRAY, ls="--", lw=1.2, label=f"Default ({tp.value.iloc[0]:.2f})")
ax.axvspan(.5, 10.5, color="#f2f2f2", zorder=0)
ax.text(5.5, 25.7, "shared initial\npopulation", ha="center", va="top", fontsize=7.5, color="#555555")
ax.set_xlabel("Model evaluations (each = training on 4 CV folds)")
ax.set_ylabel("4-fold CV sMAPE (%)")
ax.set_ylim(min(tp.value.min(), tg.value.min()) - .6, 26)
ax.set_title("LSTM: convergence of PSO and GA under the same budget (60 evaluations, same initial population)",
             fontsize=9.5, loc="left")
ax.legend(fontsize=8, frameon=False)
save_fig(fig, F2 / "fig1_convergence_pso_vs_ga.png")

fig, ax = plt.subplots(figsize=(9, 3.8))
r2 = cv2.set_index("Model")
bars(ax, [f.split(":")[0] for f in FOLDS] + ["Mean"],
     {n: [r2.at[n, f] for f in FOLDS_1L] + [r2.at[n, "Mean (CV score)"]] for n in N2[:3]},
     [C_GRAY, C_BLUE, C_ORANGE], "sMAPE (%)", "LSTM: cross-validation sMAPE per fold")
ax.legend(fontsize=8, frameon=False, loc="upper left")
save_fig(fig, F2 / "fig2_cv_folds.png")

fig, ax = plt.subplots(figsize=(6, 4))
data = [tp.value.values, tg.value.values]
bp_ = ax.boxplot(data, widths=.45, patch_artist=True, showfliers=False, medianprops={"color": C_INK})
for patch, c in zip(bp_["boxes"], (C_BLUE, C_ORANGE)):
    patch.set_facecolor(c), patch.set_alpha(.35)
rng = np.random.default_rng(0)
for i, (v, c) in enumerate(zip(data, (C_BLUE, C_ORANGE))):
    ax.scatter(i + 1 + rng.uniform(-.12, .12, len(v)), v, s=10, color=c, alpha=.7, lw=0, zorder=3)
ax.set_xticks([1, 2], ["PSO", "GA"])
ax.set_ylabel("4-fold CV sMAPE (%)")
ax.set_title("Scores of all 60 evaluated configurations", fontsize=9.5, loc="left")
ax.grid(axis="x", visible=False)
save_fig(fig, F2 / "fig3_score_distribution.png")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
t = T2.set_index(["Model", "h"])
for ax, mtr in zip(axes, ("RMSE", "sMAPE", "R2")):
    bars(ax, [f"h={h}" for h in HS], {n: [t.at[(n, h), mtr] for h in HS] for n in N2[:3]}, [C_GRAY, C_BLUE, C_ORANGE],
         {"RMSE": "RMSE (visitors/day)", "sMAPE": "sMAPE (%)", "R2": "R²"}[mtr], "R²" if mtr == "R2" else mtr,
         "{:.3f}" if mtr == "R2" else "{:.0f}" if mtr == "RMSE" else "{:.2f}", ylim0=mtr != "R2")
axes[2].legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, .5))
fig.suptitle("LSTM test-set accuracy: default vs PSO vs GA (horizon h = lead days 1…h)", fontsize=10)
save_fig(fig, F2 / "fig4_test_metrics_by_horizon.png")

fig, ax = plt.subplots(figsize=(8, 4))
for n in N2[:3]:
    g = ST2[ST2.Model == n]
    ax.plot(g["Lead day"], g.sMAPE, color=COL2[n], lw=2 if n != "LSTM (default)" else 1.4,
            ls="--" if n == "LSTM (default)" else "-", label=n)
ax.set_xlabel("Lead day k")
ax.set_ylabel("sMAPE at lead day k (%)")
ax.set_title("LSTM test-set error by lead day (not cumulative)", fontsize=9.5, loc="left")
ax.legend(fontsize=8, frameon=False)
save_fig(fig, F2 / "fig5_error_by_lead_day.png")

actual_vs(["LSTM-PSO", "LSTM-GA"], [C_BLUE, C_ORANGE], F2 / "fig6_actual_vs_forecast.png")

# ---- Excel bài 2
with pd.ExcelWriter(P2 / "tables.xlsx") as xw:
    pd.DataFrame({"Notes": [
        "Paper 2 – LSTM hyperparameter optimisation: PSO vs GA under the same budget (60 evaluations).",
        METRIC_NOTE, "R2 in the pooled tables = pooled over the four sites; R2 in per-site sheets = per-site R2.",
        "Same search space, objective (mean sMAPE of 4 expanding CV folds), seed and initial population for both.",
        "Training time = sum of training seconds of the 60 evaluations (evaluations ran 10 in parallel).",
        "DM: Diebold–Mariano test on mean absolute error over lead days 1…h per origin; HLN correction; 5% level."]}
    ).to_excel(xw, sheet_name="Notes", index=False)
    T2.round(4).to_excel(xw, sheet_name="Test_mean_4_sites", index=False)
    S2.round(4).to_excel(xw, sheet_name="Test_per_site", index=False)
    V2.round(4).to_excel(xw, sheet_name="Validation_mean_4_sites", index=False)
    VS2.round(4).to_excel(xw, sheet_name="Validation_per_site", index=False)
    cv2.round(3).to_excel(xw, sheet_name="CV_4_folds", index=False)
    dstat.round(3).to_excel(xw, sheet_name="Score_distribution")
    ST2.round(3).to_excel(xw, sheet_name="Test_by_lead_day", index=False)
    pd.concat([dm_pg, dm_pd, dm_gd] + [d[0] for d in dm_sn2]).round(4).to_excel(xw, sheet_name="DM_tests", index=False)
    pd.DataFrame([{"Parameter": p, "Description": dsc, "Search space": sp, "Default": dflt[p],
                   "LSTM-PSO": bp["params"][p], "LSTM-GA": bg["params"][p]} for p, dsc, sp in PARAMS]
                 ).to_excel(xw, sheet_name="Hyperparameters", index=False)
    pd.concat([x.assign(Optimiser=a)[["Optimiser", "number", "value", "user_attrs_seconds"]]
               .rename(columns={"number": "trial", "value": "cv_sMAPE", "user_attrs_seconds": "seconds"})
               for a, x in (("PSO", tp), ("GA", tg))]).to_excel(xw, sheet_name="Optimisation_history", index=False)

# ---- Word bài 2
D = Doc("PSO versus Genetic Algorithm for Tuning LSTM Forecasts of Heritage-Site Visitor Arrivals",
        "Results package (tables and figures) – same model (LSTM), two optimisers, identical budget")
D.h("1. Experimental setup")
for s in ["Data and forecasting protocol as in the companion study: daily ticketed visitors at four heritage sites "
          "in Hue; rolling-origin, 30-day direct forecasts; calendar + planned-event covariates; no leakage "
          "(training ends 30 days before the first evaluated day); test set 27 Jan – 24 Aug 2026.",
          "Model: LSTM encoder + MLP decoder (neuralforecast), one global model for the four sites.",
          "Fair comparison: both optimisers use the same 12-dimensional search space, the same objective (mean sMAPE "
          "over 4 expanding-window CV folds), the same budget of 60 model evaluations, the same random seed and the "
          "same initial population of 10 configurations (the first being the library default).",
          "Final evaluation: each optimiser's best configuration trained with 5 seeds on train + validation; forecasts averaged."]:
    D.bullet(s)
D.table("Optimiser settings.", ["Setting", "PSO", "GA"],
        [["Population", "10 particles", "10 individuals"],
         ["Budget", "60 evaluations (6 iterations)", "60 evaluations (generation 0 + 5 generations + part of generation 6*)"],
         ["Initialisation", "Same 10 points (seed 42), point 0 = default", "Same 10 points (seed 42), point 0 = default"],
         ["Encoding", "Unit cube [0,1)^12", "Real-coded genes in [0,1)^12"],
         ["Update / variation", "Inertia w = 0.7298, c1 = c2 = 1.49618, |v| ≤ 0.25",
          "Tournament (size 3), uniform crossover (p = 0.9), Gaussian mutation (rate 1/D, σ = 0.15)"],
         ["Elitism", "Personal and global best memory", "Best individual kept (1)"],
         ["Duplicates", "Re-used without retraining (not counted)", "Re-mutated (each evaluation is a new configuration)"]],
        [3.2, 6.4, 6.9], size=8.5,
        note="*The elite individual is not re-trained, so each GA generation after the first costs 9 evaluations.")
D.table("Search space and selected hyperparameters.", ["Hyperparameter", "Search space", "Default", "LSTM-PSO", "LSTM-GA"],
        [[dsc, sp, pval(dflt[p]), pval(bp["params"][p]), pval(bg["params"][p])] for p, dsc, sp in PARAMS],
        [4.2, 4.6, 2.4, 2.4, 2.4], size=8)
D.h("2. Optimisation performance (cross-validation)")
D.table("4-fold time-series cross-validation sMAPE (%) of the best configuration found by each optimiser.",
        ["Model"] + [f.split(":")[0] for f in FOLDS] + ["Mean", "Best at eval.", "Train time (h)"],
        [[n] + [f"{r2.at[n, f]:.2f}" for f in FOLDS_1L] + [f"{r2.at[n, 'Mean (CV score)']:.2f}"] +
         ([pval(r2.at[n, "Best found at evaluation"]), f"{r2.at[n, 'Training time (h)']:.1f}"] if n != "LSTM (default)" else ["–", "–"])
         for n in N2[:3]],
        [3.0, 1.8, 1.8, 1.8, 1.8, 1.6, 1.9, 2.0],
        bold=lambda ri, ci: ci == 5 and ri == int(np.argmin([r2.at[n, "Mean (CV score)"] for n in N2[:3]])),
        note="Fold 1 = Nov 2024–Feb 2025 (Tet), Fold 2 = Mar–Jun 2025, Fold 3 = Jul–Sep 2025, Fold 4 = Oct 2025–Jan "
             "2026. Training time = total training seconds of the 60 evaluations; evaluations ran 10 in parallel on a shared "
             "CPU, so times depend on the configurations sampled (e.g. more training steps) and on machine load.")
D.table("Distribution of the 4-fold CV sMAPE (%) over all 60 evaluated configurations.",
        ["Optimiser", "Mean", "Std", "Min", "Q1", "Median", "Q3", "Max"],
        [[a] + [f"{dstat.at[a, c]:.2f}" for c in ("mean", "std", "min", "25%", "50%", "75%", "max")] for a in ("PSO", "GA")],
        [2.6, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8])
D.table("Evaluations needed to reach a CV sMAPE threshold (fewer = faster).", ["Threshold", "PSO", "GA"],
        [[f"≤ {thr:.2f}%"] + [pval(reach[thr][a]) if reach[thr][a] else "not reached" for a in ("PSO", "GA")] for thr in reach],
        [4, 3, 3])
D.fig(F2 / "fig1_convergence_pso_vs_ga.png", "Convergence of PSO and GA on LSTM: every evaluated configuration (dots) and "
      "best so far (lines); dashed line = library default.")
D.fig(F2 / "fig2_cv_folds.png", "Cross-validation sMAPE per fold for the default and the best PSO / GA configurations.", 14)
D.fig(F2 / "fig3_score_distribution.png", "Distribution of CV scores of all configurations evaluated by each optimiser.", 9)
D.h("3. Test-set accuracy")
metric_tables(D, T2, N2, [("LSTM-PSO", "LSTM (default)"), ("LSTM-GA", "LSTM (default)")])
D.note(METRIC_NOTE + " Bold = best among the three LSTM variants. Improvement rows: relative reduction of the error vs "
       "the default (positive = better); for R² the absolute increase.")
D.fig(F2 / "fig4_test_metrics_by_horizon.png", "RMSE, sMAPE and R² on the test set by horizon.")
D.fig(F2 / "fig5_error_by_lead_day.png", "Test sMAPE at each lead day k = 1…30.", 13)
D.fig(F2 / "fig6_actual_vs_forecast.png", "Actual visitors and 1-day-ahead forecasts of LSTM-PSO and LSTM-GA, test period.")
rows = []
for s in SITE_EN.values():
    for n in N2[:3]:
        g = S2[(S2.Site == s) & (S2.Model == n)].set_index("h")
        rows.append([s if n == N2[0] else "", n] + [f"{g.at[h, 'sMAPE']:.2f}" for h in HS] + [f"{g.at[h, 'R2']:.3f}" for h in (1, 30)])
D.table("Test-set sMAPE (%) and per-site R² by heritage site.", ["Site", "Model", "sMAPE h=1", "h=7", "h=14", "h=30",
                                                                 "R² h=1", "R² h=30"], rows,
        [3.0, 3.0, 1.7, 1.5, 1.5, 1.5, 1.6, 1.6], size=8)
D.h("4. Statistical significance (Diebold–Mariano)")
D.table("DM test p-values, LSTM-PSO vs LSTM-GA (test set).", ["Site", "h=1", "h=7", "h=14", "h=30"], piv(dm_pg),
        [4, 2.5, 2.5, 2.5, 2.5], note="(+) = PSO significantly more accurate at 5%; (−) = GA significantly more accurate.")
summ = [["LSTM-PSO vs LSTM-GA", pgw, pgl, 16 - pgw - pgl], ["LSTM-PSO vs LSTM default", pdw, pdl, 16 - pdw - pdl],
        ["LSTM-GA vs LSTM default", gdw, gdl, 16 - gdw - gdl]]
summ += [[f"{n} vs Seasonal Naive-7", w, l_, 16 - w - l_] for n, (_, w, l_) in zip(N2[:3], dm_sn2)]
D.table("Summary of DM tests over 16 cases (4 sites × 4 horizons).", ["Comparison", "A better", "B better", "No sig. difference"],
        summ, [7, 2.5, 2.5, 3.5])
D.h("5. Key findings")
t30 = T2[T2.h == 30].set_index("Model")
cp, cg, cd = (r2.at[n, "Mean (CV score)"] for n in ("LSTM-PSO", "LSTM-GA", "LSTM (default)"))
for s in [f"Under the same budget and initial population, PSO found a better configuration than GA "
          f"(CV sMAPE {cp:.2f}% vs {cg:.2f}%; default {cd:.2f}%). PSO reached its best value at evaluation "
          f"{int(tp.value.idxmin()) + 1}, GA at evaluation {int(tg.value.idxmin()) + 1}.",
          f"On the test set LSTM-PSO is more accurate than LSTM-GA at every horizon (sMAPE h = 30: "
          f"{t30.at['LSTM-PSO', 'sMAPE']:.2f}% vs {t30.at['LSTM-GA', 'sMAPE']:.2f}%; R² {t30.at['LSTM-PSO', 'R2']:.3f} vs "
          f"{t30.at['LSTM-GA', 'R2']:.3f}). DM: PSO better in {pgw}/16 cases, GA better in {pgl}/16.",
          f"Both optimisers improve on the library default (DM vs default: PSO {pdw}/16 wins, {pdl} losses; GA {gdw}/16 "
          f"wins, {gdl} losses).",
          f"The two optimisers sampled configurations of similar overall quality (mean CV sMAPE of the 60 evaluations "
          f"{dstat.at['PSO', 'mean']:.2f}% vs {dstat.at['GA', 'mean']:.2f}%), but PSO reached good regions sooner: "
          f"CV sMAPE ≤ 21% after {reach[21.0]['PSO']} evaluations (GA: {reach[21.0]['GA']}), and only PSO went below "
          f"20.5%."]:
    D.bullet(s)
D.save(P2 / "results_EN.docx")


# ====================================================================== 6. in tóm tắt
pd.set_option("display.width", 220)
print("=== BÀI 2 – test ===\n", T2.round(3).to_string(index=False))
print("\nCV:\n", cv2.round(3).to_string(index=False))
print(dstat.round(3).to_string(), "\nngưỡng:", reach)
print(f"DM PSO vs GA {pgw}/{pgl}; PSO vs default {pdw}/{pdl}; GA vs default {gdw}/{gdl}")
print("→", P2)

