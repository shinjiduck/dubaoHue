"""Báo cáo tối ưu siêu tham số 3 vòng (BO v1 → BO v2 → PSO) so với mặc định – TÍNH LẠI từ file gốc.

Nguồn (kết quả chạy trên GPU, đã tải về results/_tu_gpu*, results/_tu_gpu_v2):
  điểm 4 fold : *_best.json của bo_cv_expanding (BO v1), bo_cv_expanding_v2 (BO v2), pso_cv_expanding_v2 (PSO),
                fm_cv_expanding (tuỳ chọn dự báo TimesFM-3/Chronos-2)
  dự báo test : sota_gpu_macdinh (mặc định), sota_gpu_cv_expanding (BO v1), sota_gpu_v2 (BO v2 + FM tối ưu),
                sota_gpu_pso (PSO)
Chỉ số tính lại bằng tools/xuat_ket_qua.py (giống Cell 11 notebook + R²/RMSE gộp); DM bằng core.metrics.dm_test.
Ra: docs/Bao_cao_toi_uu_3_vong.docx, results/ket_qua_viet_bai/toi_uu_3_vong.xlsx
Chạy: backend/.venv/Scripts/python tools/bao_cao_toi_uu_3_vong.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xuat_ket_qua as xk  # noqa: E402  (nạp dữ liệu, hàm chỉ số)
from core.metrics import dm_test  # noqa: E402

from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

ROOT = xk.ROOT
G1, G2 = ROOT / "results/_tu_gpu/results", ROOT / "results/_tu_gpu_v2/results"
EVAL = {"Mặc định": G1 / "sota_gpu_macdinh", "BO v1": G1 / "sota_gpu_cv_expanding",
        "BO v2": G2 / "sota_gpu_v2", "PSO": G2 / "sota_gpu_pso"}
CVDIR = {"BO v1": G1 / "bo_cv_expanding", "BO v2": G2 / "bo_cv_expanding_v2", "PSO": G2 / "pso_cv_expanding_v2",
         "FM": G2 / "fm_cv_expanding"}
ROUNDS = ["Mặc định", "BO v1", "BO v2", "PSO"]
NF = ["PatchTST", "iTransformer", "TimeMixer", "TimeXer", "TSMixerx", "NHITS", "NBEATSx"]
FM = ["TimesFM-3", "Chronos-2"]
NO_EXOG = {"PatchTST", "TimeMixer"}
BAI = [(m, e) for m in NF for e in (["goc"] if m in NO_EXOG else ["goc", "lich+sukien"])]
FMBAI = [(m, e) for m in FM for e in ("goc", "lich+sukien")]
HS = xk.HORIZONS
EXN = {"goc": "gốc", "lich+sukien": "lịch+sự kiện"}
OUTX = ROOT / "results/ket_qua_viet_bai/toi_uu_3_vong.xlsx"
OUTD = ROOT / "docs/Bao_cao_toi_uu_3_vong.docx"

# ------------------------------------------------------------------ 1. điểm 4 fold
CV = {}                      # (vòng, mô hình, cấu hình) → danh sách sMAPE 4 fold
PARAMS = {}
for rnd, d in CVDIR.items():
    for f in d.glob("*_best.json"):
        b = json.loads(f.read_text(encoding="utf-8"))
        m, e = b["key"].split("|")[:2]
        if rnd == "FM":
            CV[("Mặc định", m, e)] = b["default_fold_smape"]
            CV[("Tối ưu tuỳ chọn", m, e)] = b["fold_smape"]
        else:
            CV[(rnd, m, e)] = b["fold_smape"]
            if rnd == "BO v2":                     # mặc định viết theo không gian v2 = mặc định thư viện
                CV[("Mặc định", m, e)] = b["default_fold_smape"]
        PARAMS[(rnd, m, e)] = b.get("params")
cvm = {k: float(np.mean(v)) for k, v in CV.items()}

# ------------------------------------------------------------------ 2. dự báo test → chỉ số
fcs = []
for rnd, d in EVAL.items():
    f = pd.read_csv(d / "forecasts.csv.gz", parse_dates=["ds", "cutoff"])
    f = f[(f.split == "test") & ~f.abnormal.astype(bool) & f.yhat.notna()]
    f = f[f.exog.isin(["goc", "lich+sukien"])]
    if rnd == "BO v2":                              # đợt này chấm TimesFM/Chronos với tuỳ chọn dự báo đã tối ưu
        f.loc[f.model.isin(FM), "nguon_fm"] = "Tối ưu tuỳ chọn"
    fcs.append(f.assign(nguon=rnd))
FC = pd.concat(fcs, ignore_index=True)
FC.loc[FC.model.isin(FM) & (FC.nguon == "BO v2"), "nguon"] = "Tối ưu tuỳ chọn"
FC = FC[~(FC.model.isin(FM) & FC.nguon.isin(["BO v1", "PSO"]))]     # BO v1 chấm FM mặc định (trùng) – bỏ
MET, SITE = xk.table(FC, "1..h")
METD, _ = xk.table(FC, "ngày h")


def met(rnd, m, e, h, col, T=None):
    T = MET if T is None else T
    x = T[(T.nguon == rnd) & (T.model == m) & (T.exog == e) & (T.h == h)][col]
    return float(x.iloc[0]) if len(x) else np.nan


# ------------------------------------------------------------------ 3. DM: vòng tối ưu so với mặc định, BO v2 so với PSO
def window_loss(g, h):
    x = g[g.horizon <= h].assign(e=lambda d: (d.actual - d.yhat).abs())
    a = x.groupby("cutoff").e.agg(["mean", "size"])
    return a.loc[a["size"] == h, "mean"]


def dm_count(r1, r2, m, e):
    """Số ô (4 di tích × 4 chân trời) r1 thắng / thua r2 có ý nghĩa 5%."""
    g1 = FC[(FC.nguon == r1) & (FC.model == m) & (FC.exog == e)]
    g2 = FC[(FC.nguon == r2) & (FC.model == m) & (FC.exog == e)]
    if g1.empty or g2.empty:
        return None
    w = lo = 0
    for s in xk.Y.columns:
        for h in HS:
            a, b = window_loss(g1[g1.unique_id == s], h), window_loss(g2[g2.unique_id == s], h)
            a, b = a.align(b, join="inner")
            st, p = dm_test(np.zeros(len(a)), a.values, b.values, h)
            w += int(st < 0 and p < .05)
            lo += int(st > 0 and p < .05)
    return w, lo


DM = []
for m, e in BAI:
    row = {"model": m, "exog": e}
    for r in ("BO v1", "BO v2", "PSO"):
        row[f"{r} vs mặc định"] = dm_count(r, "Mặc định", m, e)
    row["BO v2 vs PSO"] = dm_count("BO v2", "PSO", m, e)
    DM.append(row)
for m, e in FMBAI:
    DM.append({"model": m, "exog": e, "Tối ưu tuỳ chọn vs mặc định": dm_count("Tối ưu tuỳ chọn", "Mặc định", m, e)})
DM = pd.DataFrame(DM)

# ------------------------------------------------------------------ 4. chọn vòng theo 4 fold
SEL = []
for m, e in BAI + FMBAI:
    cands = ROUNDS if (m, e) in BAI else ["Mặc định", "Tối ưu tuỳ chọn"]
    sc = {r: cvm.get((r, m, e)) for r in cands if cvm.get((r, m, e)) is not None}
    best = min(sc, key=sc.get)
    SEL.append({"model": m, "exog": e, "vong_chon": best, "cv_chon": sc[best], **{f"cv_{r}": v for r, v in sc.items()}})
SEL = pd.DataFrame(SEL)

# ------------------------------------------------------------------ Excel
with pd.ExcelWriter(OUTX) as xw:
    pd.DataFrame([{"vong": k[0], "model": k[1], "exog": k[2], "fold_Tet": v[0], "fold_30_4": v[1], "fold_he": v[2],
                   "fold_lu_dong": v[3], "TB_4_fold": np.mean(v)} for k, v in CV.items()]) \
        .sort_values(["model", "exog", "vong"]).to_excel(xw, sheet_name="CV_4_fold", index=False)
    MET.to_excel(xw, sheet_name="Test_1..h", index=False)
    METD.to_excel(xw, sheet_name="Test_ngay_h", index=False)
    SITE.to_excel(xw, sheet_name="Test_tung_di_tich", index=False)
    DM.astype(str).to_excel(xw, sheet_name="DM", index=False)
    SEL.to_excel(xw, sheet_name="Chon_theo_4_fold", index=False)
    pd.DataFrame([{"vong": k[0], "model": k[1], "exog": k[2], "params": json.dumps(v, ensure_ascii=False)}
                  for k, v in PARAMS.items()]).to_excel(xw, sheet_name="Tham_so", index=False)
print("Đã ghi", OUTX)

# ------------------------------------------------------------------ Word
f2 = lambda x: "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}".replace(".", ",")  # noqa
f3 = lambda x: "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}".replace(".", ",")  # noqa

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2)
sec.top_margin = sec.bottom_margin = Cm(2)
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(4)
st.paragraph_format.line_spacing = 1.15
for nm, size in (("Heading 1", 14), ("Heading 2", 12.5), ("Title", 16)):
    s = doc.styles[nm]
    s.font.name = "Times New Roman"
    rf = s.element.rPr.rFonts
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), "Times New Roman")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    s.font.size = Pt(size)
    s.font.bold = True
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.paragraph_format.space_before = Pt(10)
    s.paragraph_format.space_after = Pt(4)
    s.paragraph_format.keep_with_next = True


def para(text, bold=False, italic=False, size=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    return p


def bullet(parts):
    p = doc.add_paragraph(style="List Bullet")
    for t, b in (parts if isinstance(parts, list) else [(parts, False)]):
        p.add_run(t).bold = b
    return p


def caption(text):
    p = para(text, bold=True, size=11)
    p.paragraph_format.keep_with_next = True
    return p


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), color)
    tcPr.append(sh)


def table(header, body, widths, bold_cells=(), group_rows=(), size=9.5, header2=None):
    nh = 2 if header2 else 1
    t = doc.add_table(rows=nh + len(body), cols=len(widths))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    if header2:
        c = 0
        for text, span in header:
            cell = t.cell(0, c)
            if span > 1:
                cell = cell.merge(t.cell(0, c + span - 1))
            cell.text = text
            c += span
        for j, text in enumerate(header2):
            t.cell(1, j).text = text
        t.cell(0, 0).merge(t.cell(1, 0))
    else:
        for j, text in enumerate(header):
            t.cell(0, j).text = text
    for i, row in enumerate(body):
        for j, text in enumerate(row):
            t.cell(nh + i, j).text = text
    for i, r in enumerate(t.rows):
        r.cells[0]._tc.get_or_add_tcPr()
        trPr = r._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trPr.append(cs)
        for j, cell in enumerate(r.cells):
            cell.width = widths[j]
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(size)
                    run.bold = i < nh or (i - nh, j) in bold_cells
            if i < nh:
                shade(cell, "D9E2F3")
            elif (i - nh) in group_rows:
                shade(cell, "F2F2F2")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def name(m, e):
    return f"{m} [{EXN[e]}]"


# ---- số liệu dùng trong lời văn
best_bai = SEL.loc[SEL.cv_chon.idxmin()]
tf = ("Tối ưu tuỳ chọn", "TimesFM-3", "lich+sukien")
nf_best = SEL[SEL.model.isin(NF)].sort_values("cv_chon").iloc[0]
n_imp = {r: sum(cvm.get((r, m, e), np.inf) < cvm.get(("Mặc định", m, e), np.inf) for m, e in BAI) for r in ROUNDS[1:]}

doc.add_paragraph("Báo cáo tối ưu siêu tham số: 3 vòng (BO v1 → BO v2 → PSO) so với mặc định", style="Title")
para("Dự báo lượng khách 4 di tích Huế · Số liệu tính lại ngày 16/12/2026 từ file dự báo và file điểm gốc", italic=True,
     size=11)

doc.add_heading("Tóm tắt", level=1)
bullet([("Ba vòng tối ưu ", False), ("đều cải thiện điểm 4 fold so với mặc định ở gần hết các bài", True),
        (f": BO v1 tốt hơn mặc định {n_imp['BO v1']}/{len(BAI)} bài, BO v2 {n_imp['BO v2']}/{len(BAI)}, "
         f"PSO {n_imp['PSO']}/{len(BAI)} (bài = mô hình × cấu hình biến).", False)])
bullet([("Theo điểm 4 fold, mô hình tốt nhất là ", False), (name("TimesFM-3", "lich+sukien"), True),
        (f" với tuỳ chọn dự báo tối ưu ({f2(cvm[tf])}%). Mô hình neuralforecast tốt nhất là "
         f"{name(nf_best.model, nf_best.exog)} ({nf_best.vong_chon}, {f2(nf_best.cv_chon)}%).", False)])
bullet([("Trên test (Bảng 4), ", False),
        (f"TimesFM-3 [lịch+sự kiện] đạt sMAPE {f2(met('Tối ưu tuỳ chọn', 'TimesFM-3', 'lich+sukien', 1, 'sMAPE'))} / "
         f"{f2(met('Tối ưu tuỳ chọn', 'TimesFM-3', 'lich+sukien', 7, 'sMAPE'))} / "
         f"{f2(met('Tối ưu tuỳ chọn', 'TimesFM-3', 'lich+sukien', 14, 'sMAPE'))} / "
         f"{f2(met('Tối ưu tuỳ chọn', 'TimesFM-3', 'lich+sukien', 30, 'sMAPE'))}% ở 1 / 7 / 14 / 30 ngày, "
         f"R² riêng {f3(met('Tối ưu tuỳ chọn', 'TimesFM-3', 'lich+sukien', 1, 'R2'))}–"
         f"{f3(met('Tối ưu tuỳ chọn', 'TimesFM-3', 'lich+sukien', 30, 'R2'))}, R² gộp "
         f"{f3(met('Tối ưu tuỳ chọn', 'TimesFM-3', 'lich+sukien', 30, 'R2_gop'))}–"
         f"{f3(met('Tối ưu tuỳ chọn', 'TimesFM-3', 'lich+sukien', 1, 'R2_gop'))}.", True)])
bullet("Tối ưu giúp nhiều nhất ở chân trời xa và ở NBEATSx, NHITS. BO v2 và PSO gần ngang nhau (Bảng 6).")

doc.add_heading("1. Giao thức chung của cả 3 vòng", level=1)
bullet([("Hàm mục tiêu: ", True), ("sMAPE trung bình 4 fold theo thời gian, chấm dự báo các ngày 1…30, 1/3 số ngày gốc: "
                                   "Tết 2025 (01/11/2024–28/02/2025), 30/4–đầu hè (03–06/2025), hè (07–09/2025), "
                                   "lũ–đông (10/2025–26/01/2026). Không trộn năm; tập test (27/01–24/08/2026) không "
                                   "bao giờ được dùng khi tối ưu.", False)])
bullet([("Chống rò rỉ: ", True), ("mỗi fold học dữ liệu tới ngày đầu fold − 30 ngày, chuẩn hoá chỉ trên dữ liệu học; "
                                  "phép thử nhiễu (sửa dữ liệu sau ngày gốc → dự báo không đổi) chạy trước mỗi lần tối "
                                  "ưu: đạt ở mọi bài.", False)])
bullet([("Chấm cuối: ", True), ("bộ tham số tốt nhất của mỗi vòng được học lại trên train + validation (tới ngày đầu "
                                "test − 30) rồi dự báo cuốn chiếu qua tập test.", False)])
bullet([("Chỉ số: ", True), ("MAE, MSE, RMSE, MAPE, sMAPE, R², MASE tính riêng từng di tích rồi lấy trung bình 4 di "
                             "tích; thêm R² gộp và RMSE gộp (xếp 4 di tích thành một cột, cách bài DEFI 2026). Chân "
                             "trời h = trung bình sai số các ngày 1…h. Ngày bất thường không tính.", False)])

doc.add_heading("2. Ba vòng tối ưu", level=1)
caption("Bảng 1. Thiết kế từng vòng.")
table(["Vòng", "Thuật toán", "Không gian tìm kiếm", "Ngân sách", "Seed khi chấm test"],
      [["Mặc định", "–", "Tham số mặc định của thư viện", "–", "1 seed"],
       ["Vòng 1: BO v1 (12/12)", "Bayesian Optimization (Optuna TPE)",
        "input_size, learning_rate, max_steps, batch_size, scaler + vài tham số kiến trúc", "50 lần thử", "1 seed"],
       ["Vòng 2: BO v2 (13/12)", "Bayesian Optimization (Optuna TPE)",
        "Mở rộng: thêm windows_batch_size, hàm mất mát (MAE/Huber/MSE), lịch giảm learning rate, tham số kiến trúc "
        "riêng từng mô hình", "60 lần thử", "5 seed (trung bình dự báo)"],
       ["Vòng 3: PSO (13–14/12)", "Particle Swarm Optimization (10 hạt, hệ số co Clerc–Kennedy)",
        "Giống hệt BO v2", "60 lần học", "5 seed"],
       ["TimesFM-3, Chronos-2", "Thử hết / TPE", "Tuỳ chọn dự báo: log1p, độ dài lịch sử, cross-learning, "
        "chuẩn hoá… (mô hình zero-shot, không học lại)", "≤ 30", "–"]],
      [Cm(3.3), Cm(3.4), Cm(5.6), Cm(2.0), Cm(2.7)], size=9.5)
para("Lần thử đầu tiên của mọi vòng là bộ mặc định, nên điểm 4 fold của một vòng không bao giờ kém mặc định. BO v1 "
     "dò batch_size, nhưng tham số này vô ích với neuralforecast (bằng số chuỗi); BO v2 thay bằng windows_batch_size. "
     "PSO dùng đúng không gian và ngân sách của BO v2, chỉ khác cách chọn bộ tham số tiếp theo.", size=11)

doc.add_heading("3. Điểm 4 fold (dùng để chọn)", level=1)
caption("Bảng 2. sMAPE (%) trung bình 4 fold. In đậm: tốt nhất của từng bài.")
body, bold = [], []
for i, (m, e) in enumerate(BAI):
    vals = [cvm.get((r, m, e)) for r in ROUNDS]
    k = int(np.nanargmin([v if v is not None else np.nan for v in vals]))
    bold.append((i, 1 + k))
    body.append([name(m, e)] + [f2(v) for v in vals])
table(["Mô hình [cấu hình]"] + ROUNDS, body, [Cm(6.0)] + [Cm(2.7)] * 4, bold)
caption("Bảng 3. Mô hình nền tảng: sMAPE (%) trung bình 4 fold.")
body, bold = [], []
for i, (m, e) in enumerate(FMBAI):
    a, b = cvm.get(("Mặc định", m, e)), cvm.get(("Tối ưu tuỳ chọn", m, e))
    bold.append((i, 1 if a <= b else 2))
    p = PARAMS.get(("FM", m, e)) or {}
    body.append([name(m, e), f2(a), f2(b), ", ".join(f"{k}={v}" for k, v in p.items())])
table(["Mô hình [cấu hình]", "Mặc định", "Tối ưu tuỳ chọn", "Tuỳ chọn được chọn"], body,
      [Cm(5.2), Cm(2.3), Cm(2.6), Cm(6.9)], bold, size=9)

doc.add_heading("4. Kết quả trên tập test", level=1)
caption("Bảng 4. sMAPE (%) test theo vòng, ghi 1 / 7 / 14 / 30 ngày. In đậm: vòng được chọn theo 4 fold.")
body, bold = [], []
for i, (m, e) in enumerate(BAI):
    sel = SEL[(SEL.model == m) & (SEL.exog == e)].vong_chon.iloc[0]
    bold.append((i, 1 + ROUNDS.index(sel)))
    body.append([name(m, e)] + [" / ".join(f2(met(r, m, e, h, "sMAPE")).replace("–", "") or "–" for h in HS)
                                if not np.isnan(met(r, m, e, 1, "sMAPE")) else "–" for r in ROUNDS])
for m, e in FMBAI:
    sel = SEL[(SEL.model == m) & (SEL.exog == e)].vong_chon.iloc[0]
    i = len(body)
    vals = {r: " / ".join(f2(met(r, m, e, h, "sMAPE")) for h in HS) for r in ("Mặc định", "Tối ưu tuỳ chọn")}
    body.append([name(m, e), vals["Mặc định"], "–", vals["Tối ưu tuỳ chọn"] + " (tuỳ chọn)", "–"])
    bold.append((i, 1 if sel == "Mặc định" else 3))
i = len(body)
body.append(["Seasonal Naive-7 (mốc)", " / ".join(f2(met("Mặc định", "SeasonalNaive7", "goc", h, "sMAPE")) for h in HS),
             "", "", ""])
table(["Mô hình [cấu hình]"] + ROUNDS, body, [Cm(4.4)] + [Cm(3.15)] * 4, bold, size=8.5)
para("Mặc định và BO v1 chấm với 1 seed, BO v2 và PSO với 5 seed (trung bình dự báo). Vì vậy so BO v2/PSO với mặc "
     "định/BO v1 có lẫn cả hiệu ứng trung bình seed (thường giảm sai số vài phần mười điểm).", size=10.5, italic=True)

caption("Bảng 5. Kết quả test của bộ tham số được chọn theo 4 fold (đủ chỉ số; ghi 1 / 7 / 14 / 30 ngày).")
order = SEL.assign(t=[met(r, m, e, 30, "sMAPE") for r, m, e in zip(SEL.vong_chon, SEL.model, SEL.exog)]) \
    .sort_values("cv_chon")
body = []
for _, r in order.iterrows():
    def q(col, fmt):
        return " / ".join(fmt(met(r.vong_chon, r.model, r.exog, h, col)) for h in HS)
    body.append([f"{name(r.model, r.exog)}\n({r.vong_chon}; 4 fold {f2(r.cv_chon)})", q("sMAPE", f2),
                 q("MAE", lambda x: f"{x:,.0f}".replace(",", ".")), q("RMSE", lambda x: f"{x:,.0f}".replace(",", ".")),
                 q("MAPE", f2), q("R2", lambda x: f"{x:.2f}".replace(".", ",")),
                 q("R2_gop", lambda x: f"{x:.2f}".replace(".", ","))])
body.append(["Seasonal Naive-7 (mốc)"] + [" / ".join(
    (f2 if c in ("sMAPE", "MAPE") else (lambda x: f"{x:,.0f}".replace(",", ".")) if c in ("MAE", "RMSE")
     else (lambda x: f"{x:.2f}".replace(".", ",")))(met("Mặc định", "SeasonalNaive7", "goc", h, c)) for h in HS)
    for c in ("sMAPE", "MAE", "RMSE", "MAPE", "R2", "R2_gop")])
table(["Mô hình (vòng chọn)", "sMAPE (%)", "MAE", "RMSE", "MAPE (%)", "R² riêng", "R² gộp"], body,
      [Cm(4.1), Cm(2.4), Cm(2.15), Cm(2.15), Cm(2.4), Cm(1.9), Cm(1.9)], size=7.5)
para("MSE = RMSE² (có đủ trong file Excel kèm theo, cùng MASE và kết quả từng di tích). R² riêng: trung bình R² của "
     "4 di tích; R² gộp: một R² trên 4 di tích xếp chung (cách bài DEFI 2026).", size=10.5, italic=True)

doc.add_heading("5. Kiểm định Diebold–Mariano trên test", level=1)
caption("Bảng 6. Số ô (4 di tích × 4 chân trời = 16) thắng / thua có ý nghĩa 5%.")
body = []
for _, r in DM.iterrows():
    if r.model in FM:
        continue
    cell = lambda v: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v[0]} / {v[1]}"  # noqa
    body.append([name(r.model, r.exog)] + [cell(r[c]) for c in
                                           ("BO v1 vs mặc định", "BO v2 vs mặc định", "PSO vs mặc định", "BO v2 vs PSO")])
for _, r in DM[DM.model.isin(FM)].iterrows():
    v = r["Tối ưu tuỳ chọn vs mặc định"]
    body.append([name(r.model, r.exog) + " (tuỳ chọn vs mặc định)", f"{v[0]} / {v[1]}", "", "", ""])
table(["Mô hình [cấu hình]", "BO v1 vs mặc định", "BO v2 vs mặc định", "PSO vs mặc định", "BO v2 vs PSO"], body,
      [Cm(6.2), Cm(2.6), Cm(2.6), Cm(2.6), Cm(2.6)], size=9)
tot = {c: (sum(v[0] for v in DM[c] if isinstance(v, tuple)), sum(v[1] for v in DM[c] if isinstance(v, tuple)))
       for c in ("BO v1 vs mặc định", "BO v2 vs mặc định", "PSO vs mặc định", "BO v2 vs PSO")}
para("Kiểm định trên chuỗi sai số tuyệt đối trung bình các ngày 1…h theo ngày gốc (phương sai Newey–West, hiệu chỉnh "
     "HLN). Tổng cộng (" + str(len(BAI)) + " bài × 16 ô): " +
     "; ".join(f"{c}: thắng {w}, thua {lo}" for c, (w, lo) in tot.items()) + ".", size=10.5)

doc.add_heading("6. Nhận xét", level=1)
bullet("Cả ba vòng đều tìm được bộ tham số tốt hơn mặc định trên 4 fold ở hầu hết các bài; mức lợi lớn nhất ở "
       "NBEATSx, NHITS và ở chân trời 14–30 ngày.")
w2, l2 = tot["BO v2 vs PSO"]
bullet(f"BO v2 và PSO dùng cùng không gian, cùng ngân sách và cho kết quả gần nhau: trên {len(BAI) * 16} ô, BO v2 thắng "
       f"{w2}, thua {l2}, còn lại không khác biệt có ý nghĩa (Bảng 6). BO nhỉnh hơn ở cấu hình gốc của TSMixerx, "
       "PatchTST, iTransformer; PSO nhỉnh hơn ở TimeXer [gốc] và iTransformer [lịch+sự kiện]. Chọn không gian tìm "
       "kiếm quan trọng hơn chọn thuật toán.")
bullet("Tối ưu theo 4 fold không phải lúc nào cũng giúp trên test: iTransformer [gốc] và TSMixerx [gốc] sau tối ưu "
       "thua mặc định ở 2–4/16 ô, TimeMixer [gốc] không đổi. Lý do: 4 fold là dữ liệu 2024–2025, còn test 2026 có "
       "mức khách cao hơn. Với các mô hình mạnh (NBEATSx, NHITS, TimeXer [lịch+sự kiện]) tối ưu thắng mặc định ở "
       "8–16/16 ô, không thua ô nào.")
bullet("Tối ưu không thu hẹp được khoảng cách giữa mô hình neuralforecast và mô hình nền tảng: TimesFM-3, Chronos-2 với "
       "biến lịch + sự kiện vẫn tốt nhất ở mọi chân trời.")

doc.add_heading("7. Việc tiếp theo", level=1)
bullet("BO v3 (không gian rộng hơn, 100 lần thử, 1 seed) theo góp ý của thầy; chấm cuối 5 seed khi đã ổn định.")
bullet("GRU tối ưu bằng PSO (đang chạy) để so trực tiếp với GRU của bài DEFI 2026 dưới cùng giao thức.")
bullet("Biến lịch mở rộng (âm lịch, nghỉ hè, ngày cầu nối) và dự báo thời tiết GFS cho mô hình nền tảng (đang chờ kết "
       "quả từ máy GPU).")
para("Số liệu đầy đủ (từng fold, từng di tích, cả hai cách đặt chân trời, tham số được chọn): "
     "results/ket_qua_viet_bai/toi_uu_3_vong.xlsx. Mã tính lại: tools/bao_cao_toi_uu_3_vong.py.", italic=True, size=10)
doc.save(OUTD)
print("Đã ghi", OUTD)
print(SEL.to_string())
print(DM.to_string())
print(tot)
