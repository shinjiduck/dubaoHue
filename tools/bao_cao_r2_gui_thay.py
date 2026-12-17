"""Sinh báo cáo Word gửi GVHD: so sánh với bài DEFI 2026 trên cùng bộ ngày test, hai cách tính R².
Đọc results/so_sanh_bai_thay/so_sanh_r2.csv (do tools/so_sanh_r2_bai_thay.py tạo).
Chạy: backend/.venv/Scripts/python tools/bao_cao_r2_gui_thay.py
"""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
R = pd.read_csv(ROOT / "results/so_sanh_bai_thay/so_sanh_r2.csv")
R = R[R.che_do == "giữ mọi ngày"]          # bộ ô chung không có ngày bất thường → hai chế độ giống hệt nhau
OUT = ROOT / "docs" / "So_sanh_R2_bai_bao_DEFI_2026.docx"

HS = [1, 7, 14]
ROWS = [("Bài báo của thầy", "SeasonalNaive7", "Seasonal Naive-7"),
        ("Bài báo của thầy", "ARX-Ridge", "ARX-Ridge"),
        ("Bài báo của thầy", "LSTM", "LSTM"),
        ("Bài báo của thầy", "GRU", "GRU (mô hình đề xuất)"),
        ("Bài báo của thầy", "1D-CNN", "1D-CNN"),
        ("Bài báo của thầy", "Transformer", "Transformer"),
        ("Khóa luận", "TimesFM-3 [lich+sukien]", "TimesFM-3 + lịch + sự kiện"),
        ("Khóa luận", "Chronos-2 [lich+sukien]", "Chronos-2 + lịch + sự kiện"),
        ("Khóa luận", "NBEATSx [lich+sukien]", "NBEATSx + lịch + sự kiện"),
        ("Khóa luận", "TSMixerx [lich+sukien]", "TSMixerx + lịch + sự kiện"),
        ("Khóa luận", "TimesFM-3", "TimesFM-3 (không biến ngoài)")]


def v(ben, model, h, col):
    x = R[(R.ben == ben) & (R.model == model) & (R.horizon == h)][col]
    return float(x.iloc[0])


def fmt(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2))
sec.top_margin = sec.bottom_margin = Cm(2)
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(4)
st.paragraph_format.line_spacing = 1.15
for name, size in (("Heading 1", 14), ("Heading 2", 12.5), ("Title", 16)):
    s = doc.styles[name]
    s.font.name = "Times New Roman"
    s.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    s.font.size = Pt(size)
    s.font.bold = True
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.paragraph_format.space_before = Pt(10)
    s.paragraph_format.space_after = Pt(4)
    s.paragraph_format.keep_with_next = True


def para(text, bold=False, italic=False, align=None, size=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    return p


def rich(parts):
    """parts = [(văn bản, đậm?)]"""
    p = doc.add_paragraph()
    for t, b in parts:
        p.add_run(t).bold = b
    return p


def bullet(parts):
    p = doc.add_paragraph(style="List Bullet")
    for t, b in (parts if isinstance(parts, list) else [(parts, False)]):
        p.add_run(t).bold = b
    return p


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), color)
    tcPr.append(sh)


def table(header1, header2, body, widths, bold_rows=(), group_rows=()):
    """header1: [(chữ, số cột gộp)], header2: list chữ, body: list hàng."""
    ncol = len(header2)
    t = doc.add_table(rows=2 + len(body), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = 0
    for text, span in header1:
        cell = t.cell(0, c)
        if span > 1:
            cell = cell.merge(t.cell(0, c + span - 1))
        cell.text = text
        c += span
    for j, text in enumerate(header2):
        t.cell(1, j).text = text
    for i, row in enumerate(body):
        for j, text in enumerate(row):
            t.cell(2 + i, j).text = text
    # gộp ô cột đầu nếu hàng tiêu đề 1 và 2 trùng nhau
    if header1[0][1] == 1 and header2[0] == "":
        t.cell(0, 0).merge(t.cell(1, 0))
    for i, r in enumerate(t.rows):
        for j, cell in enumerate(r.cells):
            cell.width = widths[j]
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(10)
                    run.bold = i < 2 or (i - 2) in bold_rows
            if i < 2:
                shade(cell, "D9E2F3")
            elif (i - 2) in group_rows:
                shade(cell, "F2F2F2")
    return t


# ------------------------------------------------------------------ nội dung
doc.add_paragraph("So sánh kết quả khóa luận với bài báo DEFI 2026 trên cùng bộ ngày test – "
                  "hai cách tính R²", style="Title")
para("Người gửi: sinh viên thực hiện khóa luận dự báo lượng khách di tích Huế · Ngày 16/12/2026", italic=True, size=11)

para("Kính gửi thầy,")
para("Khi đối chiếu kết quả khóa luận với bài báo “Global GRU-Based Multi-Horizon Visitor Forecasting for Digital "
     "Heritage Management in Hue, Vietnam” (DEFI 2026, repo HOAHCE/Tourist-demand-forcasting), em thấy R² hai bên "
     "chênh nhau nhiều. Nguyên nhân là hai bên tính R² theo hai cách khác nhau, không phải do mô hình. Em xin báo cáo "
     "cách tính, phần kiểm chứng và kết quả so sánh trên cùng một bộ ngày test để thầy cho ý kiến.")

doc.add_heading("1. Hai cách tính R²", level=1)
para("R² = 1 − SSE / SST, trong đó SSE = Σ(y − ŷ)² và SST = Σ(y − ȳ)². Hai cách chỉ khác ở việc tính SST trên "
     "tập dữ liệu nào:")
bullet([("R² gộp: ", True), ("xếp dự báo của 4 di tích thành một cột (197 ngày × 4 di tích = 788 cặp mỗi chân trời) "
                             "rồi tính một R². Đây là cách bảng tổng hợp của bài báo dùng.", False)])
bullet([("R² riêng: ", True), ("tính R² cho từng di tích (ȳ là trung bình của chính di tích đó) rồi lấy trung bình "
                               "4 di tích. Đây là cách khóa luận dùng.", False)])
para("Vì Đại Nội đông gấp nhiều lần các lăng, SST của R² gộp chứa cả phần chênh lệch quy mô giữa các di tích. Phần này "
     "lớn hơn nhiều so với biến động theo ngày, nên R² gộp luôn cao hơn R² riêng. Ví dụ rõ nhất là Seasonal Naive-7 "
     f"(lặp lại số khách cùng thứ tuần trước): ở chân trời 1 ngày, R² gộp = {fmt(v('Khóa luận', 'SeasonalNaive7', 1, 'R2_gop'))}, "
     f"trong khi R² riêng của từng di tích đều âm (Đại Nội {fmt(v('Khóa luận', 'SeasonalNaive7', 1, 'R2_Đại Nội'))}, "
     f"Tự Đức {fmt(v('Khóa luận', 'SeasonalNaive7', 1, 'R2_Tự Đức'))}; trung bình "
     f"{fmt(v('Khóa luận', 'SeasonalNaive7', 1, 'R2_rieng_TB'))}), tức là kém hơn cả việc đoán bằng trung bình của "
     "từng di tích.")

doc.add_heading("2. Kiểm chứng", level=1)
para("Em tính lại từ file dự báo bài báo đã công bố (results/tables/predictions_test.csv, kịch bản model_only), không "
     "huấn luyện lại mô hình nào:")
bullet([("Tái lập đúng số trong bài: ", True),
        ("GRU có R² gộp " + " / ".join(fmt(v("Bài báo của thầy", "GRU", h, "R2_gop")) for h in HS) +
         " và RMSE gộp " + " / ".join(f"{v('Bài báo của thầy', 'GRU', h, 'RMSE_gop'):.0f}" for h in HS) +
         " ở chân trời 1 / 7 / 14 ngày (trung bình R² 3 mốc = " +
         fmt(sum(v("Bài báo của thầy", "GRU", h, "R2_gop") for h in HS) / 3) + "), khớp bảng kết quả của bài báo.", False)])
bullet([("Cùng bộ ngày chấm: ", True),
        ("em ghép dự báo hai bên theo (di tích, ngày đích, chân trời h), chấm đúng ngày thứ h như bài báo, chỉ giữ các "
         "ô hai bên cùng có: 788 ô mỗi chân trời. Seasonal Naive-7 của hai bên cho kết quả trùng khớp hoàn toàn, "
         "nghĩa là hai bên dùng cùng dữ liệu và cùng giá trị thực tế.", False)])

doc.add_heading("3. Kết quả trên cùng bộ ngày test (27/01–24/08/2026)", level=1)
para("Bảng 1. R² theo hai cách tính (càng cao càng tốt).", bold=True, size=11)
body, bold_rows, group_rows = [], [], []
for ben in ("Bài báo của thầy", "Khóa luận"):
    group_rows.append(len(body))
    body.append([ben] + [""] * 6)
    for b, m, label in [r for r in ROWS if r[0] == ben]:
        if m in ("GRU", "TimesFM-3 [lich+sukien]"):
            bold_rows.append(len(body))
        body.append(["   " + label] + [fmt(v(b, m, h, "R2_gop")) for h in HS] +
                    [fmt(v(b, m, h, "R2_rieng_TB")) for h in HS])
w = [Cm(5.8)] + [Cm(1.85)] * 6
table([("Mô hình", 1), ("R² gộp 4 di tích (cách bài báo)", 3), ("R² riêng, trung bình 4 di tích (cách khóa luận)", 3)],
      ["", "1 ngày", "7 ngày", "14 ngày", "1 ngày", "7 ngày", "14 ngày"], body, w, bold_rows, group_rows)
para("")
para("Bảng 2. sMAPE (%, trung bình 4 di tích) và RMSE gộp (khách/ngày) – càng thấp càng tốt.", bold=True, size=11)
body = []
for ben in ("Bài báo của thầy", "Khóa luận"):
    body.append([ben] + [""] * 6)
    for b, m, label in [r for r in ROWS if r[0] == ben]:
        body.append(["   " + label] + [fmt(v(b, m, h, "sMAPE_TB"), 2) for h in HS] +
                    [f"{v(b, m, h, 'RMSE_gop'):,.0f}".replace(",", ".") for h in HS])
table([("Mô hình", 1), ("sMAPE (%)", 3), ("RMSE gộp", 3)],
      ["", "1 ngày", "7 ngày", "14 ngày", "1 ngày", "7 ngày", "14 ngày"], body, w, bold_rows, group_rows)
para("")
para("Bảng 3. R² riêng từng di tích: GRU (bài báo) và TimesFM-3 + lịch + sự kiện (khóa luận).", bold=True, size=11)
sites = ["Đại Nội", "Khải Định", "Minh Mạng", "Tự Đức"]
body, group_rows2, bold2 = [], [], []
for s in sites:
    group_rows2.append(len(body))
    body.append([s] + [""] * 3)
    body.append(["   GRU (bài báo)"] + [fmt(v("Bài báo của thầy", "GRU", h, f"R2_{s}")) for h in HS])
    bold2.append(len(body))
    body.append(["   TimesFM-3 + lịch + sự kiện"] + [fmt(v("Khóa luận", "TimesFM-3 [lich+sukien]", h, f"R2_{s}"))
                                                     for h in HS])
table([("Di tích / mô hình", 1), ("R² riêng", 3)], ["", "1 ngày", "7 ngày", "14 ngày"], body,
      [Cm(6.5)] + [Cm(2.4)] * 3, bold2, group_rows2)

doc.add_heading("4. Nhận xét", level=1)
g = {h: v("Bài báo của thầy", "GRU", h, "R2_gop") for h in HS}
t = {h: v("Khóa luận", "TimesFM-3 [lich+sukien]", h, "R2_gop") for h in HS}
gr = {h: v("Bài báo của thầy", "GRU", h, "R2_rieng_TB") for h in HS}
tr = {h: v("Khóa luận", "TimesFM-3 [lich+sukien]", h, "R2_rieng_TB") for h in HS}
bullet([("Theo cả hai cách tính, ", False), ("TimesFM-3 + lịch + sự kiện có R² cao hơn GRU ở cả 3 chân trời", True),
        (f": R² gộp {fmt(t[1])} / {fmt(t[7])} / {fmt(t[14])} so với {fmt(g[1])} / {fmt(g[7])} / {fmt(g[14])}; "
         f"R² riêng {fmt(tr[1])} / {fmt(tr[7])} / {fmt(tr[14])} so với {fmt(gr[1])} / {fmt(gr[7])} / {fmt(gr[14])}. "
         "sMAPE và RMSE cho cùng kết luận (Bảng 2).", False)])
bullet("Chênh lệch giữa hai mô hình thể hiện rõ hơn ở R² riêng và ở chân trời xa, vì R² gộp bị nén gần 1 do chênh lệch "
       "quy mô giữa các di tích. Ở Lăng Tự Đức, R² của GRU là " +
       " / ".join(fmt(v("Bài báo của thầy", "GRU", h, "R2_Tự Đức")) for h in HS) + ", của TimesFM-3 là " +
       " / ".join(fmt(v("Khóa luận", "TimesFM-3 [lich+sukien]", h, "R2_Tự Đức")) for h in HS) + " (Bảng 3).")
bullet("R² gộp vẫn là một chỉ số hợp lệ, nhưng nó phản ánh nhiều khả năng phân biệt quy mô các di tích hơn là độ chính "
       "xác theo ngày (Seasonal Naive-7 được 0,67 dù kém hơn trung bình ở mọi di tích). Em đề xuất khóa luận báo "
       "R² riêng từng di tích làm chỉ số chính, kèm R² gộp để đối chiếu với bài báo, và ghi rõ cách tính.")

doc.add_heading("5. Những điểm khác nhau còn lại giữa hai thiết kế", level=1)
para("Để thầy đánh giá mức công bằng của phép so sánh:")
bullet([("Dữ liệu học: ", True), ("khóa luận học tới ngày đầu tập chấm − 30 ngày, tham số giữ cố định khi trượt qua tập "
                                  "chấm (chặt hơn); bài báo học lại trên train + validation.", False)])
bullet([("Mô hình: ", True), ("TimesFM-3, Chronos-2 là mô hình nền tảng dùng zero-shot (đã huấn luyện sẵn trên kho chuỗi "
                              "thời gian lớn, không học lại trên dữ liệu Huế). NBEATSx, TSMixerx tối ưu siêu tham số "
                              "bằng BO, trung bình 5 seed.", False)])
bullet([("Biến đầu vào: ", True), ("khóa luận dùng 17 biến lịch + 3 cờ sự kiện biết trước (nghỉ lễ, miễn vé, lễ hội); "
                                   "bài báo dùng 17 biến lịch và học chung 4 di tích.", False)])
bullet([("Chân trời: ", True), ("khóa luận dự báo 1–30 ngày; ở báo cáo này em chấm đúng ngày thứ 1, 7, 14 để khớp bài báo.",
                                False)])
bullet([("Kiểm định: ", True), ("em chưa chạy kiểm định Diebold–Mariano giữa hai bên; nếu thầy thấy cần, em sẽ bổ sung.",
                                False)])

doc.add_heading("6. Em xin ý kiến thầy", level=1)
bullet("Trong khóa luận, em báo R² riêng từng di tích làm chỉ số chính và R² gộp để đối chiếu với bài báo có được không ạ?")
bullet("Em có nên đưa phần so sánh trên cùng bộ ngày test này vào khóa luận (mục so sánh với nghiên cứu trước) không ạ?")
para("Mã tính lại: tools/so_sanh_r2_bai_thay.py; số liệu đầy đủ: results/so_sanh_bai_thay/so_sanh_r2.csv.", italic=True,
     size=10.5)
para("Em cảm ơn thầy.")

doc.save(OUT)
print("Đã ghi", OUT)
