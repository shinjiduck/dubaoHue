"""So A2/A3: lich2+sukien (lịch mở rộng) với lich+sukien, trên 4 fold theo thời gian (không nhìn test).
Đọc *_best.json của bo_tuning (lần thử đầu = mặc định) ở results/bo_a2 và fm_tuning ở results/fm_a2.
Chạy: python gpu/so_sanh_a2.py   (từ thư mục repo)
Dùng chung cho bước khác: python gpu/so_sanh_a2.py <cấu hình cũ> <cấu hình mới> <thư mục BO> <thư mục FM>
  vd. thời tiết: python gpu/so_sanh_a2.py lich+sukien lich+sukien+tt - fm_tt   (- = không có phần neuralforecast)"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
OLD, NEW, BO_DIR, FM_DIR = (sys.argv[1:5] if len(sys.argv) > 4 else ["lich+sukien", "lich2+sukien", "bo_a2", "fm_a2"])


def load():
    out = {}
    for f in sorted((R / BO_DIR).glob("*_best.json")):
        b = json.loads(f.read_text(encoding="utf-8"))
        m, ex = b["key"].split("|")[:2]
        out[(m + " (mặc định)", ex)] = b["default_fold_smape"]
    for f in sorted((R / FM_DIR).glob("*_best.json")):
        b = json.loads(f.read_text(encoding="utf-8"))
        m, ex = b["key"].split("|")[:2]
        out[(m + " (mặc định)", ex)] = b["default_fold_smape"]
        out[(m + " (tuỳ chọn tốt nhất)", ex)] = b["fold_smape"]
    return out


D = load()
mean = lambda x: sum(x) / len(x)  # noqa: E731
print(f"sMAPE (%) trung bình 4 fold [Tết 2025 | 30/4–đầu hè | hè | lũ–đông]; âm = {NEW} tốt hơn\n")
print(f"{'bài':36s} {OLD:>12s} {NEW:>13s} {'chênh':>7s}  fold thắng")
win = n = 0
for name in sorted({k[0] for k in D}):
    a, b = D.get((name, OLD)), D.get((name, NEW))
    if not a or not b:
        continue
    n += 1
    win += mean(b) < mean(a)
    print(f"{name:36s} {mean(a):12.2f} {mean(b):13.2f} {mean(b) - mean(a):+7.2f}  {sum(y < x for x, y in zip(a, b))}/4   "
          f"cũ {[round(x, 1) for x in a]}  mới {[round(x, 1) for x in b]}")
print(f"\n{NEW} tốt hơn {OLD} ở {win}/{n} bài (theo trung bình 4 fold).")
