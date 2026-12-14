"""So A1: dự báo TỔNG (tong) với TÁCH nội địa + quốc tế rồi cộng (ndqt), trên 4 fold theo thời gian (không nhìn test).
Đọc *_best.json của bo_tuning (lấy lần thử đầu = bộ mặc định) và fm_tuning (mặc định + tuỳ chọn tốt nhất).
Chạy: python gpu/so_sanh_a1.py   (từ thư mục repo)"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
SRC = {"tong": (R / "bo_cv_expanding_v3", R / "fm_cv_expanding_a1_tong"),
       "ndqt": (R / "bo_cv_expanding_v3_ndqt", R / "fm_cv_expanding_a1_ndqt")}


def load(sp):
    bo, fm = SRC[sp]
    out = {}
    for f in sorted(bo.glob("*_best.json")):
        b = json.loads(f.read_text(encoding="utf-8"))
        out[b["key"] + " (mặc định)"] = b["default_fold_smape"]
    for f in sorted(fm.glob("*_best.json")):
        b = json.loads(f.read_text(encoding="utf-8"))
        out[b["key"] + " (mặc định)"] = b["default_fold_smape"]
        out[b["key"] + " (tuỳ chọn tốt nhất)"] = b["fold_smape"]
    return out


T, N = load("tong"), load("ndqt")
mean = lambda x: sum(x) / len(x)  # noqa: E731
print("sMAPE (%) trung bình 4 fold [Tết 2025 | 30/4–đầu hè | hè | lũ–đông]; âm = tách nội địa/quốc tế tốt hơn\n")
print(f"{'bài':42s} {'tong':>7s} {'ndqt':>7s} {'chênh':>7s}  fold thắng (ndqt < tong)")
win = 0
for k in sorted(set(T) | set(N)):
    if k not in T or k not in N:
        print(f"{k:42s} thiếu kết quả ({'tong' if k not in T else 'ndqt'})")
        continue
    t, n = T[k], N[k]
    w = sum(b < a for a, b in zip(t, n))
    win += mean(n) < mean(t)
    print(f"{k:42s} {mean(t):7.2f} {mean(n):7.2f} {mean(n) - mean(t):+7.2f}  {w}/4   "
          f"tong {[round(x, 1) for x in t]}  ndqt {[round(x, 1) for x in n]}")
print(f"\nndqt tốt hơn ở {win}/{len(set(T) & set(N))} bài (theo trung bình 4 fold).")
