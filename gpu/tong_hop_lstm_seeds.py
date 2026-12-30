"""BÀI 2: tổng hợp PSO so với GA trên LSTM qua nhiều seed tối ưu (kết quả của gpu/run_lstm_seeds.sh).
  python gpu/tong_hop_lstm_seeds.py results/lstm_gpu                 bảng 4 fold, chi phí, test
  python gpu/tong_hop_lstm_seeds.py results/lstm_gpu --kiem-tra      chỉ kiểm tra số lần học, lỗi, rò rỉ (mã thoát 1 nếu sai)
Đơn vị so sánh là SEED TỐI ƯU: mỗi seed cho một cặp (PSO, GA) có cùng 10 điểm xuất phát → kiểm định theo cặp.
  - t bắt cặp: giả định chênh lệch gần phân phối chuẩn.
  - Wilcoxon dấu-hạng: không cần giả định đó, nhưng p nhỏ nhất đạt được là 2/2^n → 5 seed: 0,0625 (KHÔNG THỂ < 0,05),
    6 seed: 0,031; 10 seed: 0,002.
Báo cáo mọi seed (trung bình ± độ lệch chuẩn); KHÔNG lấy seed đẹp nhất trên test."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--kiem-tra", action="store_true")
ap.add_argument("--du", type=int, default=0, help="số lần học bắt buộc của mỗi lần tối ưu")
ap.add_argument("--seeds", default="", help="danh sách seed bắt buộc phải có")
a = ap.parse_args()
OUT = Path(a.out)
SEEDS = [int(s) for s in a.seeds.split()] or sorted({int(d.name.split("_s")[1]) for d in OUT.glob("*_s[0-9]*")})
HS = (1, 7, 14, 30)
bad = []


def trials(algo, s):
    f = next((OUT / f"{algo}_s{s}").glob("*_trials.csv"), None)
    return None if f is None else pd.read_csv(f).sort_values("number")


# ------------------------------------------------------------------ 1. kiểm tra
T = {}
for algo in ("pso", "ga"):
    for s in SEEDS:
        t = trials(algo, s)
        if t is None:
            if a.du:
                bad.append(f"{algo} seed {s}: chưa có kết quả")
            continue
        ok = t[t.state == "COMPLETE"]
        T[algo, s] = ok
        loi = int((t.state == "FAIL").sum())
        log = OUT / "logs" / f"{algo}_s{s}.log"
        ro_ri = "KIỂM TRA RÒ RỈ OK" in log.read_text(encoding="utf-8", errors="ignore") if log.exists() else False
        print(f"{algo.upper():3s} seed {s}: {len(ok)} lần học xong, {loi} lỗi, kiểm tra rò rỉ {'OK' if ro_ri else 'CHƯA THẤY'}")
        if a.du and len(ok) != a.du:
            bad.append(f"{algo} seed {s}: {len(ok)}/{a.du} lần học")
        if loi:
            bad.append(f"{algo} seed {s}: {loi} lần lỗi (xem log; nếu hết VRAM: xoá thư mục {algo}_s{s} rồi chạy lại với P nhỏ hơn)")
        if not ro_ri:
            bad.append(f"{algo} seed {s}: log chưa có dòng KIỂM TRA RÒ RỈ OK")
for b in bad:
    print("!!!", b)
if a.kiem_tra:
    sys.exit(1 if bad else 0)


def so_cap(x, y, ten):
    """So từng cặp seed: x = PSO, y = GA, sai số càng nhỏ càng tốt."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    dong = f"{ten}: PSO {x.mean():.2f} ± {x.std(ddof=1):.2f} | GA {y.mean():.2f} ± {y.std(ddof=1):.2f} | PSO thắng {(d < 0).sum()}/{len(d)} seed"
    if len(d) > 1 and d.std() > 0:
        dong += f" | t bắt cặp p = {stats.ttest_rel(x, y).pvalue:.3f} | Wilcoxon p = {stats.wilcoxon(x, y).pvalue:.3f}"
    print(dong)


du = [s for s in SEEDS if ("pso", s) in T and ("ga", s) in T]
# ------------------------------------------------------------------ 2. điểm 4 fold và chi phí
rows = []
for s in du:
    for algo in ("pso", "ga"):
        t = T[algo, s].reset_index(drop=True)
        dat = np.flatnonzero(t.value.to_numpy() <= 21.0)
        rows.append({"seed": s, "algo": algo.upper(), "cv_sMAPE": t.value.min(), "tot_nhat_o_lan": int(t.value.idxmin()) + 1,
                     "lan_dau_<=21": int(dat[0]) + 1 if len(dat) else np.nan,
                     "gio_hoc": t.user_attrs_seconds.sum() / 3600})
cv = pd.DataFrame(rows)
print("\n=== 4 FOLD (sMAPE %, càng thấp càng tốt) ===")
print(cv.round(2).to_string(index=False))
C = cv.pivot(index="seed", columns="algo", values="cv_sMAPE")
so_cap(C.PSO, C.GA, "Điểm 4 fold")
cv.to_csv(OUT / "tong_hop_cv.csv", index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ 3. test: sMAPE trung bình 4 di tích, ngày 1…h
def cham(k):
    f = pd.read_csv(OUT / "_parts" / k / "forecasts.csv.gz")
    f = f[(f.model == "LSTM") & ~f.abnormal.astype(bool) & f.yhat.notna()]
    r = {}
    for h in HS:
        g = f[f.horizon <= h]
        e = 200 * (g.actual - g.yhat).abs() / (g.actual.abs() + g.yhat.abs())
        r[h] = e.groupby(g.unique_id).mean().mean()
    return r


for ph in ("validation", "test"):
    rows = []
    for ten in ["macdinh"] + [f"{al}_s{s}" for al in ("pso", "ga") for s in du]:
        if (OUT / "_parts" / f"{ten}__{ph}" / "forecasts.csv.gz").exists():
            rows.append({"phuong_an": ten, **{f"h{h}": v for h, v in cham(f"{ten}__{ph}").items()}})
        else:
            print(f"!!! thiếu {ten}__{ph}")
    if not rows:
        continue
    t = pd.DataFrame(rows).set_index("phuong_an")
    print(f"\n=== {ph.upper()} (sMAPE %, ngày 1…h, trung bình 4 di tích) ===")
    print(t.round(2).to_string())
    t.to_csv(OUT / f"tong_hop_{ph}.csv", encoding="utf-8-sig")
    ss = [s for s in du if f"pso_s{s}" in t.index and f"ga_s{s}" in t.index]
    for h in HS if ss else ():
        so_cap(t.loc[[f"pso_s{s}" for s in ss], f"h{h}"], t.loc[[f"ga_s{s}" for s in ss], f"h{h}"], f"h = {h}")
