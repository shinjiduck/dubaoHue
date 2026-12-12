"""Đo tốc độ máy GPU so với máy nhà (CPU) trước khi chạy dài.

Đo 3 việc tiêu biểu trên validation, cùng tiền xử lý với notebook:
  1. PatchTST mặc định (max_steps 2000) – transformer chậm nhất;
  2. NBEATSx mặc định – mạng nhỏ;
  3. TimesFM 3.0 + lịch + sự kiện trên 1/3 số ngày gốc – foundation model.
Mỗi việc in số giây và sMAPE; so với số giây đo trên máy nhà (ghi sẵn bên dưới) để biết nhanh gấp mấy lần.

Chạy:  cd ~/dubaoHue && DUBAOHUE_ROOT=$PWD python gpu/bench.py
"""
import os
import time
from pathlib import Path

os.environ.setdefault("DUBAOHUE_ROOT", str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("SOTA_OUT", "/tmp/sota_bench")
NB = Path(__file__).resolve().parents[1] / "notebooks" / "sota_baseline_colab.py"
src = NB.read_text(encoding="utf-8")
exec(compile(src[:src.index("# ## Cell 10.")], str(NB), "exec"))   # Cell 1–9: dữ liệu, tiền xử lý, mô hình, FM

# số giây trên máy nhà (Xeon 72 luồng, 3 luồng/tiến trình, chạy chung với ~18 tiến trình khác), 1/3 số ngày gốc
# validation: PatchTST, NBEATSx = lần thử mặc định của BO (12/12/2026); TimesFM ≈ 1/3 lần chạy đủ validation (147 phút)
HOME = {"PatchTST": 3418, "NBEATSx": 221, "TimesFM-3[lich+sukien]": 147 * 60 / 3}

CUT = cutoffs_for(VA)[::3]
FIT = LONG[LONG.ds.isin(TR)]
HIST = LONG[LONG.ds <= VA.max()]


def smape(fc):
    fc = keep_eval(fc, VA)
    y = np.array([Y.at[d, s] for d, s in zip(fc.ds, fc.unique_id)])
    ok = np.array([not ABN.at[d, s] for d, s in zip(fc.ds, fc.unique_id)])
    e = 200 * np.abs(y - fc.yhat.values) / (np.abs(y) + np.abs(fc.yhat.values))
    return float(np.nanmean(e[ok]))


def run_nf(cls, params):
    set_seed()
    t0 = time.time()
    model = build(cls, [], params=params)
    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(df=FIT)
    s = smape(rolling_nf(nf, model, HIST, CUT))
    return time.time() - t0, s


print("Thiết bị:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
res = {}
res["PatchTST"] = run_nf(PatchTST, {"max_steps": 2000})
print(f"PatchTST: {res['PatchTST'][0]:.0f}s, sMAPE {res['PatchTST'][1]:.2f}", flush=True)
res["NBEATSx"] = run_nf(NBEATSx, {})
print(f"NBEATSx: {res['NBEATSx'][0]:.0f}s, sMAPE {res['NBEATSx'][1]:.2f}", flush=True)
t0 = time.time()
s = smape(timesfm3(CUT, EXOG_SETS["lich+sukien"]))
res["TimesFM-3[lich+sukien]"] = (time.time() - t0, s)
print(f"TimesFM-3[lich+sukien]: {res['TimesFM-3[lich+sukien]'][0]:.0f}s (gồm tải trọng số), sMAPE {s:.2f}", flush=True)

print("\n=== So với máy nhà ===")
for k, (sec, _) in res.items():
    h = HOME.get(k)
    print(f"{k:24s} {sec:7.0f}s" + (f"   nhanh gấp {h / sec:.1f} lần" if h else ""))
