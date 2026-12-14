"""Vẽ đường hội tụ của tối ưu siêu tham số: sau n lần thử, bộ tốt nhất đạt sMAPE bao nhiêu, và R² của chính bộ đó.
Đường phẳng ra → đã đủ lần thử; còn đi xuống ở cuối → nên thử thêm.
Đọc mọi *_trials.csv của một thư mục kết quả (BO: notebooks/bo_tuning.py, mô hình nền tảng: notebooks/fm_tuning.py).
Lần chạy cũ (v1) không lưu R² → chỉ vẽ sMAPE.
Chạy:  python gpu/plot_convergence.py results/bo_cv_expanding_v2   → <thư mục>/hoi_tu.png, hoi_tu.csv"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

d = Path(sys.argv[1])
rows = []
for f in sorted(d.glob("*_trials.csv")):
    t = pd.read_csv(f)
    if "state" in t:
        t = t[t.state == "COMPLETE"]
    r2col = next((c for c in ("user_attrs_r2", "r2") if c in t), None)
    t = t.sort_values("number").reset_index(drop=True)
    best, best_r2 = float("inf"), float("nan")
    model, exog = f.name.split("__")[:2]
    for i, r in enumerate(t.itertuples(), 1):
        if r.value < best:                         # bộ mới tốt hơn (theo sMAPE) → R² theo bộ đó
            best, best_r2 = r.value, (getattr(r, r2col) if r2col else float("nan"))
        rows.append(dict(model=model, exog=exog.replace("lich_sukien", "lich+sukien"), n=i, smape=best, r2=best_r2))
df = pd.DataFrame(rows)
df.to_csv(d / "hoi_tu.csv", index=False, encoding="utf-8-sig")

models = list(dict.fromkeys(df.model))
has_r2 = df.r2.notna().any()
nr = 2 if has_r2 else 1
fig, axes = plt.subplots(nr, len(models), figsize=(3.2 * len(models), 3.0 * nr), squeeze=False, sharex=True)
colors = {"goc": "#7f7f7f", "lich": "#1f77b4", "sukien": "#ff7f0e", "lich+sukien": "#2ca02c"}
for j, m in enumerate(models):
    for ex, g in df[df.model == m].groupby("exog"):
        axes[0, j].plot(g.n, g.smape, color=colors.get(ex), label=ex, lw=1.6)
        if has_r2:
            axes[1, j].plot(g.n, g.r2, color=colors.get(ex), label=ex, lw=1.6)
    axes[0, j].set_title(m, fontsize=10, weight="bold")
    axes[-1, j].set_xlabel("số lần thử")
    for a in axes[:, j]:
        a.grid(alpha=.3)
axes[0, 0].set_ylabel("sMAPE tốt nhất (%) ↓")
if has_r2:
    axes[1, 0].set_ylabel("R² của bộ tốt nhất ↑")
h, lb = axes[0, 0].get_legend_handles_labels()
fig.legend(h, lb, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle(f"Hội tụ tối ưu siêu tham số – {d.name} (4 fold theo thời gian, dự báo ngày 1…30)", fontsize=11)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(d / "hoi_tu.png", dpi=160)
print(f"→ {d / 'hoi_tu.png'}")
