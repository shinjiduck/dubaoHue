"""Tổng hợp ablation B2 theo góp ý GVHD: thêm từng nhóm thuộc tính để biết nhóm nào giúp, nhóm nào gây nhiễu.

Đọc results/{B1,B2_cal,B2_evt,B2_wth,B2}_metrics.csv và *_dm_vs_b1.csv, xuất:
- B2_ablation_smape.csv: sMAPE test trung bình 4 di tích, theo mô hình × horizon × biến thể.
- B2_ablation_dm.csv: số ca (di tích × horizon) thắng / thua B1 có ý nghĩa (p<0.05) theo mô hình × biến thể.
Chạy: python -m experiments.b2_ablation_summary   (trong thư mục backend)
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "results"
VARIANTS = {"B1": "nền", "B2_cal": "+lịch", "B2_evt": "+lịch+sự kiện", "B2_wth": "+lịch+thời tiết",
            "B2": "+lịch+sự kiện+thời tiết"}


def main():
    sm, dm = [], []
    for tag, label in VARIANTS.items():
        m = pd.read_csv(OUT / f"{tag}_metrics.csv").query("split == 'test'")
        sm.append(m.groupby(["model", "horizon"]).sMAPE.mean().rename(label))
        if tag == "B1":
            continue
        d = pd.read_csv(OUT / f"{tag}_dm_vs_b1.csv").dropna(subset=["DM"])
        sig = d.p_value < 0.05
        dm.append(pd.DataFrame({"thắng": (sig & (d.DM < 0)).groupby(d.model).sum(),
                                "thua": (sig & (d.DM > 0)).groupby(d.model).sum()}).assign(biến_thể=label))
    s = pd.concat(sm, axis=1).round(2)
    d = pd.concat(dm).reset_index().pivot(index="model", columns="biến_thể", values=["thắng", "thua"])
    s.to_csv(OUT / "B2_ablation_smape.csv", encoding="utf-8-sig")
    d.to_csv(OUT / "B2_ablation_dm.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print("sMAPE test (TB 4 di tích):\n", s, "\n\nSố ca thắng/thua B1 có ý nghĩa (p<0.05, trên 16 ca):\n", d)


if __name__ == "__main__":
    main()
