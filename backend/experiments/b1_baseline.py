"""B1 - thí nghiệm nền: số khách quá khứ + lịch cơ bản.

Giao thức: dự báo trực tiếp; với mỗi horizon h, mô hình chỉ học từ ngày mục tiêu <= (ngày đầu tập chấm - h),
tức đúng những gì biết được tại ngày gốc sớm nhất. Validation: học trên train. Test: học trên train + validation.
Chạy: python -m experiments.b1_baseline   (trong thư mục backend)
"""
import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from core.data import load_hue
from core.metrics import dm_test, scores
from core.models import REGISTRY

ROOT = Path(__file__).resolve().parents[2]
HORIZONS = (1, 7, 14, 30)
BASELINES = ("Naive", "SeasonalNaive7")


def main(models, horizons, tag):
    panel = load_hue(ROOT / "data")
    rows, preds, params = [], [], {}
    for name in models:
        for h in horizons:
            model = REGISTRY[name]()
            for split in ("validation", "test"):
                dates = panel.dates(split)
                t0 = time.perf_counter()
                model.fit(panel, h, dates[0] - pd.Timedelta(days=h))
                sec = time.perf_counter() - t0
                p = model.predict(panel, dates)
                assert p.notna().all().all(), (name, h, split)
                for dest in panel.destinations:
                    # ngày bất thường không có trong test; ở validation loại khỏi chỉ số
                    d = dates[~panel.abnormal.loc[dates, dest].to_numpy()]
                    y, o = panel.y.loc[d, dest], panel.y[dest].reindex(d - pd.Timedelta(days=h))
                    rows.append(dict(destination=dest, model=name, horizon=h, split=split, n=len(d),
                                     **scores(y, p.loc[d, dest], o), train_time_s=sec))
                    preds.append(pd.DataFrame(dict(date=dates, destination=dest, model=name, horizon=h, split=split,
                                                   actual=panel.y.loc[dates, dest].to_numpy(),
                                                   predicted=p[dest].to_numpy())))
                params.setdefault(name, {})[f"h{h}_{split}"] = model.get_params()
            r = pd.DataFrame(rows).query("model==@name and horizon==@h").groupby("split").sMAPE.mean()
            print(f"{name:15s} h={h:2d} val {r['validation']:.2f} test {r['test']:.2f} ({sec:.1f}s)", flush=True)
    m, f = pd.DataFrame(rows), pd.concat(preds)

    dm = []
    for (dest, h), g in f[f.split == "test"].groupby(["destination", "horizon"]):
        w = g.pivot(index="date", columns="model", values="predicted")
        y = g.drop_duplicates("date").set_index("date")["actual"].reindex(w.index).to_numpy()
        for name in w.columns.difference(BASELINES):
            for base in w.columns.intersection(BASELINES):
                s, pv = dm_test(y, w[name].to_numpy(), w[base].to_numpy(), h)
                dm.append(dict(destination=dest, horizon=h, model=name, baseline=base, DM=s, p_value=pv))

    out = ROOT / "results"
    m.to_csv(out / f"{tag}_metrics.csv", index=False, encoding="utf-8-sig")
    f.to_csv(out / f"{tag}_forecast.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dm).to_csv(out / f"{tag}_dm.csv", index=False, encoding="utf-8-sig")
    cfg = dict(
        time=datetime.now().isoformat(timespec="seconds"), python=platform.python_version(), horizons=list(horizons),
        split={s: [str(panel.dates(s)[0].date()), str(panel.dates(s)[-1].date()), len(panel.dates(s))]
               for s in ("train", "validation", "test")},
        abnormal_days={d: [str(x.date()) for x in panel.y.index[panel.abnormal[d]]] for d in panel.destinations},
        params=params)
    (out / f"{tag}_run_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", default=list(REGISTRY))
    a.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    a.add_argument("--tag", default="B1")
    x = a.parse_args()
    main(x.models, x.horizons, x.tag)
