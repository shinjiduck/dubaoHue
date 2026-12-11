"""B2 - số khách quá khứ + lịch mở rộng + sự kiện + thời tiết (FR-34), trên cùng 8 mô hình đã có ở B1.

B1 vừa là bước trước vừa là nền (xem SRS, bảng B1 "Nền"), nên chỉ cần một bộ so sánh B2 vs B1:
Diebold-Mariano theo từng (di tích, horizon, mô hình) trên tập test, cộng với DM vs Naive/SeasonalNaive7
như B1 đã làm. Yêu cầu results/B1_forecast.csv đã tồn tại (chạy experiments.b1_baseline trước).

Theo góp ý GVHD: thêm thuộc tính dần từng cái để biết cái nào giúp ích, cái nào gây nhiễu (xem --no-events/
--no-weather). Mặc định (không cờ) là bản gộp cả 3 nhóm (lịch mở rộng luôn bật vì nằm sẵn trong calendar_vn.py).

Chạy: python -m experiments.b2_calendar_events --tag B2            (gộp cả 3 - mặc định)
      python -m experiments.b2_calendar_events --tag B2_cal --no-events --no-weather   (chỉ lịch mở rộng)
      python -m experiments.b2_calendar_events --tag B2_evt --no-weather               (lịch + sự kiện)
      python -m experiments.b2_calendar_events --tag B2_wth --no-events                (lịch + thời tiết)
Chạy song song: thêm --part TÊN (kèm --models/--horizons con) để ghi vào results/parts/, rồi
      python -m experiments.b2_calendar_events --tag B2 --finalize   để gộp các phần và tính DM.
(trong thư mục backend)
"""
import argparse
import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from core.data import load_hue
from core.metrics import dm_test, scores
from core.models import REGISTRY

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
PARTS = OUT / "parts"
HORIZONS = (1, 7, 14, 30)
BASELINES = ("Naive", "SeasonalNaive7")


def compare_to_b1(f: pd.DataFrame) -> pd.DataFrame:
    """DM test B2 vs B1 cho cùng (destination, horizon, model) trên tập test."""
    b1_path = OUT / "B1_forecast.csv"
    if not b1_path.exists():
        print("Chưa có results/B1_forecast.csv, bỏ qua so sánh với B1.")
        return pd.DataFrame()
    b1 = pd.read_csv(b1_path, parse_dates=["date"])
    rows = []
    for (dest, h, name), g in f[f.split == "test"].groupby(["destination", "horizon", "model"]):
        ref = b1[(b1.destination == dest) & (b1.horizon == h) & (b1.model == name) & (b1.split == "test")]
        m = g.merge(ref[["date", "predicted"]], on="date", suffixes=("_b2", "_b1"))
        if m.empty:
            continue
        s, pv = dm_test(m["actual"].to_numpy(), m["predicted_b2"].to_numpy(), m["predicted_b1"].to_numpy(), h)
        rows.append(dict(destination=dest, horizon=h, model=name, DM=s, p_value=pv))
    return pd.DataFrame(rows)


def dm_vs_baselines(f: pd.DataFrame) -> pd.DataFrame:
    dm = []
    for (dest, h), g in f[f.split == "test"].groupby(["destination", "horizon"]):
        w = g.pivot(index="date", columns="model", values="predicted")
        y = g.drop_duplicates("date").set_index("date")["actual"].reindex(w.index).to_numpy()
        for name in w.columns.difference(BASELINES):
            for base in w.columns.intersection(BASELINES):
                s, pv = dm_test(y, w[name].to_numpy(), w[base].to_numpy(), h)
                dm.append(dict(destination=dest, horizon=h, model=name, baseline=base, DM=s, p_value=pv))
    return pd.DataFrame(dm)


def run(models, horizons, panel):
    b1_metrics = pd.read_csv(OUT / "B1_metrics.csv") if (OUT / "B1_metrics.csv").exists() else None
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
                    d = dates[~panel.abnormal.loc[dates, dest].to_numpy()]
                    y, o = panel.y.loc[d, dest], panel.y[dest].reindex(d - pd.Timedelta(days=h))
                    rows.append(dict(destination=dest, model=name, horizon=h, split=split, n=len(d),
                                     **scores(y, p.loc[d, dest], o), train_time_s=sec))
                    preds.append(pd.DataFrame(dict(date=dates, destination=dest, model=name, horizon=h, split=split,
                                                   actual=panel.y.loc[dates, dest].to_numpy(),
                                                   predicted=p[dest].to_numpy())))
                params.setdefault(name, {})[f"h{h}_{split}"] = model.get_params()
            r = pd.DataFrame(rows).query("model==@name and horizon==@h").groupby("split").sMAPE.mean()
            msg = f"{name:15s} h={h:2d} val {r['validation']:.2f} test {r['test']:.2f} ({sec:.1f}s)"
            if b1_metrics is not None:
                b1v = b1_metrics.query("model==@name and horizon==@h and split=='test'").sMAPE.mean()
                msg += f"  | B1 test {b1v:.2f} (delta {r['test'] - b1v:+.2f})"
            print(msg, flush=True)
    return pd.DataFrame(rows), pd.concat(preds), params


def config(panel, horizons, events_csv, weather_csv, params):
    return dict(
        time=datetime.now().isoformat(timespec="seconds"), python=platform.python_version(), horizons=list(horizons),
        threads=os.environ.get("OMP_NUM_THREADS", "mặc định"),
        split={s: [str(panel.dates(s)[0].date()), str(panel.dates(s)[-1].date()), len(panel.dates(s))]
               for s in ("train", "validation", "test")},
        abnormal_days={d: [str(x.date()) for x in panel.y.index[panel.abnormal[d]]] for d in panel.destinations},
        events_csv=[str(e) for e in events_csv] if isinstance(events_csv, list) else (str(events_csv) if events_csv else None),
        weather_csv=str(weather_csv) if weather_csv else None,
        params=params)


def write(prefix: Path, m, f, cfg, with_dm=True):
    m.to_csv(f"{prefix}_metrics.csv", index=False, encoding="utf-8-sig")
    f.to_csv(f"{prefix}_forecast.csv", index=False, encoding="utf-8-sig")
    if with_dm:
        dm_vs_baselines(f).to_csv(f"{prefix}_dm.csv", index=False, encoding="utf-8-sig")
        compare_to_b1(f).to_csv(f"{prefix}_dm_vs_b1.csv", index=False, encoding="utf-8-sig")
    Path(f"{prefix}_run_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")


def finalize(tag):
    """Gộp results/parts/{tag}__*.csv thành results/{tag}_*.csv và tính DM trên bộ đã gộp."""
    names = sorted(p.name[: -len("_metrics.csv")] for p in PARTS.glob(f"{tag}__*_metrics.csv"))
    m = pd.concat([pd.read_csv(PARTS / f"{n}_metrics.csv") for n in names])
    f = pd.concat([pd.read_csv(PARTS / f"{n}_forecast.csv", parse_dates=["date"]) for n in names])
    cfgs = [json.loads((PARTS / f"{n}_run_config.json").read_text(encoding="utf-8")) for n in names]
    params = {}
    for c in cfgs:
        for name, v in c["params"].items():
            params.setdefault(name, {}).update(v)
    cfg = {**cfgs[0], "time": datetime.now().isoformat(timespec="seconds"), "parts": names, "params": params}
    write(OUT / tag, m, f, cfg)
    print(f"{tag}: gộp {len(names)} phần, {m.model.nunique()} mô hình, {len(f)} dòng dự báo")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", default=list(REGISTRY))
    a.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    a.add_argument("--tag", default="B2")
    a.add_argument("--no-events", action="store_true", help="tắt biến sự kiện (events.csv)")
    a.add_argument("--no-weather", action="store_true", help="tắt biến thời tiết (weather_hue_daily.csv)")
    a.add_argument("--part", help="chỉ ghi kết quả từng phần vào results/parts/{tag}__{part}_*")
    a.add_argument("--finalize", action="store_true", help="gộp các phần của --tag")
    x = a.parse_args()
    if x.finalize:
        finalize(x.tag)
    else:
        # B2 là thí nghiệm lưu trữ: sự kiện không biết trước và thời tiết đã chuyển sang _luu_tru/
        ev = None if x.no_events else [ROOT / "events.csv", ROOT / "_luu_tru" / "events_khong_dung.csv"]
        wt = None if x.no_weather else ROOT / "_luu_tru" / "weather_hue_daily.csv"
        panel = load_hue(ROOT / "data", events_csv=ev, weather_csv=wt)
        m, f, params = run(x.models, x.horizons, panel)
        cfg = config(panel, x.horizons, ev, wt, params)
        if x.part:
            PARTS.mkdir(exist_ok=True)
            write(PARTS / f"{x.tag}__{x.part}", m, f, cfg, with_dm=False)
        else:
            write(OUT / x.tag, m, f, cfg)
