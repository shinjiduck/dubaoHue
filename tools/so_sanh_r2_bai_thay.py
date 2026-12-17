"""So sánh với bài DEFI 2026 của thầy (repo HOAHCE/Tourist-demand-forcasting) trên CÙNG bộ ngày chấm.

- Đọc dự báo test thầy công bố (results/tables/predictions_test.csv, kịch bản model_only) và dự báo test của mình
  (đợt GPU 14/12/2026, results/_tu_gpu_v2/results/sota_gpu_v2/forecasts.csv.gz).
- Ghép theo (di tích, ngày đích, chân trời h) → chỉ giữ các ô CẢ HAI bên đều có (h = 1, 7, 14: đúng ngày thứ h).
- Tính R² theo hai cách:
    R² gộp      : xếp 4 di tích thành một cột rồi tính 1 R² (cách bài báo báo cáo trong bảng tổng hợp)
    R² riêng    : tính R² cho từng di tích rồi lấy trung bình 4 di tích (cách khóa luận dùng)
  kèm RMSE gộp, sMAPE trung bình. Hai chế độ: giữ mọi ngày (như bài báo) và bỏ ngày bất thường (như khóa luận).
Chạy: python tools/so_sanh_r2_bai_thay.py <đường dẫn predictions_test.csv của repo thầy>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "so_sanh_bai_thay"
OUT.mkdir(parents=True, exist_ok=True)

thay = pd.read_csv(sys.argv[1], parse_dates=["target_date"])
thay = thay[(thay.split == "test") & (thay.scenario == "model_only")]
thay = thay.rename(columns={"destination": "site", "target_date": "ds", "prediction": "yhat"})
thay["site"] = thay.site.str.replace("Lăng ", "", regex=False)   # "Lăng Khải Định" → "Khải Định"
thay["ben"] = "Bài báo của thầy"

minh = pd.read_csv(ROOT / "results/_tu_gpu_v2/results/sota_gpu_v2/forecasts.csv.gz", parse_dates=["ds"])
minh = minh[(minh.split == "test") & minh.horizon.isin([1, 7, 14])]
minh["model"] = minh.model + np.where(minh.exog == "goc", "", " [" + minh.exog + "]")
keep = ["SeasonalNaive7", "TimesFM-3 [lich+sukien]", "Chronos-2 [lich+sukien]", "NBEATSx [lich+sukien]",
        "TSMixerx [lich+sukien]", "TimesFM-3"]
minh = minh[minh.model.isin(keep)].rename(columns={"unique_id": "site"})
minh["ben"] = "Khóa luận"

# bộ ô chung (di tích, ngày đích, h) và cờ bất thường lấy từ dữ liệu của mình
key = ["site", "ds", "horizon"]
cells = (thay[key].drop_duplicates()
         .merge(minh[key + ["abnormal"]].drop_duplicates(key), on=key))
print("Số ô chung:", len(cells), "| theo h:", cells.groupby("horizon").size().to_dict())
act = thay[key + ["actual"]].drop_duplicates(key)
minh = minh.drop(columns="actual").merge(act, on=key)        # cùng giá trị thực tế với bài báo
both = pd.concat([thay[key + ["model", "yhat", "actual", "ben"]],
                  minh[key + ["model", "yhat", "actual", "ben"]]]).merge(cells, on=key)


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def score(g):
    y, p = g.actual.to_numpy(), g.yhat.to_numpy()
    den = np.abs(y) + np.abs(p)
    per = {s: r2(x.actual.to_numpy(), x.yhat.to_numpy()) for s, x in g.groupby("site")}
    return pd.Series({"n": len(g), "R2_gop": r2(y, p), "R2_rieng_TB": np.mean(list(per.values())),
                      **{f"R2_{s}": v for s, v in per.items()},
                      "RMSE_gop": np.sqrt(((y - p) ** 2).mean()),
                      "sMAPE_TB": np.mean([100 * np.mean(np.where(d > 0, 2 * np.abs(a - b) / np.where(d > 0, d, 1), 0))
                                           for _, x in g.groupby("site")
                                           for a, b, d in [(x.actual.to_numpy(), x.yhat.to_numpy(),
                                                            np.abs(x.actual.to_numpy()) + np.abs(x.yhat.to_numpy()))]])})


res = []
for mode, data in (("giữ mọi ngày", both), ("bỏ ngày bất thường", both[~both.abnormal.astype(bool)])):
    r = data.groupby(["ben", "model", "horizon"])[["site", "actual", "yhat"]].apply(score).reset_index()
    res.append(r.assign(che_do=mode))
res = pd.concat(res, ignore_index=True)
res.to_csv(OUT / "so_sanh_r2.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
for mode in res.che_do.unique():
    print(f"\n===== {mode}")
    for col in ("R2_gop", "R2_rieng_TB", "sMAPE_TB", "RMSE_gop"):
        print(f"\n-- {col}")
        print(res[res.che_do == mode].pivot_table(index=["ben", "model"], columns="horizon", values=col).round(3).to_string())
