"""Gộp mọi results/bo/*_best.json thành results/bo/params.json (khoá "Mô hình|cấu hình") để notebook đọc qua BO_PARAMS.
In bảng sMAPE validation (1/3 số ngày gốc) của bản mặc định và bản tốt nhất.
Chạy:  python gpu/collect_params.py [thư mục bo]"""
import json
import sys
from pathlib import Path

bo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "bo"
params, rows = {}, []
for f in sorted(bo.glob("*_best.json")):
    b = json.loads(f.read_text(encoding="utf-8"))
    params[b["key"]] = b["params"]
    rows.append((b["key"], b.get("default_val_smape_subset"), b["val_smape_subset"]))
(bo / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{'bài':28s} {'mặc định':>9s} {'BO':>7s}")
for k, d, v in rows:
    print(f"{k:28s} {d if d is None else round(d, 2):>9} {v:7.2f}")
print(f"→ {bo / 'params.json'} ({len(params)} bài)")
