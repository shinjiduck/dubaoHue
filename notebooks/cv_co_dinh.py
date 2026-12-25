"""Chấm điểm 4 fold (đúng hàm mục tiêu của PSO/GA/BO) cho MỘT bộ siêu tham số cố định – không tối ưu.

Dùng để đo một thay đổi về DỮ LIỆU/BIẾN (vd. thêm thành phần wavelet, 25/12/2026) với bộ tham số đã chọn sẵn,
trên đúng thước đo đã dùng khi tối ưu → so thẳng với điểm 4 fold của PSO/GA.

Biến môi trường: như bo_tuning.py (BO_MODEL, BO_EXOG, BO_CV) và
  CV_PARAMS  file JSON {"<Mô hình>|<cấu hình>": {tham số}} (vd. results/pso_gru/params.json)
  CV_KEY     khoá cần lấy trong file đó (mặc định "<BO_MODEL>|lich+sukien")
  CV_OUT     file JSON ghi kết quả
Trước khi chấm, bo_tuning tự chạy phép thử rò rỉ (sửa dữ liệu sau ngày cuối được học → dự báo phải giữ nguyên);
phép thử dựng lại dữ liệu bằng make_long nên phủ cả các cột wavelet.
"""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("BO_SPACE", "v2")
os.environ["BO_WORKER"] = "0"
os.environ.setdefault("BO_OUT", os.environ.get("TEMP", "."))
BO = Path(__file__).with_name("bo_tuning.py")
_src = BO.read_text(encoding="utf-8")
exec(compile(_src[:_src.index('name = f"{MODEL}|{EXOG}|{MODE}"')], str(BO), "exec"))


class _T:                                           # cv_score chỉ cần set_user_attr
    def __init__(self):
        self.user_attrs = {}

    def set_user_attr(self, k, v):
        self.user_attrs[k] = v


key = os.environ.get("CV_KEY", f"{MODEL}|lich+sukien")
params = json.loads(Path(os.environ["CV_PARAMS"]).read_text(encoding="utf-8"))[key]
t, t0 = _T(), time.time()
score = cv_score(t, dict(params))
res = {"model": MODEL, "exog": EXOG, "params_from": os.environ["CV_PARAMS"], "key": key, "cv_smape": round(score, 3),
       **t.user_attrs, "seconds": round(time.time() - t0), "params": params}
print("KET_QUA", json.dumps(res, ensure_ascii=False), flush=True)
if os.environ.get("CV_OUT"):
    Path(os.environ["CV_OUT"]).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
