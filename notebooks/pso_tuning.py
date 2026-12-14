"""Tối ưu siêu tham số bằng PSO (Particle Swarm Optimization – tối ưu bầy đàn) – so sánh với BO (Optuna TPE).

ĐỂ SO SÁNH CÔNG BẰNG VỚI BO v2, PSO dùng lại NGUYÊN của bo_tuning.py:
  - cùng không gian tìm kiếm (space_v2), cùng bộ mặc định (DEFAULT) là điểm xuất phát đầu tiên,
  - cùng hàm mục tiêu: sMAPE trung bình 4 fold theo thời gian (cv_score), cùng phép thử rò rỉ (leak_test),
  - cùng ngân sách: PSO_EVALS lần HỌC MÔ HÌNH (mặc định 60 = số lần thử của BO v2).
Chỉ khác cách CHỌN bộ tham số tiếp theo.

PSO (Kennedy & Eberhart 1995; hệ số co của Clerc & Kennedy 2002):
  Mỗi "hạt" i là một vị trí x_i trong khối [0,1)^D (D = số siêu tham số), mã hoá một bộ siêu tham số:
    - tham số rời rạc có k lựa chọn: chia [0,1) thành k khúc bằng nhau, toạ độ rơi vào khúc j → lựa chọn thứ j
    - tham số số thực [a,b]: a + u(b−a); nếu thang log (learning_rate): a·(b/a)^u
  Mỗi vòng, mọi hạt được chấm điểm, rồi cập nhật vận tốc và vị trí:
    v_i ← w·v_i + c1·r1·(pbest_i − x_i) + c2·r2·(gbest − x_i)        (r1, r2 ~ U(0,1) cho từng toạ độ)
    x_i ← x_i + v_i
  w·v_i     : quán tính – đi tiếp hướng cũ
  pbest_i   : vị trí tốt nhất hạt i từng thấy  (kinh nghiệm cá nhân)
  gbest     : vị trí tốt nhất cả đàn từng thấy (kinh nghiệm tập thể)
  w = 0,7298; c1 = c2 = 1,49618 (bộ hệ số co chuẩn, đảm bảo đàn hội tụ); |v| ≤ VMAX = 0,25 mỗi toạ độ;
  ra khỏi [0,1) thì kẹp ở biên và đặt vận tốc toạ độ đó về 0.

Ngân sách tính bằng số lần HỌC MÔ HÌNH thật: nếu một hạt rơi vào đúng bộ tham số đã chấm (do làm tròn tham số
rời rạc), lấy lại điểm cũ, không học lại và không tính vào ngân sách. PSO chạy tiếp cho tới khi đủ PSO_EVALS lần học
(tối đa PSO_MAX_ITERS vòng).

Mọi lần học được ghi vào journal của Optuna (study.enqueue_trial với bộ tham số PSO chọn, sampler không được dùng),
nên các công cụ của BO (dem.py, plot_convergence.py, collect_params.py) đọc được kết quả PSO.
Chạy lại khi bị ngắt: PSO là tất định (seed cố định), các bộ tham số đã chấm được lấy lại từ journal → tiếp tục
đúng chỗ dừng mà không học lại.

Biến môi trường: như bo_tuning.py (BO_MODEL, BO_EXOG, BO_CV, BO_WINDOW; BO_SPACE luôn là v2), thêm
  PSO_OUT        thư mục kết quả (mặc định results/pso_<chế độ>)
  PSO_EVALS      số lần học mô hình (mặc định 60)   PSO_SWARM  số hạt (mặc định 10)
  PSO_SEED       seed của PSO (mặc định 42)         PSO_MAX_ITERS  số vòng tối đa (mặc định 20)
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import optuna

os.environ["BO_SPACE"] = "v2"                       # PSO luôn dùng không gian v2 (để so với BO v2)
os.environ["BO_WORKER"] = "0"                       # → bo_tuning chạy phép thử rò rỉ trước khi tối ưu
_mode = {"val": "val", "expanding": "cv_expanding",
         "sliding": f"cv_sliding{os.environ.get('BO_WINDOW', '730')}"}[os.environ.get("BO_CV", "expanding")] + "_v2"
_root = Path(os.environ.get("DUBAOHUE_ROOT", Path(__file__).resolve().parents[1]))
os.environ["BO_OUT"] = os.environ.get("PSO_OUT", str(_root / "results" / f"pso_{_mode}"))

# chạy bo_tuning.py tới trước phần tạo study: dữ liệu, fold, space_v2, DEFAULT, cv_score, leak_test, objective
BO = Path(__file__).with_name("bo_tuning.py")
_src = BO.read_text(encoding="utf-8")
exec(compile(_src[:_src.index('name = f"{MODEL}|{EXOG}|{MODE}"')], str(BO), "exec"))

N_EVALS = int(os.environ.get("PSO_EVALS", "60"))
SWARM = int(os.environ.get("PSO_SWARM", "10"))
PSO_SEED = int(os.environ.get("PSO_SEED", "42"))
MAX_ITERS = int(os.environ.get("PSO_MAX_ITERS", "20"))
W, C1, C2, VMAX = 0.7298, 1.49618, 1.49618, 0.25


# ------------------------------------------------------------------ mã hoá không gian tìm kiếm thành khối [0,1)^D
class _Recorder:
    """Giả làm trial của Optuna: gọi space() một lần để ghi lại danh sách tham số (tên, loại, miền giá trị)."""
    def __init__(self):
        self.dims = []

    def suggest_categorical(self, name, choices):
        self.dims.append((name, "cat", list(choices)))
        return choices[0]

    def suggest_float(self, name, low, high, log=False):
        self.dims.append((name, "float", (low, high, log)))
        return low


_rec = _Recorder()
space(_rec)
DIMS = _rec.dims
assert len({d[0] for d in DIMS}) == len(DIMS), "tên tham số bị trùng trong space()"


def decode(x):
    """Vị trí x ∈ [0,1)^D → dict tham số (cùng tên/giá trị như trial của Optuna)."""
    p = {}
    for u, (name, kind, dom) in zip(x, DIMS):
        if kind == "cat":
            p[name] = dom[min(int(u * len(dom)), len(dom) - 1)]
        else:
            lo, hi, log = dom
            p[name] = float(lo * (hi / lo) ** u if log else lo + u * (hi - lo))
    return p


def encode(p):
    """Ngược lại: dict tham số → vị trí (tham số rời rạc đặt ở GIỮA khúc của nó)."""
    x = []
    for name, kind, dom in DIMS:
        v = p[name]
        if kind == "cat":
            x.append((dom.index(v) + 0.5) / len(dom))
        else:
            lo, hi, log = dom
            x.append(math.log(v / lo) / math.log(hi / lo) if log else (v - lo) / (hi - lo))
    return np.clip(np.array(x, dtype=float), 0.0, 1 - 1e-9)


def key(p):
    """Khoá so trùng bộ tham số (làm tròn số thực để tránh sai số dấu phẩy động)."""
    return json.dumps({k: (round(v, 8) if isinstance(v, float) else v) for k, v in sorted(p.items())})


DEF_X = encode(DEFAULT)
assert key(decode(DEF_X)) == key(DEFAULT), "mã hoá bộ mặc định không khớp"

# ------------------------------------------------------------------ journal (giống BO) + bộ nhớ đệm các lần đã chấm
name = f"{MODEL}|{EXOG}|pso_{MODE}"
tag = name.replace("|", "__").replace("+", "_")
KEY = f"{MODEL}|{EXOG}"
_jf = str(BO_OUT / f"{tag}.journal")
storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(
    _jf, lock_obj=optuna.storages.journal.JournalFileOpenLock(_jf)))
study = optuna.create_study(study_name=name, storage=storage, direction="minimize", load_if_exists=True,
                            sampler=optuna.samplers.RandomSampler(seed=PSO_SEED))   # không dùng: mọi lần đều enqueue
optuna.logging.set_verbosity(optuna.logging.WARNING)

CACHE = {}          # khoá bộ tham số → sMAPE (lần lỗi = +∞); nạp lại từ journal khi chạy tiếp
for tr in study.trials:
    if tr.state.name == "COMPLETE":
        CACHE[key(tr.params)] = tr.value
    elif tr.state.name == "FAIL":
        CACHE[key(tr.params)] = math.inf
def _run_one():
    """Chạy 1 lần thử đang chờ trong hàng đợi của Optuna, ghi kết quả vào CACHE."""
    study.optimize(objective, n_trials=1, catch=(Exception,))
    tr = max((t for t in study.trials if t.state.name in ("COMPLETE", "FAIL")), key=lambda t: t.datetime_complete)
    CACHE[key(tr.params)] = tr.value if tr.state.name == "COMPLETE" else math.inf
    return tr


# lần trước bị ngắt ngay sau khi xếp hàng một bộ tham số (chưa kịp học) → học nốt (chính là hạt PSO kế tiếp)
for _ in [t for t in study.trials if t.state.name == "WAITING"]:
    _run_one()
n_learn = len(CACHE)            # số lần học mô hình đã tốn
if n_learn:
    print(f"[{name}] chạy tiếp: journal đã có {n_learn} lần học", flush=True)


def evaluate(p):
    """Điểm của bộ tham số p. Đã chấm thì lấy lại (không tốn ngân sách); chưa thì học mô hình (ghi journal)."""
    global n_learn
    k = key(p)
    if k not in CACHE:
        study.enqueue_trial(p)
        tr = _run_one()
        assert key(tr.params) == k, f"Optuna lưu bộ tham số khác bộ PSO chọn: {tr.params} ≠ {p}"
        n_learn += 1
    return CACHE[k]


# ------------------------------------------------------------------ vòng lặp PSO
rng = np.random.default_rng(PSO_SEED)
D = len(DIMS)
X = rng.random((SWARM, D))
X[0] = DEF_X                                       # hạt đầu = bộ mặc định (như lần thử đầu của BO)
V = rng.uniform(-VMAX, VMAX, (SWARM, D)) * 0.5
PB_X, PB_F = X.copy(), np.full(SWARM, math.inf)
G_X, G_F = X[0].copy(), math.inf
hist = []
print(f"[{name}] PSO: {D} tham số, {SWARM} hạt, ngân sách {N_EVALS} lần học", flush=True)

for it in range(MAX_ITERS):
    for i in range(SWARM):
        if n_learn >= N_EVALS:
            break
        t0 = time.time()
        f = evaluate(decode(X[i]))
        if f < PB_F[i]:
            PB_X[i], PB_F[i] = X[i].copy(), f
        if f < G_F:
            G_X, G_F = X[i].copy(), f
        hist.append(dict(iter=it, particle=i, value=f, gbest=G_F, n_learn=n_learn))
        print(f"[{name}] vòng {it} hạt {i}: {f:.3f} ({time.time() - t0:.0f}s) | tốt nhất {G_F:.3f} "
              f"| đã học {n_learn}/{N_EVALS}", flush=True)
    if n_learn >= N_EVALS:
        break
    # cập nhật vận tốc và vị trí (vector hoá cho cả đàn)
    r1, r2 = rng.random((SWARM, D)), rng.random((SWARM, D))
    V = W * V + C1 * r1 * (PB_X - X) + C2 * r2 * (G_X - X)
    V = np.clip(V, -VMAX, VMAX)
    X = X + V
    out = (X < 0) | (X >= 1)
    V[out] = 0.0                                   # chạm biên: dừng theo hướng đó
    X = np.clip(X, 0.0, 1 - 1e-9)

# ------------------------------------------------------------------ lưu kết quả (cùng định dạng với BO)
pd.DataFrame(hist).to_csv(BO_OUT / f"{tag}_pso_history.csv", index=False, encoding="utf-8-sig")
df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "datetime_start"))
df.to_csv(BO_OUT / f"{tag}_trials.csv", index=False, encoding="utf-8-sig")
best = study.best_trial
d_tr = next((t for t in study.trials if t.state.name == "COMPLETE" and key(t.params) == key(DEFAULT)), None)
(BO_OUT / f"{tag}_best.json").write_text(json.dumps(
    {"key": KEY, "mode": f"pso_{MODE}", "algo": "PSO", "swarm": SWARM, "evals": n_learn, "pso_seed": PSO_SEED,
     "window": WINDOW if CV == "sliding" else None,
     "fold_smape": best.user_attrs.get("fold_smape"), "r2": best.user_attrs.get("r2"),
     "default_r2": d_tr.user_attrs.get("r2") if d_tr else None,
     "default_fold_smape": d_tr.user_attrs.get("fold_smape") if d_tr else None,
     "val_smape_subset": best.value, "trial": best.number,
     "default_val_smape_subset": d_tr.value if d_tr else None,
     "params": json.loads(best.user_attrs["params"])}, ensure_ascii=False, indent=1), encoding="utf-8")
print("XONG", name, "tốt nhất", best.value, best.user_attrs["params"], flush=True)
