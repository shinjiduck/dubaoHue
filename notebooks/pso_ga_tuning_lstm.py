"""BÀI 2 – Tối ưu siêu tham số của LSTM bằng PSO và bằng GA (thuật toán di truyền), để so hai thuật toán.

Chọn thuật toán bằng biến môi trường TUNE_ALGO = pso | ga. Để so sánh công bằng, hai thuật toán nằm chung một file và
dùng chung (đọc từ bo_tuning.py): dữ liệu, không gian tìm kiếm (space_v2), bộ mặc định (DEFAULT), hàm mục tiêu = sMAPE
trung bình 4 fold theo thời gian (cv_score), phép thử rò rỉ (leak_test); cùng seed, cùng 10 điểm xuất phát, cùng ngân
sách PSO_EVALS lần học mô hình (mặc định 60). CHỈ KHÁC cách sinh bộ siêu tham số tiếp theo (hai vòng lặp cuối file).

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
  PSO_PARALLEL   số hạt chấm CÙNG LÚC (mặc định 1 = lần lượt). > 1: mỗi vòng, các hạt chưa chấm được học song song,
                 mỗi hạt một tiến trình con (PSO_THREADS luồng, mặc định 12). Kết quả như chạy lần lượt vì PSO chỉ
                 cập nhật vận tốc SAU KHI chấm xong cả đàn (chỉ có thể lệch rất nhỏ do số luồng tính toán khác).

GA – THUẬT TOÁN DI TRUYỀN (TUNE_ALGO=ga)
  Dùng chung MỌI THỨ ở trên (mã hoá [0,1)^D, hàm mục tiêu 4 fold, journal, ngân sách, học song song, các biến PSO_*;
  PSO_SWARM = số cá thể của quần thể). Chỉ khác cách sinh bộ tham số tiếp theo (GA mã hoá số thực, Holland 1975;
  lai đều + đột biến Gauss, xem Eiben & Smith, "Introduction to Evolutionary Computing"):
    - Thế hệ 0: GIỐNG HỆT vòng 0 của PSO (cùng seed → cùng 10 điểm, cá thể đầu = mặc định). Nếu đặt GA_FROM = journal
      PSO cùng bài thì điểm của thế hệ 0 được lấy lại từ đó (không học lại, vẫn tính vào ngân sách 60).
    - Mỗi thế hệ mới (cùng kích thước):
        tinh hoa  : giữ nguyên 1 cá thể tốt nhất (đã chấm → không tốn ngân sách)
        chọn lọc  : đấu loại – bốc ngẫu nhiên GA_TOUR = 3 cá thể, lấy cá thể tốt nhất làm cha/mẹ
        lai ghép  : xác suất GA_PCX = 0,9: mỗi gen lấy của cha hoặc mẹ với xác suất 1/2 (lai đều); không lai → chép cha
        đột biến  : mỗi gen, xác suất 1/D, cộng nhiễu N(0; GA_SIGMA = 0,15), kẹp vào [0,1)
        con trùng một bộ đã chấm (hoặc trùng con khác) → đột biến lại (tối đa 20 lần) để mỗi lần học là bộ mới.
  Kết quả: thư mục PSO_OUT (mặc định results/ga_<chế độ>), tệp <bài>__ga_cv_expanding_v2*, *_ga_history.csv.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import optuna

os.environ["BO_SPACE"] = "v2"                       # PSO luôn dùng không gian v2 (để so với BO v2)
ALGO = os.environ.get("TUNE_ALGO", "pso").lower()   # pso | ga
assert ALGO in ("pso", "ga"), f"TUNE_ALGO phải là pso hoặc ga, nhận {ALGO!r}"
assert os.environ["BO_MODEL"] == "LSTM", "Bài 2 chỉ dùng LSTM"
JOB = os.environ.get("PSO_JOB")                     # tiến trình con: chỉ chấm 1 bộ tham số (xem PSO_PARALLEL)
os.environ["BO_WORKER"] = "1" if JOB else "0"       # tiến trình chính chạy phép thử rò rỉ trước khi tối ưu
_mode = {"val": "val", "expanding": "cv_expanding",
         "sliding": f"cv_sliding{os.environ.get('BO_WINDOW', '730')}"}[os.environ.get("BO_CV", "expanding")] + "_v2"
_root = Path(os.environ.get("DUBAOHUE_ROOT", Path(__file__).resolve().parents[1]))
os.environ["BO_OUT"] = os.environ.get("PSO_OUT", str(_root / "results" / f"{ALGO}_{_mode}"))

# chạy bo_tuning.py tới trước phần tạo study: dữ liệu, fold, space_v2, DEFAULT, cv_score, leak_test, objective
BO = Path(__file__).with_name("bo_tuning.py")
_src = BO.read_text(encoding="utf-8")
exec(compile(_src[:_src.index('name = f"{MODEL}|{EXOG}|{MODE}"')], str(BO), "exec"))

if JOB:   # ---- tiến trình con: học + chấm 4 fold cho đúng 1 bộ tham số, ghi kết quả ra file JSON rồi thoát
    _job = json.loads(Path(JOB).read_text(encoding="utf-8"))
    _t = optuna.trial.FixedTrial(_job["params"])
    try:
        _res = {"value": objective(_t), "state": "COMPLETE"}
    except Exception as e:                           # tổ hợp không hợp lệ / lỗi học → ghi FAIL như BO
        _res = {"value": None, "state": "FAIL", "error": repr(e)}
    _res |= {"params": _job["params"], "user_attrs": dict(_t.user_attrs)}
    Path(JOB).with_suffix(".out.json").write_text(json.dumps(_res, ensure_ascii=False), encoding="utf-8")
    sys.exit(0)

N_EVALS = int(os.environ.get("PSO_EVALS", "60"))
PARALLEL = int(os.environ.get("PSO_PARALLEL", "1"))
THREADS = os.environ.get("PSO_THREADS", "12")
SWARM = int(os.environ.get("PSO_SWARM", "10"))
PSO_SEED = int(os.environ.get("PSO_SEED", "42"))
MAX_ITERS = int(os.environ.get("PSO_MAX_ITERS", "20"))
W, C1, C2, VMAX = 0.7298, 1.49618, 1.49618, 0.25
GA_TOUR = int(os.environ.get("GA_TOUR", "3"))
GA_PCX = float(os.environ.get("GA_PCX", "0.9"))
GA_SIGMA = float(os.environ.get("GA_SIGMA", "0.15"))
GA_FROM = os.environ.get("GA_FROM")                 # journal PSO cùng bài: lấy lại điểm thế hệ 0 (trùng vòng 0)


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
name = f"{MODEL}|{EXOG}|{ALGO}_{MODE}"
tag = name.replace("|", "__").replace("+", "_")
KEY = f"{MODEL}|{EXOG}"
_jf = str(BO_OUT / f"{tag}.journal")
storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(
    _jf, lock_obj=optuna.storages.journal.JournalFileOpenLock(_jf)))
study = optuna.create_study(study_name=name, storage=storage, direction="minimize", load_if_exists=True,
                            sampler=optuna.samplers.RandomSampler(seed=PSO_SEED))   # không dùng: mọi lần đều enqueue
optuna.logging.set_verbosity(optuna.logging.WARNING)

DISTS = {name_: (optuna.distributions.CategoricalDistribution(dom) if kind == "cat" else
                 optuna.distributions.FloatDistribution(dom[0], dom[1], log=dom[2])) for name_, kind, dom in DIMS}

# vị trí ban đầu (rút từ rng TRƯỚC mọi thứ khác → PSO và GA cùng seed có cùng 10 điểm xuất phát)
rng = np.random.default_rng(PSO_SEED)
D = len(DIMS)
X = rng.random((SWARM, D))
X[0] = DEF_X                                       # hạt/cá thể đầu = bộ mặc định (như lần thử đầu của BO)

if ALGO == "ga" and GA_FROM and not study.trials:
    # thế hệ 0 của GA trùng vòng 0 của PSO → chép điểm đã có sang journal GA thay vì học lại
    _src_st = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(GA_FROM))
    _src_tr = optuna.load_study(study_name=optuna.get_all_study_names(_src_st)[0], storage=_src_st).trials
    _gen0 = {key(decode(x)) for x in X}
    _copied = set()
    for tr in _src_tr:
        k = key(tr.params)
        if tr.state.name == "COMPLETE" and k in _gen0 and k not in _copied:
            study.add_trial(optuna.trial.create_trial(params=tr.params, distributions=tr.distributions,
                                                      value=tr.value, user_attrs=tr.user_attrs | {"tu_pso": True}))
            _copied.add(k)
    print(f"[{name}] thế hệ 0: lấy lại {len(_copied)}/{len(_gen0)} điểm từ journal PSO {GA_FROM}", flush=True)

NGAT = "tiến trình con không ghi kết quả"   # lỗi này = tiến trình con bị giết, không ghi được kết quả
CACHE = {}          # khoá bộ tham số → sMAPE (lần lỗi = +∞); nạp lại từ journal khi chạy tiếp
for tr in study.trials:
    if tr.state.name == "COMPLETE":
        CACHE[key(tr.params)] = tr.value
    elif tr.state.name == "FAIL" and not str(tr.user_attrs.get("error", "")).startswith(NGAT):
        CACHE[key(tr.params)] = math.inf
    # FAIL do tiến trình con bị giết (tắt máy/mất điện giữa chừng) KHÔNG phải lỗi của bộ tham số → bỏ qua, học lại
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


def evaluate_parallel(batch):
    """Học song song các bộ tham số chưa chấm (mỗi bộ 1 tiến trình con), ghi vào journal + CACHE."""
    global n_learn
    jobs_dir = BO_OUT / f"_{ALGO}_jobs"
    jobs_dir.mkdir(exist_ok=True)
    env = os.environ | {"OMP_NUM_THREADS": THREADS, "MKL_NUM_THREADS": THREADS}
    todo, running = list(enumerate(batch)), []
    t0 = time.time()
    while todo or running:
        while todo and len(running) < PARALLEL:
            j, p = todo.pop(0)
            f = jobs_dir / f"{tag}_{n_learn + j:03d}.json"
            f.with_suffix(".out.json").unlink(missing_ok=True)
            f.write_text(json.dumps({"params": p}, ensure_ascii=False), encoding="utf-8")
            log = open(f.with_suffix(".log"), "w", encoding="utf-8")
            running.append((p, f, log, subprocess.Popen([sys.executable, str(Path(__file__).resolve())],
                                                        env=env | {"PSO_JOB": str(f)}, stdout=log, stderr=log)))
        time.sleep(5)
        for item in [r for r in running if r[3].poll() is not None]:
            running.remove(item)
            p, f, log, _ = item
            log.close()
            out = f.with_suffix(".out.json")
            r = json.loads(out.read_text(encoding="utf-8")) if out.exists() else \
                {"state": "FAIL", "value": None, "user_attrs": {}, "error": NGAT}
            ok = r["state"] == "COMPLETE"
            study.add_trial(optuna.trial.create_trial(
                params=p, distributions={k: DISTS[k] for k in p}, value=r["value"] if ok else None,
                user_attrs=r["user_attrs"] | ({} if ok else {"error": r.get("error")}),
                state=optuna.trial.TrialState.COMPLETE if ok else optuna.trial.TrialState.FAIL))
            CACHE[key(p)] = r["value"] if ok else math.inf
            print(f"[{name}]   xong 1 hạt: {r['value'] if ok else 'LỖI ' + str(r.get('error'))} "
                  f"({time.time() - t0:.0f}s từ đầu lô)", flush=True)
    n_learn += len(batch)


# ------------------------------------------------------------------ chấm cả đàn / quần thể (dùng chung PSO và GA)
BEST_F = math.inf
hist = []
VISITED = set()     # các bộ tham số đã đi qua trên CHÍNH quỹ đạo này (khác CACHE = mọi bộ trong journal):
                    # GA so trùng bằng VISITED để khi chạy tiếp, quỹ đạo đi lại y hệt lần chạy đầu
UNIT = "hạt" if ALGO == "pso" else "cá thể"


def score_all(Xs, it):
    """Chấm lần lượt các vị trí Xs (theo thứ tự), dừng khi hết ngân sách. Trả danh sách điểm (có thể ngắn hơn Xs).
    PSO_PARALLEL > 1: trước đó học song song mọi vị trí CHƯA chấm (trong ngân sách), rồi vòng lặp chỉ đọc lại CACHE."""
    global BEST_F
    if PARALLEL > 1:
        batch, seen, budget = [], set(), n_learn
        for x in Xs:
            p = decode(x)
            if key(p) in CACHE or key(p) in seen:
                continue
            if budget >= N_EVALS:
                break
            batch.append(p)
            seen.add(key(p))
            budget += 1
        if batch:
            print(f"[{name}] vòng {it}: học song song {len(batch)} {UNIT} ({PARALLEL} cùng lúc, {THREADS} luồng/{UNIT})",
                  flush=True)
            evaluate_parallel(batch)
    fs = []
    for i, x in enumerate(Xs):
        if key(decode(x)) not in CACHE and n_learn >= N_EVALS:
            break
        t0 = time.time()
        f = evaluate(decode(x))
        VISITED.add(key(decode(x)))
        fs.append(f)
        BEST_F = min(BEST_F, f)
        hist.append(dict(iter=it, particle=i, value=f, gbest=BEST_F, n_learn=n_learn))
        print(f"[{name}] vòng {it} {UNIT} {i}: {f:.3f} ({time.time() - t0:.0f}s) | tốt nhất {BEST_F:.3f} "
              f"| đã học {n_learn}/{N_EVALS}", flush=True)
    return fs


print(f"[{name}] {ALGO.upper()}: {D} tham số, {SWARM} {UNIT}, ngân sách {N_EVALS} lần học", flush=True)

if ALGO == "pso":
    # ------------------------------------------------------------------ vòng lặp PSO
    V = rng.uniform(-VMAX, VMAX, (SWARM, D)) * 0.5
    PB_X, PB_F = X.copy(), np.full(SWARM, math.inf)
    G_X, G_F = X[0].copy(), math.inf
    for it in range(MAX_ITERS):
        fs = score_all(X, it)
        for i, f in enumerate(fs):
            if f < PB_F[i]:
                PB_X[i], PB_F[i] = X[i].copy(), f
            if f < G_F:
                G_X, G_F = X[i].copy(), f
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
else:
    # ------------------------------------------------------------------ vòng lặp GA
    def tournament(F):
        """Đấu loại: bốc GA_TOUR cá thể khác nhau, trả chỉ số cá thể có sMAPE nhỏ nhất."""
        cand = rng.choice(SWARM, size=min(GA_TOUR, SWARM), replace=False)
        return cand[np.argmin(F[cand])]

    def mutate(c):
        m = rng.random(D) < 1.0 / D
        c = c.copy()
        c[m] += rng.normal(0.0, GA_SIGMA, m.sum())
        return np.clip(c, 0.0, 1 - 1e-9)

    pop = X
    for it in range(MAX_ITERS):
        fs = score_all(pop, it)
        if n_learn >= N_EVALS or len(fs) < SWARM:
            break
        F = np.array(fs)
        new = [pop[int(np.argmin(F))].copy()]              # tinh hoa: giữ cá thể tốt nhất
        seen = {key(decode(new[0]))}
        while len(new) < SWARM:
            pa, pb = pop[tournament(F)], pop[tournament(F)]
            child = np.where(rng.random(D) < 0.5, pa, pb) if rng.random() < GA_PCX else pa.copy()
            child = mutate(child)
            for _ in range(20):                            # trùng bộ đã chấm/đã có → đột biến lại
                if key(decode(child)) not in VISITED and key(decode(child)) not in seen:
                    break
                child = mutate(child)
            new.append(child)
            seen.add(key(decode(child)))
        pop = np.array(new)

# ------------------------------------------------------------------ lưu kết quả (cùng định dạng với BO)
pd.DataFrame(hist).to_csv(BO_OUT / f"{tag}_{ALGO}_history.csv", index=False, encoding="utf-8-sig")
df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "datetime_start"))
df.to_csv(BO_OUT / f"{tag}_trials.csv", index=False, encoding="utf-8-sig")
best = study.best_trial
d_tr = next((t for t in study.trials if t.state.name == "COMPLETE" and key(t.params) == key(DEFAULT)), None)
(BO_OUT / f"{tag}_best.json").write_text(json.dumps(
    {"key": KEY, "mode": f"{ALGO}_{MODE}", "algo": ALGO.upper(), "swarm": SWARM, "evals": n_learn, "pso_seed": PSO_SEED,
     "window": WINDOW if CV == "sliding" else None,
     "fold_smape": best.user_attrs.get("fold_smape"), "r2": best.user_attrs.get("r2"),
     "default_r2": d_tr.user_attrs.get("r2") if d_tr else None,
     "default_fold_smape": d_tr.user_attrs.get("fold_smape") if d_tr else None,
     "val_smape_subset": best.value, "trial": best.number,
     "default_val_smape_subset": d_tr.value if d_tr else None,
     "params": json.loads(best.user_attrs["params"])}, ensure_ascii=False, indent=1), encoding="utf-8")
print("XONG", name, "tốt nhất", best.value, best.user_attrs["params"], flush=True)
