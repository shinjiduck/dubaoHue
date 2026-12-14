"""Chọn TUỲ CHỌN DỰ BÁO cho mô hình nền tảng (TimesFM-3, Chronos-2) bằng kiểm định chéo 4 fold theo thời gian.

Mô hình nền tảng dùng zero-shot: KHÔNG học lại trọng số, nên không có siêu tham số huấn luyện. Nhưng cách đưa dữ
liệu vào / lấy dự báo ra vẫn là lựa chọn của mình (xem Cell 9 của sota_baseline_colab.py):
  chung      log (đưa log1p số vé), ctx (số ngày lịch sử đưa vào: 0 = toàn bộ, 730, 365)
  Chronos-2  cross (cross-learning: dự báo chung 4 di tích của cùng ngày gốc)
  TimesFM-3  sym (trung bình đối xứng), znorm (chuẩn hoá z), detrend (khử xu hướng), revin (RevIN lặp)
Chấm giống hệt bo_tuning.py: 4 fold (Tết 2025, 30/4–đầu hè, hè, lũ–đông), điểm = sMAPE trung bình 4 fold của dự báo
các ngày 1…30, chấm 1/3 số ngày gốc. Test không bao giờ được dùng. Lần thử đầu = mặc định của thư viện.
Không gian nhỏ (≤ FM_TRIALS tổ hợp) thì thử HẾT; lớn hơn thì dùng TPE (Optuna) như BO.

Chống rò rỉ: mô hình không học nên chỉ cần dữ liệu đưa vào ≤ ngày gốc. Phép thử nhiễu chạy trước khi tối ưu:
sửa số vé SAU ngày gốc → dự báo phải giữ nguyên; sửa TRƯỚC → phải đổi (ở cả bộ mặc định và bộ "bật mọi tuỳ chọn").

Biến môi trường: DUBAOHUE_ROOT, FM_MODEL (TimesFM-3 | Chronos-2), FM_EXOG (goc, lich, sukien, lich+sukien),
FM_TRIALS (mặc định 30), FM_OUT (mặc định results/fm_cv_expanding). Gộp kết quả: python gpu/collect_params.py <FM_OUT>
→ params.json, chấm cuối bằng FM_PARAMS=<FM_OUT>/params.json bash gpu/run_eval.sh ...
"""
import itertools
import json
import os
import time
from pathlib import Path

import optuna

NB = Path(__file__).with_name("sota_baseline_colab.py")
src = NB.read_text(encoding="utf-8")
exec(compile(src[:src.index("# ## Cell 10.")], str(NB), "exec"))   # Cell 1–9: dữ liệu, tiền xử lý, mô hình nền tảng

MODEL = os.environ["FM_MODEL"]
EXOG = os.environ.get("FM_EXOG", "goc")
N_TRIALS = int(os.environ.get("FM_TRIALS", "30"))
OUTD = Path(os.environ.get("FM_OUT", ROOT / "results" / "fm_cv_expanding"))
OUTD.mkdir(parents=True, exist_ok=True)
FN, COLS = FOUNDATION[MODEL], EXOG_SETS[EXOG]

# Không gian tuỳ chọn (giá trị đầu tiên của mỗi tuỳ chọn = mặc định)
SPACE = {"log": [False, True], "ctx": [0, 730, 365]}
SPACE |= {"cross": [False, True]} if MODEL == "Chronos-2" else \
    {"sym": [False, True], "znorm": [False, True], "detrend": [True, False], "revin": [True, False]}
DEFAULT = {k: v[0] for k, v in SPACE.items()}
assert DEFAULT == FM_DEFAULT[MODEL], "mặc định ở đây phải khớp FM_DEFAULT của notebook"

# ------------------------------------------------------------------ 4 fold (giống bo_tuning.py)
FOLD_DEF = [("2024-11-01", "2025-02-28", "Tết 2025"), ("2025-03-01", "2025-06-30", "30/4, đầu hè"),
            ("2025-07-01", "2025-09-30", "hè"), ("2025-10-01", "2026-01-26", "lũ, mùa đông")]
KNOWN = TR.union(VA)                               # mọi ngày trước test – test không bao giờ vào đây
FOLDS = []
for a, b, name in FOLD_DEF:
    ev = KNOWN[(KNOWN >= pd.Timestamp(a)) & (KNOWN <= pd.Timestamp(b))]
    assert not ev.isin(TE).any(), "RÒ RỈ: fold chạm test"
    FOLDS.append(dict(name=name, ev=ev, cut=cutoffs_for(ev)[::3]))
    print(f"{name:14s} chấm {ev.min().date()} → {ev.max().date()} ({len(FOLDS[-1]['cut'])} ngày gốc)", flush=True)


def score_fc(fc, ev):
    """(sMAPE %, R²) trung bình 4 di tích, mọi bước 1…30 có ngày đích trong `ev`, bỏ ngày bất thường (như bo_tuning).
    sMAPE để chọn; R² chỉ để theo dõi/vẽ hình."""
    fc = keep_eval(fc, ev)
    fc["y"] = [Y.at[d, s] for d, s in zip(fc.ds, fc.unique_id)]
    fc = fc[[not ABN.at[d, s] for d, s in zip(fc.ds, fc.unique_id)]]
    e = 200 * (fc.y - fc.yhat).abs() / (fc.y.abs() + fc.yhat.abs()).where(lambda x: x > 0)
    r2 = fc.groupby("unique_id").apply(lambda g: 1 - ((g.y - g.yhat) ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum())
    return float(e.fillna(0).groupby(fc.unique_id).mean().mean()), float(r2.mean())


def cv_score(opts):
    res = [score_fc(FN(f["cut"], COLS, opts), f["ev"]) for f in FOLDS]
    sc = [s for s, _ in res]
    if not all(np.isfinite(sc)):
        raise ValueError(f"sMAPE không hữu hạn: {sc}")
    return float(np.mean(sc)), [round(x, 3) for x in sc], float(np.mean([r for _, r in res]))


# ------------------------------------------------------------------ phép thử nhiễu chống rò rỉ
def leak_test():
    global Y_IN
    c = FOLDS[0]["cut"][len(FOLDS[0]["cut"]) // 2]
    cuts = pd.DatetimeIndex([c, c + pd.Timedelta(days=10)])   # 2 ngày gốc chung 1 lần gọi: ngày gốc c không được
    allon = {k: v[-1] for k, v in SPACE.items()}               # thấy dữ liệu của ngày gốc sau nó (kể cả cross-learning)
    saved = Y_IN.copy()
    for opts in (DEFAULT, allon):
        base = FN(cuts, COLS, opts)
        base = base[base.cutoff == c].yhat.to_numpy()
        Y_IN = saved.copy()
        Y_IN.loc[Y_IN.index > c] *= 10
        after = FN(cuts, COLS, opts)
        Y_IN = saved.copy()
        Y_IN.loc[(Y_IN.index <= c) & (Y_IN.index > c - pd.Timedelta(days=60))] *= 10
        before = FN(cuts, COLS, opts)
        Y_IN = saved.copy()
        assert np.allclose(base, after[after.cutoff == c].yhat, rtol=1e-4), f"RÒ RỈ: {MODEL} {opts}"
        assert not np.allclose(base, before[before.cutoff == c].yhat), "Phép thử không đủ nhạy"
    print(f"KIỂM TRA RÒ RỈ OK: {MODEL}[{EXOG}] – sửa dữ liệu sau {c.date()} → dự báo giữ nguyên; sửa trước → đổi",
          flush=True)


leak_test()

# ------------------------------------------------------------------ tìm kiếm
rows = []


def evaluate(opts, number):
    t0 = time.time()
    s, folds, r2 = cv_score(opts)
    rows.append(dict(number=number, value=s, r2=round(r2, 4), fold_smape=folds, seconds=round(time.time() - t0), **opts))
    print(f"[{MODEL}|{EXOG}] #{number} sMAPE {s:.3f} R² {r2:.3f} {folds} {opts} {rows[-1]['seconds']}s", flush=True)
    return s


grid = [dict(zip(SPACE, v)) for v in itertools.product(*SPACE.values())]
if len(grid) <= N_TRIALS:                          # không gian nhỏ → thử hết (mặc định là tổ hợp đầu tiên)
    for i, opts in enumerate(grid):
        evaluate(opts, i)
else:                                              # không gian lớn → TPE, lần thử đầu = mặc định
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial(DEFAULT)
    seen = set()

    def objective(t):
        opts = {k: t.suggest_categorical(k, v) for k, v in SPACE.items()}
        key = tuple(opts.values())
        if key in seen:                            # TPE đề xuất trùng → bỏ, không tốn thời gian chấm lại
            raise optuna.TrialPruned()
        seen.add(key)
        return evaluate(opts, t.number)

    while len(rows) < N_TRIALS and len(study.trials) < N_TRIALS * 4:
        study.optimize(objective, n_trials=1)

df = pd.DataFrame(rows)
tag = f"{MODEL}__{EXOG}".replace("+", "_")
df.to_csv(OUTD / f"{tag}_trials.csv", index=False, encoding="utf-8-sig")
best, dflt = df.loc[df.value.idxmin()], df.iloc[0]
opts = {k: (bool(best[k]) if isinstance(SPACE[k][0], bool) else int(best[k])) for k in SPACE}
(OUTD / f"{tag}_best.json").write_text(json.dumps(   # cùng định dạng với bo_tuning → gộp bằng gpu/collect_params.py
    {"key": f"{MODEL}|{EXOG}", "mode": "fm_cv_expanding", "fold_smape": best.fold_smape,
     "r2": float(best.r2), "default_r2": float(dflt.r2),
     "default_fold_smape": dflt.fold_smape, "val_smape_subset": float(best.value),
     "default_val_smape_subset": float(dflt.value), "trial": int(best.number), "params": opts},
    ensure_ascii=False, indent=1), encoding="utf-8")
print("XONG", MODEL, EXOG, f"mặc định {dflt.value:.3f} → tốt nhất {best.value:.3f}", opts)
