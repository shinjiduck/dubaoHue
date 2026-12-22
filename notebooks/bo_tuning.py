"""Tối ưu siêu tham số bằng Bayesian Optimization (Optuna, bộ lấy mẫu TPE) cho các mô hình neuralforecast.

Ý tưởng BO: mỗi lần thử chọn một bộ siêu tham số, huấn luyện trên TRAIN, chấm sMAPE trên VALIDATION.
TPE dựng mô hình xác suất "bộ tham số nào cho sMAPE thấp" từ các lần thử trước để chọn bộ tiếp theo
hứa hẹn hơn (thay vì thử ngẫu nhiên). Không bao giờ nhìn TEST.

Dùng CHUNG tiền xử lý, rolling-origin và cách chấm với notebook (chạy lại Cell 1–8 của
sota_baseline_colab.py), nên kết quả so được trực tiếp với Thực nghiệm 1/2.

Hàm mục tiêu = sMAPE trung bình 4 di tích của dự báo các ngày 1…30 (= "chân trời 30 ngày", gồm cả 1, 7, 14).
Để tiết kiệm thời gian, khi tìm kiếm chỉ chấm 1/3 số ngày gốc của validation (cách 3 ngày một ngày gốc);
bộ tốt nhất sau đó được chấm lại đầy đủ ở notebook.

Kiểm định chéo theo thời gian (BO_CV, GVHD duyệt 12/12/2026: chia fold theo thời gian, KHÔNG trộn các năm vì rò rỉ):
4 fold liên tiếp, mỗi fold học trên dữ liệu TRƯỚC giai đoạn chấm rồi dự báo trượt từng ngày gốc trong giai đoạn đó:
  fold 1  01/11/2024–28/02/2025  Tết 2025          fold 2  01/03/2025–30/06/2025  30/4, đầu hè
  fold 3  01/07/2025–30/09/2025  hè                fold 4  01/10/2025–26/01/2026  mùa lũ, mùa đông
Điểm = sMAPE trung bình 4 fold → bộ tham số phải tốt quanh năm, không chỉ hợp một mùa. Test không bao giờ được dùng.
  BO_CV=expanding : (mặc định) cửa sổ mở rộng – học mọi dữ liệu từ đầu (11/2022) tới (ngày đầu fold − 30)
  BO_CV=sliding   : cửa sổ trượt cố định – chỉ học BO_WINDOW ngày gần nhất (mặc định 730 = 2 năm)
  BO_CV=val       : chỉ 1 tập validation (cách cũ, để so sánh)
Chống rò rỉ: học tới (ngày đầu fold − 30) nên mọi ngày gốc dự báo đều sau ngày cuối được học (giao thức đã chốt);
assert cứng ở mỗi fold; worker 0 chạy phép thử nhiễu (leak_test) trước khi tối ưu – rò rỉ thì dừng ngay.
Mỗi fold chuẩn hoá lại (log1p + z-score) bằng trung bình/độ lệch chuẩn CHỈ của phần dữ liệu học của fold đó.
Khi chấm cuối bằng notebook với cửa sổ trượt, đặt TRAIN_WINDOW = BO_WINDOW cho khớp.

Chạy song song: nhiều tiến trình cùng một bài toán (cùng file journal) — Optuna tự chia việc.
Biến môi trường:
  DUBAOHUE_ROOT  thư mục repo        BO_OUT  thư mục kết quả (mặc định results/bo_<chế độ>)
  BO_CV          expanding | sliding | val                      BO_WINDOW  số ngày cửa sổ trượt (730)
  BO_MODEL       tên mô hình         BO_EXOG cấu hình biến (goc, lich, sukien, lich+sukien)
  BO_TRIALS      số lần thử hoàn thành cần có (mặc định 50)   BO_WORKER  số thứ tự tiến trình (seed)
  BO_SPACE       v1 (mặc định, như lần chạy 12/12) | v2 (không gian mở rộng, kết quả ra results/bo_<chế độ>_v2)
                 | v3 (rộng hơn nữa theo góp ý GVHD 14/12/2026: tránh kẹt cực trị cục bộ; 20 lần thử ngẫu nhiên đầu)
  SPLIT          tong (mặc định) | ndqt (A1: tách nội địa/quốc tế, xem Cell 4b của notebook) → thư mục thêm "_ndqt"
"""
import json
import os
import time
from pathlib import Path

import optuna

NB = Path(__file__).with_name("sota_baseline_colab.py")
src = NB.read_text(encoding="utf-8")
exec(compile(src[:src.index("# ## Cell 9.")], str(NB), "exec"))   # Cell 1–8: dữ liệu, tiền xử lý, build, rolling_nf

MODEL = os.environ["BO_MODEL"]
EXOG = os.environ.get("BO_EXOG", "goc")
N_TRIALS = int(os.environ.get("BO_TRIALS", "50"))
WORKER = int(os.environ.get("BO_WORKER", "0"))
CV = os.environ.get("BO_CV", "expanding")
assert CV in ("val", "expanding", "sliding"), "BO_CV phải là val, expanding hoặc sliding"
WINDOW = int(os.environ.get("BO_WINDOW", "730"))
SPACE = os.environ.get("BO_SPACE", "v1")          # v1 = không gian của lần chạy 12/12 | v2 = mở rộng (xem space_v2)
assert SPACE in ("v1", "v2", "v3"), "BO_SPACE phải là v1, v2 hoặc v3"
MODE = {"val": "val", "expanding": "cv_expanding", "sliding": f"cv_sliding{WINDOW}"}[CV] \
    + ("" if SPACE == "v1" else f"_{SPACE}") + ("_ndqt" if SPLIT == "ndqt" else "")
NSTART = 20 if SPACE == "v3" else 10              # số lần thử ngẫu nhiên trước khi TPE bắt đầu tập trung
BO_OUT = Path(os.environ.get("BO_OUT", ROOT / "results" / f"bo_{MODE}"))
BO_OUT.mkdir(parents=True, exist_ok=True)
CLS = {c.__name__: c for c in MODEL_CLASSES + EXTRA_CLASSES}[MODEL]
COLS = EXOG_SETS[EXOG]

# ------------------------------------------------------------------ các giai đoạn chấm (fold)
# Giao thức (cách A, đã chốt): mỗi fold học dữ liệu tới (ngày đầu fold − 30); ngày gốc dự báo đầu tiên = chính
# ngày đó → mọi dự báo đều xuất phát SAU ngày cuối được học. Chuẩn hoá riêng từng fold (make_long của notebook).
if CV == "val":
    FOLD_DEF = [(VA.min(), VA.max(), "validation")]
else:
    FOLD_DEF = [("2024-11-01", "2025-02-28", "Tết 2025"), ("2025-03-01", "2025-06-30", "30/4, đầu hè"),
                ("2025-07-01", "2025-09-30", "hè"), ("2025-10-01", "2026-01-26", "lũ, mùa đông")]
KNOWN = TR.union(VA)                               # mọi ngày TRƯỚC test (đã bỏ 01–09/11/2022) – test không bao giờ vào đây


def make_fold(start, end, name, log=None):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    fit_d = learn_dates(KNOWN, start, WINDOW if CV == "sliding" else 0)
    ev = KNOWN[(KNOWN >= start) & (KNOWN <= end)]
    lg = make_long(fit_d, log)                     # z-score bằng thống kê CHỈ của fit_d
    f = dict(name=name, fit=lg[lg.ds.isin(fit_d)], hist=lg[lg.ds <= ev.max()], ev=ev, fit_d=fit_d,
             cut=cutoffs_for(ev)[::3], mu=MU, sd=SD)   # 1/3 số ngày gốc khi tìm kiếm
    # kiểm tra cứng chống rò rỉ
    assert fit_d.max() <= start - pd.Timedelta(days=H), "RÒ RỈ: học quá ngày đầu fold − 30"
    assert f["cut"].min() >= fit_d.max(), "RÒ RỈ: có ngày gốc trước ngày cuối được học"
    assert not fit_d.isin(ev).any() and not ev.isin(TE).any() and not fit_d.isin(TE).any(), "RÒ RỈ: chạm tập chấm/test"
    return f


FOLDS = [make_fold(*f) for f in FOLD_DEF]
for f in FOLDS:
    print(f"[{MODE}] {f['name']:14s} học {f['fit_d'].min().date()} → {f['fit_d'].max().date()} ({len(f['fit_d'])} ngày)"
          f" | chấm {f['ev'].min().date()} → {f['ev'].max().date()} ({len(f['cut'])} ngày gốc)", flush=True)


# ------------------------------------------------------------------ không gian tìm kiếm
# Mỗi khoảng đều chứa giá trị mặc định của thư viện, và lần thử đầu tiên chính là bộ mặc định
# (max_steps của PatchTST bị giới hạn 2000 thay vì 5000 để vừa thời gian CPU).
WIDTH = {"256": 256, "512": 512, "1024": 1024}
POOL = {"2-2-1": [2, 2, 1], "4-2-1": [4, 2, 1], "8-4-1": [8, 4, 1]}
FREQ = {"4-2-1": [4, 2, 1], "8-4-1": [8, 4, 1], "15-5-1": [15, 5, 1]}
BLOCKS = {"1": [1, 1, 1], "2": [2, 2, 2], "3": [3, 3, 3]}


def space(t):
    """Trả về dict siêu tham số cho lần thử t (cùng tên tham số với neuralforecast)."""
    p = {
        "input_size": t.suggest_categorical("input_size", [28, 56, 60, 84, 112, 168]),   # bội của 7 (tuần) + 60 mặc định
        "learning_rate": t.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "max_steps": t.suggest_categorical("max_steps", [300, 500, 1000, 2000]),
        "batch_size": t.suggest_categorical("batch_size", [16, 32, 64]),
        # chuẩn hoá theo cửa sổ (identity = không) – trả lời luôn câu hỏi chuẩn hoá có giúp không
        "scaler_type": t.suggest_categorical("scaler_type", ["identity", "standard", "robust"]),
    }
    if MODEL == "PatchTST":
        pl = t.suggest_categorical("patch_len", [8, 16, 24])
        d = t.suggest_float("dropout", 0.0, 0.4)
        p.update(hidden_size=t.suggest_categorical("hidden_size", [64, 128, 256]),
                 n_heads=t.suggest_categorical("n_heads", [4, 8, 16]),
                 encoder_layers=t.suggest_categorical("encoder_layers", [2, 3, 4]),
                 patch_len=pl, stride=pl // 2, dropout=d, fc_dropout=d)
    elif MODEL == "iTransformer":
        p.update(hidden_size=t.suggest_categorical("hidden_size", [64, 128, 256, 512]),
                 d_ff=t.suggest_categorical("d_ff", [256, 512, 1024, 2048]),
                 n_heads=t.suggest_categorical("n_heads", [4, 8]),
                 e_layers=t.suggest_categorical("e_layers", [1, 2, 3]),
                 dropout=t.suggest_float("dropout", 0.0, 0.4))
    elif MODEL == "TimeMixer":
        p.update(d_model=t.suggest_categorical("d_model", [16, 32, 64]),
                 d_ff=t.suggest_categorical("d_ff", [32, 64, 128]),
                 e_layers=t.suggest_categorical("e_layers", [1, 2, 3, 4]),
                 down_sampling_layers=t.suggest_categorical("down_sampling_layers", [1, 2]),
                 dropout=t.suggest_float("dropout", 0.0, 0.4))
    elif MODEL == "TimeXer":
        p.update(hidden_size=t.suggest_categorical("hidden_size", [128, 256, 512]),
                 d_ff=t.suggest_categorical("d_ff", [256, 512, 1024, 2048]),
                 n_heads=t.suggest_categorical("n_heads", [4, 8]),
                 e_layers=t.suggest_categorical("e_layers", [1, 2, 3]),
                 patch_len=t.suggest_categorical("patch_len", [7, 14, 16]),
                 dropout=t.suggest_float("dropout", 0.0, 0.4))
    elif MODEL == "TSMixerx":
        p.update(n_block=t.suggest_categorical("n_block", [1, 2, 4, 6]),
                 ff_dim=t.suggest_categorical("ff_dim", [32, 64, 128, 256]),
                 dropout=t.suggest_float("dropout", 0.0, 0.5))
    elif MODEL == "NHITS":
        w = WIDTH[t.suggest_categorical("mlp_width", list(WIDTH))]
        p.update(mlp_units=[[w, w]] * 3,
                 n_pool_kernel_size=POOL[t.suggest_categorical("n_pool_kernel_size", list(POOL))],
                 n_freq_downsample=FREQ[t.suggest_categorical("n_freq_downsample", list(FREQ))],
                 dropout_prob_theta=t.suggest_float("dropout_prob_theta", 0.0, 0.4))
    elif MODEL == "NBEATSx":
        w = WIDTH[t.suggest_categorical("mlp_width", list(WIDTH))]
        p.update(mlp_units=[[w, w]] * 3,
                 n_blocks=BLOCKS[t.suggest_categorical("n_blocks", list(BLOCKS))],
                 dropout_prob_theta=t.suggest_float("dropout_prob_theta", 0.0, 0.4))
    return p


# ------------------------------------------------------------------ không gian v2 (BO_SPACE=v2)
# Rút kinh nghiệm từ lần chạy v1:
#  1. input_size: BO chọn đúng trần 168 ở nhiều mô hình → trần quá thấp; mở tới 364 ngày (thấy được cùng kỳ năm trước).
#  2. batch_size của neuralforecast = SỐ CHUỖI mỗi lô. Ta chỉ có 4 chuỗi → 16/32/64 cho kết quả như nhau (tham số
#     vô ích). Tham số thật quyết định số mẫu mỗi bước là windows_batch_size (số cửa sổ lấy mẫu) → tìm cái này.
#  3. Thêm: lịch giảm learning rate (num_lr_decays), hàm mất mát (loss) và các tham số kiến trúc riêng của từng
#     mô hình mà v1 còn để mặc định (khối xu hướng/mùa vụ của NBEATSx, cách gộp/nội suy của NHITS, RevIN...).
# Bộ mặc định của thư viện vẫn nằm trong không gian và là lần thử đầu tiên (DEFAULT_V2).
STACKS = {"I-T-S": ["identity", "trend", "seasonality"],            # mặc định NBEATSx: tự do + xu hướng + mùa vụ
          "I-I-I": ["identity", "identity", "identity"],            # hoàn toàn tự do (như N-BEATS-G)
          "T-S": ["trend", "seasonality"],                          # diễn giải được (như N-BEATS-I)
          "I-T-S-X": ["identity", "trend", "seasonality", "exogenous"]}   # + khối riêng cho biến ngoại sinh


def space_v2(t):
    mv = CLS.MULTIVARIATE                          # mô hình đa biến: 1 cửa sổ chứa cả 4 di tích → cần ít cửa sổ hơn
    p = {
        "input_size": t.suggest_categorical("input_size", [28, 56, 60, 84, 112, 168, 224, 280, 364]),
        "learning_rate": t.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "max_steps": t.suggest_categorical("max_steps", [300, 500, 1000, 2000, 3000]),
        "windows_batch_size": t.suggest_categorical(
            "windows_batch_size", [16, 32, 64, 128, 256] if mv else [128, 256, 512, 1024]),
        "num_lr_decays": t.suggest_categorical("num_lr_decays", [-1, 1, 3]),   # -1 = không giảm learning rate
        # MAE trên thang log ≈ sai số tương đối (gần sMAPE); Huber bớt nhạy ngày đột biến; MSE phạt nặng sai lớn
        "loss": t.suggest_categorical("loss", ["MAE", "HuberLoss", "MSE"]),
        "scaler_type": t.suggest_categorical("scaler_type", ["identity", "standard", "robust"]),
    }
    if MODEL == "PatchTST":
        pl = t.suggest_categorical("patch_len", [8, 16, 24])
        d = t.suggest_float("dropout", 0.0, 0.4)
        p.update(hidden_size=t.suggest_categorical("hidden_size", [64, 128, 256]),
                 n_heads=t.suggest_categorical("n_heads", [4, 8, 16]),
                 encoder_layers=t.suggest_categorical("encoder_layers", [2, 3, 4]),
                 linear_hidden_size=t.suggest_categorical("linear_hidden_size", [128, 256, 512]),
                 attn_dropout=t.suggest_float("attn_dropout", 0.0, 0.3),
                 revin=t.suggest_categorical("revin", [True, False]),
                 patch_len=pl, stride=pl // 2, dropout=d, fc_dropout=d)
    elif MODEL == "iTransformer":
        p.update(hidden_size=t.suggest_categorical("hidden_size", [64, 128, 256, 512]),
                 d_ff=t.suggest_categorical("d_ff", [256, 512, 1024, 2048]),
                 n_heads=t.suggest_categorical("n_heads", [4, 8]),
                 e_layers=t.suggest_categorical("e_layers", [1, 2, 3]),
                 use_norm=t.suggest_categorical("use_norm", [True, False]),
                 dropout=t.suggest_float("dropout", 0.0, 0.4))
    elif MODEL == "TimeMixer":
        p.update(d_model=t.suggest_categorical("d_model", [16, 32, 64]),
                 d_ff=t.suggest_categorical("d_ff", [32, 64, 128]),
                 e_layers=t.suggest_categorical("e_layers", [1, 2, 3, 4]),
                 down_sampling_layers=t.suggest_categorical("down_sampling_layers", [1, 2]),
                 decomp_method=t.suggest_categorical("decomp_method", ["moving_avg", "dft_decomp"]),
                 moving_avg=t.suggest_categorical("moving_avg", [7, 25]),      # 7 = trung bình 1 tuần
                 top_k=t.suggest_categorical("top_k", [3, 5]),
                 use_norm=t.suggest_categorical("use_norm", [True, False]),
                 dropout=t.suggest_float("dropout", 0.0, 0.4))
    elif MODEL == "TimeXer":
        p.update(hidden_size=t.suggest_categorical("hidden_size", [128, 256, 512]),
                 d_ff=t.suggest_categorical("d_ff", [256, 512, 1024, 2048]),
                 n_heads=t.suggest_categorical("n_heads", [4, 8]),
                 e_layers=t.suggest_categorical("e_layers", [1, 2, 3]),
                 patch_len=t.suggest_categorical("patch_len", [7, 14, 16]),
                 use_norm=t.suggest_categorical("use_norm", [True, False]),
                 dropout=t.suggest_float("dropout", 0.0, 0.4))
    elif MODEL == "TSMixerx":
        p.update(n_block=t.suggest_categorical("n_block", [1, 2, 4, 6]),
                 ff_dim=t.suggest_categorical("ff_dim", [32, 64, 128, 256]),
                 revin=t.suggest_categorical("revin", [True, False]),
                 dropout=t.suggest_float("dropout", 0.0, 0.5))
    elif MODEL == "NHITS":
        w = WIDTH[t.suggest_categorical("mlp_width", list(WIDTH))]
        nb = t.suggest_categorical("n_blocks_each", [1, 2, 3])
        p.update(mlp_units=[[w, w]] * 3, n_blocks=[nb] * 3,
                 n_pool_kernel_size=POOL[t.suggest_categorical("n_pool_kernel_size", list(POOL))],
                 n_freq_downsample=FREQ[t.suggest_categorical("n_freq_downsample", list(FREQ))],
                 pooling_mode=t.suggest_categorical("pooling_mode", ["MaxPool1d", "AvgPool1d"]),
                 interpolation_mode=t.suggest_categorical("interpolation_mode", ["linear", "nearest"]),
                 dropout_prob_theta=t.suggest_float("dropout_prob_theta", 0.0, 0.4))
    elif MODEL in ("GRU", "LSTM"):   # LSTM có cùng bộ tham số với GRU
        # GRU của neuralforecast: bộ mã hoá GRU đọc cửa sổ input_size ngày → MLP giải mã ra 30 ngày (kèm biến tương lai)
        p.update(encoder_n_layers=t.suggest_categorical("encoder_n_layers", [1, 2, 3]),
                 encoder_hidden_size=t.suggest_categorical("encoder_hidden_size", [32, 64, 128, 200, 256]),
                 decoder_hidden_size=t.suggest_categorical("decoder_hidden_size", [32, 64, 128, 256]),
                 decoder_layers=t.suggest_categorical("decoder_layers", [1, 2, 3]),
                 encoder_dropout=t.suggest_float("encoder_dropout", 0.0, 0.5))
    elif MODEL == "NBEATSx":
        # khối "exogenous" chỉ có nghĩa khi có biến ngoại sinh → cấu hình goc không có lựa chọn này
        st = STACKS[t.suggest_categorical("stacks", [k for k in STACKS if COLS or not k.endswith("-X")])]
        w = WIDTH[t.suggest_categorical("mlp_width", list(WIDTH))]
        nb = t.suggest_categorical("n_blocks_each", [1, 2, 3])
        p.update(stack_types=st, mlp_units=[[w, w]] * len(st), n_blocks=[nb] * len(st),
                 n_harmonics=t.suggest_categorical("n_harmonics", [1, 2, 4]),      # số sóng sin/cos của khối mùa vụ
                 n_polynomials=t.suggest_categorical("n_polynomials", [1, 2, 3]),  # bậc đa thức của khối xu hướng
                 dropout_prob_theta=t.suggest_float("dropout_prob_theta", 0.0, 0.4))
    return p


DEFAULT = {  # bộ mặc định của thư viện, viết theo tên tham số của không gian tìm kiếm (lần thử đầu tiên)
    "input_size": 60, "learning_rate": 1e-3, "max_steps": 1000, "batch_size": 32, "scaler_type": "identity",
}
DEFAULT.update({
    "PatchTST": dict(learning_rate=1e-4, max_steps=2000, patch_len=16, dropout=0.2, hidden_size=128, n_heads=16,
                     encoder_layers=3),
    "iTransformer": dict(hidden_size=512, d_ff=2048, n_heads=8, e_layers=2, dropout=0.1),
    "TimeMixer": dict(d_model=32, d_ff=32, e_layers=4, down_sampling_layers=1, dropout=0.1),
    "TimeXer": dict(hidden_size=512, d_ff=2048, n_heads=8, e_layers=2, patch_len=16, dropout=0.1),
    "TSMixerx": dict(n_block=2, ff_dim=64, dropout=0.0),
    "NHITS": dict(mlp_width="512", n_pool_kernel_size="2-2-1", n_freq_downsample="4-2-1", dropout_prob_theta=0.0),
    "NBEATSx": dict(mlp_width="512", n_blocks="1", dropout_prob_theta=0.0),
    "GRU": dict(encoder_n_layers=2, encoder_hidden_size=200, decoder_hidden_size=128, decoder_layers=2,
                encoder_dropout=0.0),
    "LSTM": dict(encoder_n_layers=2, encoder_hidden_size=128, decoder_hidden_size=128, decoder_layers=2,
                 encoder_dropout=0.0),        # mặc định thư viện của LSTM: encoder 128 nút (GRU: 200)
}[MODEL])

if SPACE in ("v2", "v3"):   # bộ mặc định của thư viện viết theo tên tham số của space_v2 (đã đối chiếu chữ ký neuralforecast 3.x)
    DEFAULT = {k: v for k, v in DEFAULT.items() if k not in ("batch_size", "n_blocks")}
    DEFAULT.update(windows_batch_size=32 if CLS.MULTIVARIATE else 1024, loss="MAE",
                   num_lr_decays=3 if MODEL in ("NBEATSx", "NHITS") else -1)
    DEFAULT.update({
        "PatchTST": dict(linear_hidden_size=256, attn_dropout=0.0, revin=True),
        "iTransformer": dict(use_norm=True), "TimeXer": dict(use_norm=True),
        "TimeMixer": dict(decomp_method="moving_avg", moving_avg=25, top_k=5, use_norm=True),
        "TSMixerx": dict(revin=True),
        "NHITS": dict(n_blocks_each=1, pooling_mode="MaxPool1d", interpolation_mode="linear"),
        "NBEATSx": dict(stacks="I-T-S", n_blocks_each=1, n_harmonics=2, n_polynomials=2),
        "GRU": dict(windows_batch_size=128),       # mặc định thư viện của GRU là 128 (khác NHITS/NBEATSx 1024)
        "LSTM": dict(windows_batch_size=128),
    }[MODEL])
    space = space_v2   # noqa: F811 – từ đây mọi chỗ gọi space() dùng không gian v2

# ------------------------------------------------------------------ không gian v3 (BO_SPACE=v3)
# Góp ý GVHD 14/12/2026: không gian nhỏ quá → dễ kẹt cực trị cục bộ. v3 mở rộng MỌI chiều của v2 (v2 nằm trọn trong v3):
#  - input_size tới 448 ngày (fold 1 có ~690 ngày học → vẫn đủ cửa sổ), thêm 14
#  - learning_rate 1e-5…3e-2, max_steps tới 5000, windows_batch_size rộng hơn, thêm lịch giảm lr 5 lần
#  - scaler_type thêm minmax, invariant; dropout tới 0,5; kiến trúc: thêm lựa chọn nhỏ hơn và lớn hơn ở mọi tham số;
#    NHITS/NBEATSx thêm độ sâu MLP (1–3 lớp ẩn mỗi khối, mặc định thư viện là 2)
#  - 20 lần thử ngẫu nhiên đầu (v2: 10) để TPE khảo sát rộng trước khi tập trung
# Tổ hợp không hợp lệ (vd. patch_len > input_size) → bỏ qua (TrialPruned), không tính vào số lần thử.
WIDTH3 = {"128": 128, "256": 256, "512": 512, "1024": 1024, "2048": 2048}
POOL3 = POOL | {"1-1-1": [1, 1, 1], "16-8-1": [16, 8, 1]}
FREQ3 = FREQ | {"1-1-1": [1, 1, 1], "24-12-1": [24, 12, 1]}


def space_v3(t):
    mv = CLS.MULTIVARIATE
    p = {
        "input_size": t.suggest_categorical("input_size", [14, 28, 56, 60, 84, 112, 168, 224, 280, 364, 448]),
        "learning_rate": t.suggest_float("learning_rate", 1e-5, 3e-2, log=True),
        "max_steps": t.suggest_categorical("max_steps", [200, 500, 1000, 2000, 3000, 5000]),
        "windows_batch_size": t.suggest_categorical(
            "windows_batch_size", [8, 16, 32, 64, 128, 256, 512] if mv else [64, 128, 256, 512, 1024, 2048]),
        "num_lr_decays": t.suggest_categorical("num_lr_decays", [-1, 1, 3, 5]),
        "loss": t.suggest_categorical("loss", ["MAE", "HuberLoss", "MSE"]),
        "scaler_type": t.suggest_categorical("scaler_type", ["identity", "standard", "robust", "minmax", "invariant"]),
    }
    if MODEL == "PatchTST":
        pl = t.suggest_categorical("patch_len", [4, 7, 8, 14, 16, 24, 28])
        d = t.suggest_float("dropout", 0.0, 0.5)
        p.update(hidden_size=t.suggest_categorical("hidden_size", [32, 64, 128, 256, 512]),
                 n_heads=t.suggest_categorical("n_heads", [2, 4, 8, 16]),
                 encoder_layers=t.suggest_categorical("encoder_layers", [1, 2, 3, 4, 6]),
                 linear_hidden_size=t.suggest_categorical("linear_hidden_size", [64, 128, 256, 512, 1024]),
                 attn_dropout=t.suggest_float("attn_dropout", 0.0, 0.4),
                 revin=t.suggest_categorical("revin", [True, False]),
                 patch_len=pl, stride=max(1, pl // 2), dropout=d, fc_dropout=d)
        if pl > p["input_size"] or p["hidden_size"] % p["n_heads"]:
            raise optuna.TrialPruned()
    elif MODEL == "iTransformer":
        p.update(hidden_size=t.suggest_categorical("hidden_size", [32, 64, 128, 256, 512, 1024]),
                 d_ff=t.suggest_categorical("d_ff", [64, 128, 256, 512, 1024, 2048, 4096]),
                 n_heads=t.suggest_categorical("n_heads", [2, 4, 8, 16]),
                 e_layers=t.suggest_categorical("e_layers", [1, 2, 3, 4]),
                 use_norm=t.suggest_categorical("use_norm", [True, False]),
                 dropout=t.suggest_float("dropout", 0.0, 0.5))
        if p["hidden_size"] % p["n_heads"]:
            raise optuna.TrialPruned()
    elif MODEL == "TimeMixer":
        p.update(d_model=t.suggest_categorical("d_model", [8, 16, 32, 64, 128]),
                 d_ff=t.suggest_categorical("d_ff", [16, 32, 64, 128, 256]),
                 e_layers=t.suggest_categorical("e_layers", [1, 2, 3, 4, 6]),
                 down_sampling_layers=t.suggest_categorical("down_sampling_layers", [1, 2, 3]),
                 decomp_method=t.suggest_categorical("decomp_method", ["moving_avg", "dft_decomp"]),
                 moving_avg=t.suggest_categorical("moving_avg", [7, 15, 25]),   # số lẻ: trung bình trượt đối xứng
                 top_k=t.suggest_categorical("top_k", [2, 3, 5, 7]),
                 use_norm=t.suggest_categorical("use_norm", [True, False]),
                 dropout=t.suggest_float("dropout", 0.0, 0.5))
    elif MODEL == "TimeXer":
        p.update(hidden_size=t.suggest_categorical("hidden_size", [64, 128, 256, 512, 1024]),
                 d_ff=t.suggest_categorical("d_ff", [128, 256, 512, 1024, 2048, 4096]),
                 n_heads=t.suggest_categorical("n_heads", [2, 4, 8, 16]),
                 e_layers=t.suggest_categorical("e_layers", [1, 2, 3, 4]),
                 patch_len=t.suggest_categorical("patch_len", [4, 7, 14, 16, 28]),
                 use_norm=t.suggest_categorical("use_norm", [True, False]),
                 dropout=t.suggest_float("dropout", 0.0, 0.5))
        if p["patch_len"] > p["input_size"] or p["hidden_size"] % p["n_heads"]:
            raise optuna.TrialPruned()
    elif MODEL == "TSMixerx":
        p.update(n_block=t.suggest_categorical("n_block", [1, 2, 3, 4, 6, 8]),
                 ff_dim=t.suggest_categorical("ff_dim", [16, 32, 64, 128, 256, 512]),
                 revin=t.suggest_categorical("revin", [True, False]),
                 dropout=t.suggest_float("dropout", 0.0, 0.5))
    elif MODEL == "NHITS":
        w = WIDTH3[t.suggest_categorical("mlp_width", list(WIDTH3))]
        depth = t.suggest_categorical("mlp_depth", [1, 2, 3])          # số lớp ẩn của MLP trong mỗi khối
        nb = t.suggest_categorical("n_blocks_each", [1, 2, 3, 4])
        p.update(mlp_units=[[w] * depth] * 3, n_blocks=[nb] * 3,
                 n_pool_kernel_size=POOL3[t.suggest_categorical("n_pool_kernel_size", list(POOL3))],
                 n_freq_downsample=FREQ3[t.suggest_categorical("n_freq_downsample", list(FREQ3))],
                 pooling_mode=t.suggest_categorical("pooling_mode", ["MaxPool1d", "AvgPool1d"]),
                 interpolation_mode=t.suggest_categorical("interpolation_mode", ["linear", "nearest"]),
                 dropout_prob_theta=t.suggest_float("dropout_prob_theta", 0.0, 0.5))
    elif MODEL in ("GRU", "LSTM"):   # LSTM có cùng bộ tham số với GRU
        p.update(encoder_n_layers=t.suggest_categorical("encoder_n_layers", [1, 2, 3, 4]),
                 encoder_hidden_size=t.suggest_categorical("encoder_hidden_size", [16, 32, 64, 128, 200, 256, 512]),
                 decoder_hidden_size=t.suggest_categorical("decoder_hidden_size", [16, 32, 64, 128, 256, 512]),
                 decoder_layers=t.suggest_categorical("decoder_layers", [1, 2, 3, 4]),
                 encoder_dropout=t.suggest_float("encoder_dropout", 0.0, 0.5))
    elif MODEL == "NBEATSx":
        st = STACKS[t.suggest_categorical("stacks", [k for k in STACKS if COLS or not k.endswith("-X")])]
        w = WIDTH3[t.suggest_categorical("mlp_width", list(WIDTH3))]
        depth = t.suggest_categorical("mlp_depth", [1, 2, 3])
        nb = t.suggest_categorical("n_blocks_each", [1, 2, 3, 4])
        p.update(stack_types=st, mlp_units=[[w] * depth] * len(st), n_blocks=[nb] * len(st),
                 n_harmonics=t.suggest_categorical("n_harmonics", [1, 2, 4, 8]),
                 n_polynomials=t.suggest_categorical("n_polynomials", [1, 2, 3, 4]),
                 dropout_prob_theta=t.suggest_float("dropout_prob_theta", 0.0, 0.5))
    return p


if SPACE == "v3":   # mặc định thư viện = mặc định v2 + MLP 2 lớp ẩn (mlp_units=[[w, w]]*k) ở NHITS/NBEATSx
    if MODEL in ("NHITS", "NBEATSx"):
        DEFAULT["mlp_depth"] = 2
    space = space_v3   # noqa: F811 – từ đây mọi chỗ gọi space() dùng không gian v3


def score_fc(fc, ev):
    """(sMAPE %, R²) trung bình 4 di tích trên mọi dự báo bước 1…30 có ngày đích trong `ev` (bỏ ngày bất thường).
    sMAPE dùng để CHỌN tham số; R² (riêng từng di tích rồi trung bình, như notebook) chỉ để theo dõi/vẽ hình."""
    fc = keep_eval(fc, ev)
    fc["y"] = [Y.at[d, s] for d, s in zip(fc.ds, fc.unique_id)]
    fc = fc[[not ABN.at[d, s] for d, s in zip(fc.ds, fc.unique_id)]]
    e = 200 * (fc.y - fc.yhat).abs() / (fc.y.abs() + fc.yhat.abs()).where(lambda x: x > 0)
    r2 = fc.groupby("unique_id").apply(lambda g: 1 - ((g.y - g.yhat) ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum())
    return float(e.fillna(0).groupby(fc.unique_id).mean().mean()), float(r2.mean())


def smape_val(fc, ev):
    return score_fc(fc, ev)[0]


def fit_predict(f, params, cutoffs):
    """Học trên fold f rồi dự báo rolling từ các ngày gốc `cutoffs` (số vé gốc)."""
    global MU, SD                                  # to_raw() của notebook đọc MU, SD → đặt theo fold
    MU, SD = f["mu"], f["sd"]
    set_seed()
    model = build(CLS, COLS, params=params)
    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(df=f["fit"])
    return rolling_nf(nf, model, f["hist"], cutoffs)


def cv_score(t, params):
    """Điểm = trung bình sMAPE các fold (lưu cả từng fold để xem độ ổn định giữa các mùa)."""
    scores, r2s = [], []
    for f in FOLDS:
        sc, r2 = score_fc(fit_predict(f, params, f["cut"]), f["ev"])
        if not np.isfinite(sc):
            raise ValueError(f"sMAPE không hữu hạn ở fold {f['name']}")
        scores.append(sc)
        r2s.append(r2)
    t.set_user_attr("fold_smape", [round(x, 3) for x in scores])
    t.set_user_attr("fold_r2", [round(x, 4) for x in r2s])
    t.set_user_attr("r2", round(float(np.mean(r2s)), 4))       # chỉ theo dõi, không dùng để chọn
    t.set_user_attr("fold_std", round(float(np.std(scores)), 3))
    return float(np.mean(scores))


def leak_test():
    """Phép thử nhiễu (chạy 1 lần trên CPU, mô hình mặc định học 5 bước – vài chục giây):
    1. Làm hỏng mọi số vé SAU ngày cuối được học T của fold đầu (+3 trên thang log), học lại, dự báo từ ngày gốc T
       → phải GIỐNG HỆT. Nếu khác: mô hình (trọng số hoặc chuẩn hoá) đã nhìn thấy dữ liệu sau ngày gốc = RÒ RỈ.
    2. Đối chứng: làm hỏng dữ liệu TRƯỚC T → dự báo phải THAY ĐỔI (chứng minh phép thử đủ nhạy để bắt rò rỉ)."""
    f0 = FOLD_DEF[0]
    T = learn_dates(KNOWN, pd.Timestamp(f0[0]), WINDOW if CV == "sliding" else 0).max()
    prm = space(optuna.trial.FixedTrial(DEFAULT)) | {"max_steps": 5, "accelerator": "cpu", "devices": 1}
    base = make_fold(*f0)
    p_ok = fit_predict(base, prm, [T])
    after, before = LOG.copy(), LOG.copy()
    after.loc[after.index > T] += 3.0
    before.loc[(before.index <= T) & (before.index > T - pd.Timedelta(days=200))] += 3.0
    p_after = fit_predict(make_fold(*f0, log=after), prm, [T])
    p_before = fit_predict(make_fold(*f0, log=before), prm, [T])
    assert np.allclose(p_ok.yhat, p_after.yhat, rtol=1e-5), "RÒ RỈ: dự báo đổi khi sửa dữ liệu sau ngày cuối được học"
    assert not np.allclose(p_ok.yhat, p_before.yhat), "Phép thử không đủ nhạy (sửa dữ liệu quá khứ mà dự báo không đổi)"
    print(f"KIỂM TRA RÒ RỈ OK: sửa dữ liệu sau {T.date()} → dự báo giữ nguyên; sửa trước đó → dự báo đổi", flush=True)


if WORKER == 0:
    leak_test()


def objective(t):
    params = space(t)
    t0 = time.time()
    s = cv_score(t, params)
    t.set_user_attr("seconds", round(time.time() - t0))
    t.set_user_attr("params", json.dumps(params))
    return s


name = f"{MODEL}|{EXOG}|{MODE}"
tag = name.replace("|", "__").replace("+", "_")
KEY = f"{MODEL}|{EXOG}"                            # khoá trong params.json (notebook đọc theo khoá này)
_jf = str(BO_OUT / f"{tag}.journal")
storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(
    _jf, lock_obj=optuna.storages.journal.JournalFileOpenLock(_jf)))   # khoá kiểu mở file (Windows không cho symlink)
sampler = optuna.samplers.TPESampler(seed=SEED + WORKER, n_startup_trials=NSTART, multivariate=True,
                                     constant_liar=True)   # constant_liar: tránh các tiến trình song song thử trùng
study = optuna.create_study(study_name=name, storage=storage, sampler=sampler, direction="minimize",
                            load_if_exists=True)
if WORKER == 0 and len(study.trials) == 0:
    study.enqueue_trial(DEFAULT)                    # lần thử đầu = mặc định → BO không bao giờ kém mặc định trên validation

optuna.logging.set_verbosity(optuna.logging.WARNING)


def n_done(st):
    return sum(tr.state == optuna.trial.TrialState.COMPLETE for tr in st.trials)


def log_cb(st, tr):
    print(f"[{name} w{WORKER}] #{tr.number} {tr.state.name} value={tr.value} {tr.user_attrs.get('seconds')}s "
          f"| tốt nhất {st.best_value:.3f} | xong {n_done(st)}/{N_TRIALS}", flush=True)
    if n_done(st) >= N_TRIALS:
        st.stop()


# lặp tới khi đủ N_TRIALS lần thử hoàn thành (lần lỗi do tổ hợp tham số không hợp lệ không tính), tối đa 1,5×
while n_done(study) < N_TRIALS and len(study.trials) < int(N_TRIALS * (3 if SPACE == "v3" else 1.5)):
    study.optimize(objective, n_trials=1, catch=(Exception,), callbacks=[log_cb])

# ------------------------------------------------------------------ lưu kết quả (tiến trình nào xong cũng ghi lại)
df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "datetime_start"))
df.to_csv(BO_OUT / f"{tag}_trials.csv", index=False, encoding="utf-8-sig")
best = study.best_trial
(BO_OUT / f"{tag}_best.json").write_text(json.dumps(
    {"key": KEY, "mode": MODE, "window": WINDOW if CV == "sliding" else None,
     "fold_smape": best.user_attrs.get("fold_smape"), "r2": best.user_attrs.get("r2"),
     "default_r2": study.trials[0].user_attrs.get("r2") if study.trials else None,
     "default_fold_smape": study.trials[0].user_attrs.get("fold_smape") if study.trials else None,
     "val_smape_subset": best.value, "trial": best.number, "default_val_smape_subset":
     study.trials[0].value if study.trials and study.trials[0].state.name == "COMPLETE" else None,
     "params": json.loads(best.user_attrs["params"])}, ensure_ascii=False, indent=1), encoding="utf-8")
print("XONG", name, "tốt nhất", best.value, best.user_attrs["params"])
