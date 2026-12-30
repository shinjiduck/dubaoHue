#!/usr/bin/env bash
# [CHẠY Ở MÁY GPU] BÀI 2: LSTM [lich+sukien], PSO so với GA với NHIỀU SEED TỐI ƯU ĐỘC LẬP.
#   bash gpu/run_lstm_seeds.sh thu       # chạy thử: 10 lần học đầu của PSO ở mọi seed → ước lượng tổng giờ
#   bash gpu/run_lstm_seeds.sh           # chạy đủ (tiếp tục từ phần chạy thử, KHÔNG học lại)
# Các bước: PSO mọi seed → GA mọi seed → chấm validation + test → bảng tổng hợp TONG_HOP.txt
#
# Vì sao nhiều seed: seed tối ưu quyết định 10 điểm xuất phát và mọi bước ngẫu nhiên của PSO/GA. Một seed thì không
#   biết chênh lệch PSO–GA là do thuật toán hay do may rủi. (5 seed HUẤN LUYỆN ở bước chấm là chuyện khác.)
# Công bằng: cùng seed thì PSO và GA có cùng 10 điểm xuất phát (GA lấy lại điểm vòng 0 của PSO qua GA_FROM), cùng 60
#   lần học, cùng 4 fold, cùng không gian v2, cùng máy. Tập test KHÔNG dùng khi tối ưu.
# Seed 42 cũng chạy lại ở đây: không trộn kết quả CPU cũ với GPU.
#
# Biến tuỳ chọn: OPT_SEEDS ("42 43 44 45 46"), P (số việc cùng lúc, 5), THREADS (luồng CPU mỗi việc, 2), OUT, PY.
# Bị ngắt thì gõ lại đúng lệnh cũ: phần đã xong được lấy lại từ journal.
set -uo pipefail
cd "$(dirname "$0")/.."
CHE_DO=${1:-du}
OUT=${OUT:-results/lstm_gpu}
export OUT PY=${PY:-python} THREADS=${THREADS:-2} ROOT_DIR=$PWD
OPT_SEEDS=${OPT_SEEDS:-"42 43 44 45 46"}; P=${P:-5}
mkdir -p "$OUT/logs" "$OUT/_parts"
if [ -z "${_LS_DETACHED:-}" ]; then            # tự tách ra chạy nền (đóng cửa sổ vẫn chạy)
  if [ -f "$OUT/_pid" ] && kill -0 "$(cat "$OUT/_pid")" 2>/dev/null; then
    echo "Đang có một lần chạy (pid $(cat "$OUT/_pid")). Không chạy chồng lên nhau, hãy đợi xong."; exit 1
  fi
  _LS_DETACHED=1 nohup bash "$0" "$@" >> "$OUT/_run.log" 2>&1 &
  echo $! > "$OUT/_pid"
  echo "Đã chạy nền (pid $!). Theo dõi:  tail -f $OUT/_run.log"
  exit 0
fi
export DUBAOHUE_ROOT=$PWD OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS MPLBACKEND=Agg PYTHONIOENCODING=utf-8
J=LSTM__lich_sukien
$PY -m pip freeze > "$OUT/phien_ban_thu_vien.txt" 2>/dev/null || true
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/may_gpu.txt" 2>/dev/null || true

tune() {      # $1 = pso|ga, $2 = seed, $3 = số lần học
  local a=$1 s=$2 n=$3 d="$OUT/${1}_s$2" from="" t0=$SECONDS
  mkdir -p "$d"
  [ "$a" = ga ] && from="$ROOT_DIR/$OUT/pso_s$s/LSTM__lich_sukien__pso_cv_expanding_v2.journal"
  TUNE_ALGO=$a GA_FROM=$from PSO_SEED=$s PSO_EVALS=$n PSO_OUT="$ROOT_DIR/$d" BO_CV=expanding BO_MODEL=LSTM \
    BO_EXOG=lich+sukien $PY notebooks/pso_tuning.py >> "$OUT/logs/${a}_s$s.log" 2>&1
  local rc=$?                                  # lưu ngay, vì $(date) bên dưới sẽ ghi đè $?
  echo "$(date +%H:%M) $a seed $s: mã thoát $rc ($(( (SECONDS - t0) / 60 )) phút)"
}
cham() {      # $1 = tên phương án (macdinh | pso_s42 | ga_s42...), $2 = validation|test
  local k="$1__$2" bp=""
  [ -f "$OUT/_parts/$k/forecasts.csv.gz" ] && return 0
  if [ "$1" != macdinh ]; then
    bp="$ROOT_DIR/$OUT/$1/params.json"
    [ -f "$bp" ] || { echo "THIẾU $bp – bỏ qua $k"; return 0; }
  fi
  BO_PARAMS=$bp SOTA_OUT="$ROOT_DIR/$OUT/_parts/$k" ONLY=LSTM EXOGS=lich+sukien PHASE=$2 SEEDS=42,43,44,45,46 \
    $PY notebooks/sota_baseline_colab.py > "$OUT/logs/cham_$k.log" 2>&1
  # log kết thúc bằng "ValueError: zero-size array" là bình thường (không có cấu hình goc để so); dự báo đã lưu trước đó
  [ -f "$OUT/_parts/$k/forecasts.csv.gz" ] && echo "$(date +%H:%M) đã chấm $k" || echo "LỖI chấm $k – xem $OUT/logs/cham_$k.log"
}
export -f tune cham
song_song() { xargs -P "$P" -I{} bash -c '{}'; }

n_seed=$(wc -w <<< "$OPT_SEEDS")
if [ "$CHE_DO" = thu ]; then
  t0=$SECONDS
  echo "$(date +%H:%M) CHẠY THỬ: PSO $n_seed seed × 10 lần học"
  for s in $OPT_SEEDS; do echo "tune pso $s 10"; done | song_song
  dt=$(( SECONDS - t0 ))
  # cả đợt: PSO 60 + GA 50 (10 điểm đầu lấy lại) = 110 lần học mỗi seed, bằng 11 lần phần chạy thử
  echo "$(date +%H:%M) THỬ XONG sau $(( dt / 60 )) phút. Ước lượng phần tối ưu còn lại: ~$(( dt * 10 / 3600 )) giờ $(( dt * 10 % 3600 / 60 )) phút"
  echo "(chưa gồm chấm test; cấu hình về sau có thể nặng hơn nên thực tế có thể lâu hơn)"
  $PY gpu/tong_hop_lstm_seeds.py "$OUT" --kiem-tra; exit 0
fi

echo "$(date +%H:%M) [1/4] PSO, $n_seed seed × 60 lần học, chạy cùng lúc $P"
for s in $OPT_SEEDS; do echo "tune pso $s 60"; done | song_song
echo "$(date +%H:%M) [2/4] GA, $n_seed seed × 60 lần học"
for s in $OPT_SEEDS; do echo "tune ga $s 60"; done | song_song
# thiếu lần học hoặc có lần lỗi (vd. hết VRAM) → dừng, không chấm test trên kết quả tối ưu chưa trọn
$PY gpu/tong_hop_lstm_seeds.py "$OUT" --kiem-tra --du 60 --seeds "$OPT_SEEDS" || { echo "!!! DỪNG: phần tối ưu chưa đạt, xem trên"; exit 1; }
echo "$(date +%H:%M) [3/4] Chấm validation + test (5 seed huấn luyện)"
for s in $OPT_SEEDS; do for a in pso ga; do $PY gpu/collect_params.py "$OUT/${a}_s$s" > /dev/null; done; done
{ for ph in validation test; do echo "cham macdinh $ph"
    for s in $OPT_SEEDS; do echo "cham pso_s$s $ph"; echo "cham ga_s$s $ph"; done; done; } | song_song
echo "$(date +%H:%M) [4/4] Tổng hợp"
$PY gpu/tong_hop_lstm_seeds.py "$OUT" --seeds "$OPT_SEEDS" | tee "$OUT/TONG_HOP.txt"
echo "$(date +%H:%M) LSTM XONG HẾT"
