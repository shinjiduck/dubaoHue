#!/usr/bin/env bash
# [CHẠY Ở MÁY GPU] Chạy BO (notebooks/bo_tuning.py) cho nhiều mô hình × cấu hình, tất cả dùng chung 1 GPU.
#   bash gpu/run_bo.sh                                  # đủ 4 cấu hình, kiểm định chéo 4 fold, cửa sổ mở rộng
#   BO_CV=sliding bash gpu/run_bo.sh                    # cửa sổ trượt 2 năm (BO_WINDOW=730)
#   bash gpu/run_bo.sh "lich+sukien"                    # chỉ 1 cấu hình
# Biến tuỳ chọn:
#   BO_CV   expanding (mặc định) | sliding | val (1 tập validation, cách cũ)
#   BO_SPACE v1 (mặc định, như lần chạy 12/12) | v2 (không gian mở rộng riêng từng mô hình) → results/bo_<chế độ>_v2
#   NW      số tiến trình cho mỗi bài (mô hình × cấu hình), mặc định 3 – Optuna tự chia lần thử giữa chúng
#   P       số tiến trình chạy CÙNG LÚC trên cả máy, mặc định = số nhân CPU / THREADS (tối đa 12)
#   THREADS luồng CPU mỗi tiến trình, mặc định 2;   BO_TRIALS số lần thử mỗi bài, mặc định 50
# Script tự chạy nền: tắt SSH vẫn chạy. Theo dõi: bash gpu/status.sh   |  log: results/bo_<chế độ>/logs/
# Bị ngắt thì chạy lại đúng lệnh cũ: Optuna đọc journal và chạy tiếp, không mất các lần thử đã xong.
set -uo pipefail
cd "$(dirname "$0")/.." && mkdir -p results
BO_CV=${BO_CV:-expanding}; BO_WINDOW=${BO_WINDOW:-730}
case $BO_CV in val) MODE=val;; expanding) MODE=cv_expanding;; sliding) MODE=cv_sliding$BO_WINDOW;; *) echo "BO_CV sai"; exit 1;; esac
BO_SPACE=${BO_SPACE:-v1}; [ "$BO_SPACE" = v2 ] && MODE=${MODE}_v2
OUT=results/bo_$MODE; mkdir -p $OUT/logs
if [ -z "${_BO_DETACHED:-}" ]; then           # tự tách ra chạy nền
  _BO_DETACHED=1 nohup bash "$0" "$@" > $OUT/logs/_run_bo.log 2>&1 &
  echo "Đã chạy nền (pid $!), kết quả ở $OUT. Theo dõi:  bash gpu/status.sh   hoặc  tail -f $OUT/logs/_run_bo.log"
  exit 0
fi

EXOGS=${1:-"goc lich sukien lich+sukien"}
NW=${NW:-3}; THREADS=${THREADS:-2}
P=${P:-$(( $(nproc) / THREADS ))}; [ "$P" -gt 12 ] && P=12; [ "$P" -lt 1 ] && P=1

# Danh sách việc: mọi worker 0 trước (worker 0 tạo bài + nạp lần thử mặc định), rồi worker 1, 2...
# PatchTST xếp đầu vì chậm nhất. PatchTST, TimeMixer không nhận biến ngoại sinh → chỉ chạy với "goc".
jobs=()
for w in $(seq 0 $((NW - 1))); do
  for ex in $EXOGS; do
    for m in PatchTST TimeXer NBEATSx NHITS TSMixerx iTransformer TimeMixer; do
      if [ "$ex" != "goc" ] && { [ "$m" = PatchTST ] || [ "$m" = TimeMixer ]; }; then continue; fi
      jobs+=("$m|$ex|$w")
    done
  done
done

run_one() {
  IFS="|" read -r m ex w <<< "$1"
  tag="${m}__${ex//+/_}__w${w}"
  [ "$w" != 0 ] && sleep 90                    # chờ worker 0 nạp lần thử mặc định
  echo "$(date +%H:%M) bắt đầu $tag"
  DUBAOHUE_ROOT=$PWD BO_OUT=$PWD/$OUT BO_CV=$BO_CV BO_WINDOW=$BO_WINDOW BO_SPACE=$BO_SPACE BO_MODEL=$m BO_EXOG=$ex BO_TRIALS=$BO_TRIALS BO_WORKER=$w \
  OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS MPLBACKEND=Agg PYTHONIOENCODING=utf-8 \
    python notebooks/bo_tuning.py >> "$OUT/logs/${tag}.log" 2>&1
  echo "$(date +%H:%M) xong $tag (exit $?)"
}
export -f run_one; export THREADS OUT BO_CV BO_WINDOW BO_SPACE BO_TRIALS=${BO_TRIALS:-50}
echo "$(date +%H:%M) [$MODE] ${#jobs[@]} tiến trình, chạy cùng lúc $P, $THREADS luồng/tiến trình, cấu hình: $EXOGS"
printf "%s\n" "${jobs[@]}" | xargs -P "$P" -I{} bash -c 'run_one "$@"' _ {}
# Chỉ bắt thông báo LỖI ("RÒ RỈ:" của assert, có dấu hai chấm) – không bắt dòng "KIỂM TRA RÒ RỈ OK" khi qua kiểm tra
grep -l "RÒ RỈ:\|Phép thử không đủ nhạy" $OUT/logs/*.log && echo "!!! CÓ LỖI RÒ RỈ – xem log trên"
echo "Số bài qua kiểm tra rò rỉ: $(grep -l 'KIỂM TRA RÒ RỈ OK' $OUT/logs/*.log | wc -l)"
python gpu/collect_params.py $OUT
echo "$(date +%H:%M) BO XONG HẾT ($MODE)"
touch $OUT/_ALL_DONE
