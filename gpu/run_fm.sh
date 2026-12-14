#!/usr/bin/env bash
# [CHẠY Ở MÁY GPU] Chọn tuỳ chọn dự báo cho TimesFM-3 và Chronos-2 (notebooks/fm_tuning.py) bằng 4 fold theo thời gian.
#   bash gpu/run_fm.sh                      # 2 mô hình × 4 cấu hình biến, kết quả ở results/fm_cv_expanding
# Biến tuỳ chọn: FM_TRIALS (mặc định 30), P (số việc cùng lúc, mặc định 2 – mô hình nền tảng chiếm nhiều bộ nhớ GPU).
# Xong thì chấm cuối:  FM_PARAMS=$PWD/results/fm_cv_expanding/params.json bash gpu/run_eval.sh results/<thư mục>
set -uo pipefail
cd "$(dirname "$0")/.." && mkdir -p results
OUT=${FM_OUTDIR:-results/fm_cv_expanding}; mkdir -p $OUT/logs
SPLIT=${SPLIT:-tong}; FM_EXOGS=${FM_EXOGS:-"goc lich sukien lich+sukien"}
if [ -z "${_FM_DETACHED:-}" ]; then           # tự tách ra chạy nền (tắt trình duyệt vẫn chạy)
  _FM_DETACHED=1 nohup bash "$0" "$@" > $OUT/logs/_run_fm.log 2>&1 &
  echo "Đã chạy nền (pid $!). Theo dõi:  tail -f $OUT/logs/_run_fm.log"
  exit 0
fi
P=${P:-2}
jobs=()
for m in TimesFM-3 Chronos-2; do for ex in $FM_EXOGS; do jobs+=("$m|$ex"); done; done

run_one() {
  IFS="|" read -r m ex <<< "$1"
  tag="${m}__${ex//+/_}"
  echo "$(date +%H:%M) bắt đầu $tag"
  DUBAOHUE_ROOT=$PWD FM_OUT=$PWD/$OUT SPLIT=$SPLIT FM_MODEL=$m FM_EXOG=$ex FM_TRIALS=$FM_TRIALS MPLBACKEND=Agg PYTHONIOENCODING=utf-8 \
    python notebooks/fm_tuning.py >> "$OUT/logs/${tag}.log" 2>&1
  echo "$(date +%H:%M) xong $tag (exit $?)"
}
export -f run_one; export OUT SPLIT FM_TRIALS=${FM_TRIALS:-30}
printf "%s\n" "${jobs[@]}" | xargs -P "$P" -I{} bash -c 'run_one "$@"' _ {}
grep -l "RÒ RỈ:\|Phép thử không đủ nhạy" $OUT/logs/*.log && echo "!!! CÓ LỖI RÒ RỈ – xem log trên"
echo "Số bài qua kiểm tra rò rỉ: $(grep -l 'KIỂM TRA RÒ RỈ OK' $OUT/logs/*.log | wc -l) / ${#jobs[@]}"
python gpu/collect_params.py $OUT
echo "$(date +%H:%M) FM XONG HẾT"
touch $OUT/_ALL_DONE
