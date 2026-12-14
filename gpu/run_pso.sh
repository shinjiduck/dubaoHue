#!/usr/bin/env bash
# [CHẠY Ở MÁY GPU] Tối ưu siêu tham số bằng PSO (notebooks/pso_tuning.py) để so sánh với BO v2.
#   bash gpu/run_pso.sh                         # cấu hình goc và lich+sukien (mặc định)
#   bash gpu/run_pso.sh "goc"                   # chỉ 1 cấu hình
# Cùng không gian v2, cùng 4 fold, cùng ngân sách 60 lần học như BO v2 → so sánh công bằng.
# Biến tuỳ chọn: P (số tiến trình cùng lúc, mặc định 6), THREADS (luồng CPU/tiến trình, mặc định 2),
#   PSO_EVALS (60), PSO_SWARM (10), PSO_SEED (42). PSO_SEED khác → kết quả ra results/pso_..._s<seed>.
# Mỗi bài (mô hình × cấu hình) chạy 1 tiến trình (PSO đi theo từng vòng nên không chia tiến trình như BO).
# Bị ngắt thì chạy lại đúng lệnh cũ: các lần học đã xong được lấy lại từ journal.
set -uo pipefail
cd "$(dirname "$0")/.." && mkdir -p results
PSO_SEED=${PSO_SEED:-42}
OUT=results/pso_cv_expanding_v2; [ "$PSO_SEED" != 42 ] && OUT=${OUT}_s$PSO_SEED
mkdir -p $OUT/logs
if [ -z "${_PSO_DETACHED:-}" ]; then          # tự tách ra chạy nền
  _PSO_DETACHED=1 nohup bash "$0" "$@" > $OUT/logs/_run_pso.log 2>&1 &
  echo "Đã chạy nền (pid $!), kết quả ở $OUT. Theo dõi:  tail -f $OUT/logs/_run_pso.log"
  exit 0
fi

EXOGS=${1:-"goc lich+sukien"}
THREADS=${THREADS:-2}; P=${P:-6}

jobs=()
for ex in $EXOGS; do
  for m in PatchTST TimeXer NBEATSx NHITS TSMixerx iTransformer TimeMixer; do   # PatchTST đầu vì chậm nhất
    if [ "$ex" != "goc" ] && { [ "$m" = PatchTST ] || [ "$m" = TimeMixer ]; }; then continue; fi
    jobs+=("$m|$ex")
  done
done

run_one() {
  IFS="|" read -r m ex <<< "$1"
  tag="${m}__${ex//+/_}"
  echo "$(date +%H:%M) bắt đầu $tag"
  DUBAOHUE_ROOT=$PWD PSO_OUT=$PWD/$OUT BO_CV=expanding BO_MODEL=$m BO_EXOG=$ex \
  PSO_EVALS=$PSO_EVALS PSO_SWARM=$PSO_SWARM PSO_SEED=$PSO_SEED \
  OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS MPLBACKEND=Agg PYTHONIOENCODING=utf-8 \
    python notebooks/pso_tuning.py >> "$OUT/logs/${tag}.log" 2>&1
  echo "$(date +%H:%M) xong $tag (exit $?)"
}
export -f run_one; export OUT THREADS PSO_SEED PSO_EVALS=${PSO_EVALS:-60} PSO_SWARM=${PSO_SWARM:-10}
echo "$(date +%H:%M) [PSO] ${#jobs[@]} bài, chạy cùng lúc $P, $THREADS luồng/tiến trình, cấu hình: $EXOGS"
printf "%s\n" "${jobs[@]}" | xargs -P "$P" -I{} bash -c 'run_one "$@"' _ {}
grep -l "RÒ RỈ:\|Phép thử không đủ nhạy" $OUT/logs/*.log && echo "!!! CÓ LỖI RÒ RỈ – xem log trên"
echo "Số bài qua kiểm tra rò rỉ: $(grep -l 'KIỂM TRA RÒ RỈ OK' $OUT/logs/*.log | wc -l)"
python gpu/collect_params.py $OUT
echo "$(date +%H:%M) PSO XONG HẾT"
touch $OUT/_ALL_DONE
