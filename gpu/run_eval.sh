#!/usr/bin/env bash
# Chấm cuối trên GPU: chạy notebook cho MỌI mô hình × cấu hình × pha (validation, test), gộp, rồi phân tích.
#   bash gpu/run_eval.sh results/sota_gpu_macdinh            # siêu tham số mặc định
#   BO_PARAMS=$PWD/results/bo_cv_expanding/params.json bash gpu/run_eval.sh results/sota_gpu_cv_expanding
#   BO_PARAMS=$PWD/results/bo_cv_sliding730/params.json TRAIN_WINDOW=730 bash gpu/run_eval.sh results/sota_gpu_cv_sliding730
#   (tham số chọn bằng cửa sổ trượt thì chấm cuối cũng phải học cửa sổ trượt: TRAIN_WINDOW = BO_WINDOW)
# Biến tuỳ chọn: P = số việc chạy cùng lúc (mặc định 6), THREADS = luồng CPU mỗi việc (mặc định 2).
set -uo pipefail
cd "$(dirname "$0")/.." && mkdir -p results
OUTDIR=${1:?"cần thư mục kết quả, ví dụ results/sota_gpu_bo"}
P=${P:-6}; THREADS=${THREADS:-2}
PARTS=$OUTDIR/_parts; mkdir -p "$PARTS"
if [ -z "${_EV_DETACHED:-}" ]; then            # tự tách ra chạy nền (tắt SSH vẫn chạy)
  _EV_DETACHED=1 nohup bash "$0" "$@" > "$OUTDIR/_run_eval.log" 2>&1 &
  echo "Đã chạy nền (pid $!). Theo dõi:  tail -f $OUTDIR/_run_eval.log"
  exit 0
fi
export PYTHONIOENCODING=utf-8

jobs=()
for ph in validation test; do
  for ex in goc lich sukien lich+sukien; do
    for m in TimesFM-3 Chronos-2 iTransformer TimeXer TSMixerx NHITS NBEATSx; do jobs+=("$m|$ex|$ph"); done
  done
  jobs+=("PatchTST|goc|$ph" "TimeMixer|goc|$ph")
done

run_one() {
  IFS="|" read -r m ex ph <<< "$1"
  k="${m}__${ex//+/_}__${ph}"
  [ -f "$PARTS/$k/forecasts.csv.gz" ] && return 0      # đã có thì bỏ qua (chạy lại được khi bị ngắt)
  DUBAOHUE_ROOT=$PWD SOTA_OUT="$PARTS/$k" ONLY=$m EXOGS=$ex PHASE=$ph OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  MPLBACKEND=Agg python notebooks/sota_baseline_colab.py > "$PARTS/$k.log" 2>&1
  echo "xong $k ($(grep -c '^OK:' "$PARTS/$k.log") kiểm tra rò rỉ OK)"
}
export -f run_one; export PARTS THREADS BO_PARAMS=${BO_PARAMS:-} TRAIN_WINDOW=${TRAIN_WINDOW:-0}
printf "%s\n" "${jobs[@]}" | xargs -P "$P" -I{} bash -c 'run_one "$@"' _ {}

# gộp các phần (Seasonal Naive-7 trùng ở mọi phần → bỏ bản trùng) rồi phân tích một lần
python - "$PARTS" "$OUTDIR" <<'EOF'
import sys, glob, pandas as pd
parts, out = sys.argv[1], sys.argv[2]
fc = pd.concat([pd.read_csv(f, parse_dates=["ds", "cutoff"]) for f in sorted(glob.glob(f"{parts}/*/forecasts.csv*"))])
fc = fc.drop_duplicates(["split", "model", "exog", "unique_id", "ds", "horizon"]).drop(columns=["actual", "abnormal"], errors="ignore")
fc.to_csv(f"{out}/forecasts_merged.csv.gz", index=False)
print(fc.groupby(["model", "exog", "split"]).size().unstack())
EOF
DUBAOHUE_ROOT=$PWD FC_CSV="$OUTDIR/forecasts_merged.csv.gz" SOTA_OUT="$OUTDIR" MPLBACKEND=Agg \
  python notebooks/sota_baseline_colab.py > "$OUTDIR/_analysis.log" 2>&1
echo "Xong. Kết quả: $OUTDIR (xem _analysis.log)"
