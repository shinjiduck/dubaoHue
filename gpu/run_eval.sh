#!/usr/bin/env bash
# Chấm cuối trên GPU: chạy notebook cho MỌI mô hình × cấu hình × pha (validation, test), gộp, rồi phân tích.
#   bash gpu/run_eval.sh results/sota_gpu_macdinh            # siêu tham số mặc định
#   BO_PARAMS=$PWD/results/bo_cv_expanding/params.json bash gpu/run_eval.sh results/sota_gpu_cv_expanding
#   BO_PARAMS=$PWD/results/bo_cv_sliding730/params.json TRAIN_WINDOW=730 bash gpu/run_eval.sh results/sota_gpu_cv_sliding730
#   (tham số chọn bằng cửa sổ trượt thì chấm cuối cũng phải học cửa sổ trượt: TRAIN_WINDOW = BO_WINDOW)
# Biến tuỳ chọn: P = số việc chạy cùng lúc (mặc định 6), THREADS = luồng CPU mỗi việc (mặc định 2).
#   SEEDS="42,43,44,45,46"  học mỗi mô hình neuralforecast với 5 seed rồi lấy trung bình dự báo (mặc định chỉ seed 42)
#   FM_PARAMS=$PWD/results/fm_cv_expanding/params.json  tuỳ chọn dự báo của TimesFM-3/Chronos-2 (gpu/run_fm.sh)
#   SPLIT=ndqt  tách nội địa/quốc tế (A1) – phải khớp chế độ đã dùng khi tối ưu
#   EVAL_EXOGS="goc lich+sukien"  EVAL_MODELS="NBEATSx NHITS"  chỉ chấm một phần (mặc định: tất cả)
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

# EVAL_EXOGS / EVAL_MODELS: chỉ chấm một phần (vd. tham số PSO chỉ có cho goc và lich+sukien, không cần FM)
EVAL_EXOGS=${EVAL_EXOGS:-"goc lich sukien lich+sukien"}
EVAL_MODELS=${EVAL_MODELS:-"TimesFM-3 Chronos-2 iTransformer TimeXer TSMixerx NHITS NBEATSx PatchTST TimeMixer"}
jobs=()
for ph in validation test; do
  for ex in $EVAL_EXOGS; do
    for m in $EVAL_MODELS; do
      if [ "$ex" != "goc" ] && { [ "$m" = PatchTST ] || [ "$m" = TimeMixer ]; }; then continue; fi   # không nhận exog
      jobs+=("$m|$ex|$ph")
    done
  done
done

run_one() {
  IFS="|" read -r m ex ph <<< "$1"
  k="${m}__${ex//+/_}__${ph}"
  [ -f "$PARTS/$k/forecasts.csv.gz" ] && return 0      # đã có thì bỏ qua (chạy lại được khi bị ngắt)
  DUBAOHUE_ROOT=$PWD SOTA_OUT="$PARTS/$k" ONLY=$m EXOGS=$ex PHASE=$ph OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  MPLBACKEND=Agg python notebooks/sota_baseline_colab.py > "$PARTS/$k.log" 2>&1
  echo "xong $k ($(grep -c '^OK:' "$PARTS/$k.log") kiểm tra rò rỉ OK)"
}
export -f run_one; export PARTS THREADS SPLIT=${SPLIT:-tong} BO_PARAMS=${BO_PARAMS:-} TRAIN_WINDOW=${TRAIN_WINDOW:-0} SEEDS=${SEEDS:-42} FM_PARAMS=${FM_PARAMS:-}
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
SPLIT=${SPLIT:-tong} DUBAOHUE_ROOT=$PWD FC_CSV="$OUTDIR/forecasts_merged.csv.gz" SOTA_OUT="$OUTDIR" MPLBACKEND=Agg \
  python notebooks/sota_baseline_colab.py > "$OUTDIR/_analysis.log" 2>&1
echo "Xong. Kết quả: $OUTDIR (xem _analysis.log)"
