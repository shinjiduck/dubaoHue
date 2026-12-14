#!/usr/bin/env bash
# [CHẠY Ở MÁY GPU] Hẹn toàn bộ phần chấm cuối, tự chạy nối tiếp (đóng trình duyệt vẫn chạy):
#   1. chờ PSO xong (results/pso_cv_expanding_v2/_ALL_DONE)
#   2. vẽ biểu đồ hội tụ của BO v2, PSO, FM
#   3. chấm cuối tham số BO v2: mọi mô hình × 4 cấu hình, FM dùng tuỳ chọn tối ưu, 5 seed → results/sota_gpu_v2
#   4. chấm cuối tham số PSO: 7 mô hình neuralforecast × (goc, lich+sukien), 5 seed → results/sota_gpu_pso
#   5. nén kết quả → ~/ketqua_v2.tar.gz (tải về máy nhà)
#   bash gpu/chain_eval.sh          theo dõi:  tail -f ~/chain_eval.log
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -z "${_CH_DETACHED:-}" ]; then
  _CH_DETACHED=1 nohup bash "$0" "$@" > ~/chain_eval.log 2>&1 &
  echo "Đã hẹn (pid $!). Theo dõi:  tail -f ~/chain_eval.log"
  exit 0
fi
SEEDS=${SEEDS:-"42,43,44,45,46"}; P=${P:-4}

wait_eval() {   # run_eval.sh tự chạy nền → chờ tới khi log của nó báo "Xong."
  until grep -q "^Xong\." "$1/_run_eval.log" 2>/dev/null; do sleep 60; done
}

echo "$(date +%H:%M) chờ PSO xong..."
until [ -f results/pso_cv_expanding_v2/_ALL_DONE ]; do sleep 60; done

echo "$(date +%H:%M) vẽ biểu đồ hội tụ"
for d in results/bo_cv_expanding_v2 results/pso_cv_expanding_v2 results/fm_cv_expanding; do
  python gpu/plot_convergence.py $d || echo "  (lỗi vẽ $d – bỏ qua)"
done

echo "$(date +%H:%M) chấm cuối BO v2"
P=$P SEEDS=$SEEDS BO_PARAMS=$PWD/results/bo_cv_expanding_v2/params.json \
  FM_PARAMS=$PWD/results/fm_cv_expanding/params.json bash gpu/run_eval.sh results/sota_gpu_v2
wait_eval results/sota_gpu_v2

echo "$(date +%H:%M) chấm cuối PSO"
P=$P SEEDS=$SEEDS BO_PARAMS=$PWD/results/pso_cv_expanding_v2/params.json EVAL_EXOGS="goc lich+sukien" \
  EVAL_MODELS="iTransformer TimeXer TSMixerx NHITS NBEATSx PatchTST TimeMixer" bash gpu/run_eval.sh results/sota_gpu_pso
wait_eval results/sota_gpu_pso

echo "$(date +%H:%M) nén kết quả"
tar --exclude='_parts' --exclude='*.journal' -czf ~/ketqua_v2.tar.gz results/bo_cv_expanding_v2 results/pso_cv_expanding_v2 \
  results/fm_cv_expanding results/sota_gpu_v2 results/sota_gpu_pso
ls -lh ~/ketqua_v2.tar.gz
echo "$(date +%H:%M) TẤT CẢ XONG – tải ~/ketqua_v2.tar.gz về máy"
