#!/usr/bin/env bash
# [CHẠY Ở MÁY GPU] Bước 1 – A1: so "dự báo tổng" (tong) với "tách nội địa + quốc tế rồi cộng" (ndqt) trên 4 fold.
#   bash gpu/run_a1.sh
# Gồm (mọi thứ chấm trên 4 fold theo thời gian, không nhìn test):
#   - 7 mô hình neuralforecast, siêu tham số MẶC ĐỊNH, 1 seed (= lần thử đầu của BO v3, BAI=chinh) × tong, ndqt
#     → journal nằm sẵn trong results/bo_cv_expanding_v3[_ndqt]; bước 2 (BO v3) chạy TIẾP từ đó, không tốn lại.
#   - TimesFM-3, Chronos-2 [lich+sukien], chọn tuỳ chọn dự báo (fm_tuning) × tong, ndqt
# Xong in bảng so sánh (gpu/so_sanh_a1.py) → chọn SPLIT cho bước 2.   Theo dõi: tail -f results/a1_run.log
set -uo pipefail
cd "$(dirname "$0")/.." && mkdir -p results
if [ -z "${_A1_DETACHED:-}" ]; then
  _A1_DETACHED=1 nohup bash "$0" "$@" > results/a1_run.log 2>&1 &
  echo "Đã chạy nền (pid $!). Theo dõi:  tail -f results/a1_run.log"
  exit 0
fi
rm -f results/A1_DONE
echo "$(date +%H:%M) BẮT ĐẦU A1"
# mô hình nền tảng chiếm nhiều VRAM → chạy tuần tự tong rồi ndqt (mỗi lần 2 việc), song song với neuralforecast
( for sp in tong ndqt; do
    _FM_DETACHED=1 SPLIT=$sp FM_EXOGS="lich+sukien" FM_OUTDIR=results/fm_cv_expanding_a1_$sp P=2 \
      bash gpu/run_fm.sh > results/a1_fm_$sp.log 2>&1
    echo "$(date +%H:%M) xong mô hình nền tảng ($sp)"
  done ) &
for sp in tong ndqt; do
  # NW=1: chỉ 1 tiến trình mỗi bài – với BO_TRIALS=1 thì đúng 1 lần thử = bộ mặc định
  _BO_DETACHED=1 SPLIT=$sp BO_SPACE=v3 BAI=chinh BO_TRIALS=1 NW=1 bash gpu/run_bo.sh "goc lich+sukien" \
    > results/a1_nf_$sp.log 2>&1
  echo "$(date +%H:%M) xong neuralforecast mặc định ($sp)"
done
wait
python gpu/so_sanh_a1.py | tee results/A1_so_sanh.txt
touch results/A1_DONE
echo "$(date +%H:%M) A1 XONG HẾT"
