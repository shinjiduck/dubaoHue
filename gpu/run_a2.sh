#!/usr/bin/env bash
# [CHẠY Ở MÁY GPU] Bước A2/A3: biến lịch mở rộng (âm lịch mùng 1/rằm/rằm lớn, nghỉ hè, ngày cầu nối, cuối tuần dài)
# có giúp không? So cấu hình lich2+sukien với lich+sukien trên 4 fold (không nhìn test), SPLIT=tong.
#   bash gpu/run_a2.sh                 # tự chạy nền; theo dõi: tail -f results/a2_run.log
#   cat results/A2_so_sanh.txt         # khi thấy "A2 XONG HẾT"
# Chạy CẢ HAI cấu hình trong cùng lần (cùng máy, cùng thư viện) để so sánh công bằng:
#   - 5 mô hình neuralforecast nhận biến ngoại sinh, siêu tham số MẶC ĐỊNH, 1 seed (BO v3, BO_TRIALS=1)
#   - TimesFM-3, Chronos-2: mặc định + chọn tuỳ chọn dự báo (fm_tuning, FM_TRIALS lần)
# Kết quả ở thư mục riêng results/bo_a2, results/fm_a2 → không đụng vào BO v3 đang/đã chạy.
set -uo pipefail
cd "$(dirname "$0")/.." && mkdir -p results
if [ -z "${_A2_DETACHED:-}" ]; then
  _A2_DETACHED=1 nohup bash "$0" "$@" > results/a2_run.log 2>&1 &
  echo "Đã chạy nền (pid $!). Theo dõi:  tail -f results/a2_run.log"
  exit 0
fi
rm -f results/A2_DONE
echo "$(date +%H:%M) BẮT ĐẦU A2/A3"
( _FM_DETACHED=1 SPLIT=tong FM_EXOGS="lich+sukien lich2+sukien" FM_OUTDIR=results/fm_a2 P=2 FM_TRIALS=${FM_TRIALS:-30} \
    bash gpu/run_fm.sh > results/a2_fm.log 2>&1
  echo "$(date +%H:%M) xong mô hình nền tảng" ) &
_BO_DETACHED=1 SPLIT=tong BO_SPACE=v3 BAI=chinh BO_TRIALS=1 NW=1 BO_OUTDIR=results/bo_a2 \
  bash gpu/run_bo.sh "lich+sukien lich2+sukien" > results/a2_nf.log 2>&1
echo "$(date +%H:%M) xong neuralforecast mặc định"
wait
python gpu/so_sanh_a2.py | tee results/A2_so_sanh.txt
touch results/A2_DONE
echo "$(date +%H:%M) A2 XONG HẾT"
