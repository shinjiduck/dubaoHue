#!/usr/bin/env bash
# [CHẠY Ở MÁY GPU] Bước thời tiết: thêm DỰ BÁO thời tiết GFS (phát hành tại ngày gốc t, k = 1…15 ngày) vào
# TimesFM-3 và Chronos-2. So trên 4 fold (không nhìn test), SPLIT=tong:
#   lich+sukien  →  lich+sukien+tt  (và lich2+sukien+tt, để dùng nếu A2 cho thấy lịch mở rộng giúp)
#   bash gpu/run_tt.sh                 # tự chạy nền; theo dõi: tail -f results/tt_run.log
#   cat results/TT_so_sanh.txt         # khi thấy "TT XONG HẾT"
# Dữ liệu: data/gfs_hue_du_bao.csv (đã có trong repo, không cần tải lại). Biến tạo theo từng ngày gốc trong
# contexts() của notebook; có kiểm tra rò rỉ riêng cho thời tiết (bản phát hành sau t không được ảnh hưởng).
# Chỉ mô hình nền tảng: neuralforecast nhận biến tương lai theo ngày đích, không theo ngày gốc → chưa làm.
set -uo pipefail
cd "$(dirname "$0")/.." && mkdir -p results
if [ -z "${_TT_DETACHED:-}" ]; then
  _TT_DETACHED=1 nohup bash "$0" "$@" > results/tt_run.log 2>&1 &
  echo "Đã chạy nền (pid $!). Theo dõi:  tail -f results/tt_run.log"
  exit 0
fi
rm -f results/TT_DONE
echo "$(date +%H:%M) BẮT ĐẦU THỜI TIẾT"
_FM_DETACHED=1 SPLIT=tong FM_EXOGS="lich+sukien lich+sukien+tt lich2+sukien+tt" FM_OUTDIR=results/fm_tt P=${P:-2} \
  FM_TRIALS=${FM_TRIALS:-30} bash gpu/run_fm.sh > results/tt_fm.log 2>&1
grep -h "KIỂM TRA RÒ RỈ THỜI TIẾT" results/fm_tt/logs/*.log | sort -u
{ python gpu/so_sanh_a2.py lich+sukien lich+sukien+tt - fm_tt
  echo; echo "================ (tham khảo) lịch mở rộng + thời tiết"
  python gpu/so_sanh_a2.py lich+sukien lich2+sukien+tt - fm_tt; } | tee results/TT_so_sanh.txt
touch results/TT_DONE
echo "$(date +%H:%M) TT XONG HẾT"
