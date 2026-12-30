#!/usr/bin/env bash
# [CHẠY Ở MÁY NHÀ, Git Bash] Đóng gói đúng những file máy GPU cần rồi gửi lên bằng scp.
# Không cần push GitHub: gửi cả các file chưa commit (bo_tuning.py, notebook đã sửa, gpu/).
#   bash gpu/pack.sh                       # chỉ tạo gói dubaoHue_gpu.tar.gz
#   bash gpu/pack.sh <HOST> <PORT>         # tạo gói + gửi lên máy vast.ai (lấy HOST, PORT ở nút "Connect")
set -euo pipefail
cd "$(dirname "$0")/.."
PKG=dubaoHue_gpu.tar.gz
FILES=(backend/core data/hue_*_daily_visitors_clean.csv data/gfs_hue_du_bao.csv events.csv
       notebooks/sota_baseline_colab.py notebooks/bo_tuning.py notebooks/fm_tuning.py notebooks/pso_tuning.py gpu)
# kết quả BO kiểm định chéo đã có (nếu chạy dở ở máy khác, để chạy tiếp); results/bo cũ (giao thức cũ) không gửi
for d in results/bo_val results/bo_cv_*; do [ -d "$d" ] && FILES+=("$d"); done
# chặn lỗi 13/12/2026: script sửa trên Windows bị xuống dòng CRLF → bash trên Linux báo lỗi cú pháp
if grep -l $'\r' gpu/*.sh >/dev/null 2>&1; then
  echo "Đổi CRLF → LF: $(grep -l $'\r' gpu/*.sh | tr '\n' ' ')"; sed -i 's/\r$//' gpu/*.sh
fi
for f in gpu/*.sh; do bash -n "$f" || { echo "LỖI CÚ PHÁP: $f – không đóng gói"; exit 1; }; done
tar --exclude='__pycache__' --exclude='logs' --exclude='*.pyc' --exclude='*.lock' -czf "$PKG" "${FILES[@]}"
echo "Đã tạo $PKG ($(du -h "$PKG" | cut -f1))"
if [ $# -ge 2 ]; then
  scp -P "$2" "$PKG" "root@$1:~/"
  echo "Đã gửi. Trên máy GPU chạy:  mkdir -p ~/dubaoHue && tar -xzf ~/$PKG -C ~/dubaoHue && bash ~/dubaoHue/gpu/setup.sh"
fi
