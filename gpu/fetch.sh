#!/usr/bin/env bash
# [CHẠY Ở MÁY NHÀ, Git Bash] Tải kết quả từ máy GPU về repo (results/), rồi mới Destroy máy thuê.
#   bash gpu/fetch.sh <HOST> <PORT>
set -euo pipefail
cd "$(dirname "$0")/.."
H=${1:?"cần HOST"}; PT=${2:?"cần PORT"}
ssh -p "$PT" "root@$H" "cd ~/dubaoHue && tar --exclude='*.lock' -czf ~/ketqua_gpu.tar.gz results"
scp -P "$PT" "root@$H:~/ketqua_gpu.tar.gz" ./ketqua_gpu.tar.gz
mkdir -p results/_tu_gpu && tar -xzf ketqua_gpu.tar.gz -C results/_tu_gpu
echo "Đã tải về results/_tu_gpu/results/ (để riêng, không ghi đè kết quả trên máy nhà). Kiểm tra xong rồi hãy Destroy máy."
