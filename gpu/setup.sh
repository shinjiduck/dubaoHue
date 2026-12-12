#!/usr/bin/env bash
# [CHẠY Ở MÁY GPU] Cài thư viện. Mẫu máy: PyTorch có sẵn CUDA (vast.ai template "PyTorch (Vast)").
# Trước đó đã giải nén gói từ pack.sh vào ~/dubaoHue.   Chạy:  bash ~/dubaoHue/gpu/setup.sh
set -euo pipefail
cd ~/dubaoHue && mkdir -p results
[ -f notebooks/bo_tuning.py ] || { echo "Chưa có code: chạy gpu/pack.sh ở máy nhà rồi giải nén vào ~/dubaoHue"; exit 1; }
python -m pip install -q --upgrade pip

# 1. Thử tính thật trên GPU. Card đời mới (RTX 5090/5080/50xx = sm_120) cần torch bản CUDA >= 12.8;
#    mẫu máy có torch cũ (CUDA 12.4) thì tự cài lại torch cu128 (driver máy đủ mới nên chạy được).
gpu_ok() {
  python - <<'EOF'
import torch
assert torch.cuda.is_available(), "không thấy GPU"
x = torch.randn(512, 512, device="cuda"); float((x @ x).sum())
EOF
}
if gpu_ok 2>/dev/null; then
  echo "torch có sẵn chạy được trên GPU."
else
  echo "torch có sẵn KHÔNG chạy được trên card này → cài torch bản CUDA 12.8 (~3 GB, vài phút)..."
  python -m pip install -q -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
  gpu_ok || { echo "LỖI: vẫn không chạy được trên GPU. Gửi log này cho Claude."; exit 1; }
fi

# 2. Thư viện của dự án (giữ nguyên torch vừa kiểm tra)
python -m pip install -q neuralforecast "chronos-forecasting>=2.0" "timesfm[torch]" optuna pandas matplotlib scipy
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux >/dev/null) || true

python - <<'EOF'
import os, torch, neuralforecast, optuna
print("torch", torch.__version__, "(CUDA", torch.version.cuda, ") |", torch.cuda.get_device_name(0),
      "| VRAM %.0f GB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))
print("neuralforecast", neuralforecast.__version__, "| optuna", optuna.__version__, "| CPU:", os.cpu_count(), "luồng")
EOF
gpu_ok && echo "Cài xong, GPU chạy tốt. Bước tiếp:  python gpu/bench.py   (đo tốc độ, ~10–15 phút)"
