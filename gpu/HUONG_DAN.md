# Chạy tối ưu siêu tham số (kiểm định chéo 4 fold) trên GPU thuê (vast.ai)

Máy nhà = Windows, dùng **Git Bash** trong thư mục `dubaoHue`. Máy thuê = Linux, đăng nhập bằng SSH.

## Phương án tối ưu (GVHD duyệt 12/12/2026: chia fold theo thời gian, không trộn năm)
| Fold | Giai đoạn chấm | Đặc điểm |
|---|---|---|
| 1 | 01/11/2024 – 28/02/2025 | Tết 2025 |
| 2 | 01/03/2025 – 30/06/2025 | 30/4, đầu hè |
| 3 | 01/07/2025 – 30/09/2025 | hè |
| 4 | 01/10/2025 – 26/01/2026 | lũ, mùa đông |

- Điểm của một bộ tham số = sMAPE (ngày 1…30) trung bình 4 fold. Test (từ 27/01/2026) không bao giờ dùng khi tối ưu.
- Hai kiểu cửa sổ học: `BO_CV=expanding` (mặc định, học mọi dữ liệu từ 11/2022) và `BO_CV=sliding` (chỉ 730 ngày gần nhất).
  Fold 1 của cửa sổ trượt chỉ có 693 ngày vì dữ liệu bắt đầu 10/11/2022.

## Chống rò rỉ (tự động, không cần làm gì)
1. Mỗi fold học tới **ngày đầu fold − 30** (giao thức đã chốt) → mọi ngày gốc dự báo đều sau ngày cuối được học.
2. Chuẩn hoá log1p + z-score bằng thống kê **chỉ của dữ liệu học** của fold đó.
3. `assert` cứng: không ngày học nào thuộc tập chấm/test; không ngày gốc nào trước ngày cuối được học.
4. **Phép thử nhiễu** (worker 0 mỗi bài, trước khi tối ưu): sửa dữ liệu sau ngày cuối được học → dự báo phải giữ
   nguyên; sửa dữ liệu trước đó → dự báo phải đổi (chứng minh phép thử đủ nhạy). Sai → tiến trình dừng, log có "RÒ RỈ".
   `status.sh` đếm số bài đã qua kiểm tra.
5. Chấm cuối (notebook) dùng cùng quy tắc: validation học tới 03/06/2025, test học tới 28/12/2025.

## 0. Một lần duy nhất: khoá SSH
```bash
ssh-keygen -t ed25519            # Enter hết
cat ~/.ssh/id_ed25519.pub        # copy dòng này → vast.ai → Account → SSH Keys
```

## 1. Thuê máy
RTX 4090/5090, On-demand, Reliability ≥ 99%, CPU ≥ 16 luồng, RAM ≥ 32 GB, ổ 50 GB, template **PyTorch (Vast)**, launch mode SSH.
Bấm **Connect** → `ssh -p PORT root@HOST`.

## 2. Gửi code (máy nhà)
```bash
bash gpu/pack.sh HOST PORT
```

## 3. Cài đặt + đo tốc độ (máy GPU)
```bash
ssh -p PORT root@HOST
mkdir -p ~/dubaoHue && tar -xzf ~/dubaoHue_gpu.tar.gz -C ~/dubaoHue && cd ~/dubaoHue
bash gpu/setup.sh                # tự cài torch CUDA 12.8 nếu card 50xx cần; phải thấy "GPU chạy tốt"
python gpu/bench.py              # ~10–15 phút
```

## 4. Chạy BO kiểm định chéo (máy GPU, tự chạy nền)
```bash
bash gpu/run_bo.sh                       # cửa sổ mở rộng, 7 mô hình × 4 cấu hình (22 bài) × 50 lần thử
BO_CV=sliding bash gpu/run_bo.sh         # (tuỳ chọn) cửa sổ trượt 2 năm để so sánh
bash gpu/status.sh                       # tiến độ, kiểm tra rò rỉ, GPU/CPU
```
- Chạy thử trước 1 cấu hình cho chắc: `bash gpu/run_bo.sh "lich+sukien"`.
- Kết quả: `results/bo_cv_expanding/` (hoặc `bo_cv_sliding730/`): `*_best.json` có sMAPE từng fold của bộ tốt nhất và
  của bộ mặc định, `params.json` gộp mọi bài.
- Bị ngắt → chạy lại đúng lệnh cũ (chạy tiếp từ journal).

## 5. Chấm cuối validation + test (máy GPU)
```bash
BO_PARAMS=$PWD/results/bo_cv_expanding/params.json bash gpu/run_eval.sh results/sota_gpu_cv_expanding
# nếu dùng cửa sổ trượt:
BO_PARAMS=$PWD/results/bo_cv_sliding730/params.json TRAIN_WINDOW=730 bash gpu/run_eval.sh results/sota_gpu_cv_sliding730
# mốc so sánh (mặc định, cùng giao thức mới):
bash gpu/run_eval.sh results/sota_gpu_macdinh
```

## 6. Tải kết quả về rồi XOÁ máy (máy nhà)
```bash
bash gpu/fetch.sh HOST PORT      # về results/_tu_gpu/results/
```
Kiểm tra có file rồi bấm **Destroy** trên vast.ai.
