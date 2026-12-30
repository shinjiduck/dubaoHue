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

---
# Đợt 15/12/2026: A1 (tách nội địa/quốc tế) + BO không gian rộng v3, 1 seed
Theo góp ý GVHD 14/12/2026: mở rộng không gian tìm kiếm (tránh kẹt cực trị cục bộ), dò bằng 1 seed, ổn rồi mới 5 seed.
Mọi bước chấm trên **4 fold**; test chỉ dùng ở bước chấm cuối.

## Bước 0–3 như trên (thuê máy, `pack.sh`, `setup.sh`). Không cần chạy lại `bench.py`.

## Bước A1 (~1–3 giờ): tổng hay tách nội địa/quốc tế?
```bash
bash gpu/run_a1.sh                 # tự chạy nền; theo dõi: tail -f results/a1_run.log
cat results/A1_so_sanh.txt         # khi thấy "A1 XONG HẾT": bảng so sánh tong vs ndqt
```
- 7 mô hình neuralforecast (mặc định, 1 seed) + TimesFM-3, Chronos-2 [lich+sukien], mỗi bài chạy cả `tong` và `ndqt`.
- **Chụp màn hình bảng gửi Claude** → chọn SPLIT cho bước 2 (cột "chênh" âm = tách tốt hơn).

## Bước 2: BO v3 (không gian rộng), 1 seed, 100 lần thử/bài, 7 bài chính
```bash
SPLIT=ndqt BO_SPACE=v3 BAI=chinh BO_TRIALS=100 bash gpu/run_bo.sh "goc lich+sukien"    # hoặc SPLIT=tong
bash gpu/status.sh                 # tiến độ
```
- 7 bài = lich+sukien cho iTransformer, TimeXer, TSMixerx, NHITS, NBEATSx; goc cho PatchTST, TimeMixer.
- Chạy TIẾP từ journal của bước A1 (lần thử đầu = mặc định đã có).

## Bước 3: chấm cuối 1 seed (validation + test)
```bash
SPLIT=ndqt BO_PARAMS=$PWD/results/bo_cv_expanding_v3_ndqt/params.json \
FM_PARAMS=$PWD/results/fm_cv_expanding_a1_ndqt/params.json EVAL_EXOGS="goc lich+sukien" \
  bash gpu/run_eval.sh results/sota_gpu_v3_ndqt
```
(đổi `ndqt` → `tong` và bỏ `_ndqt` ở tên thư mục BO nếu bước A1 chọn tổng). Ổn rồi mới chạy lại với `SEEDS=42,43,44,45,46`.

---
# Bước A2/A3 (14/12/2026): biến lịch mở rộng có giúp không?
Biến mới (cấu hình `lich2`, `lich2+sukien`; `core/calendar_vn.calendar_ext`, âm lịch VN ở `core/lunar_vn.py`):
mùng 1, rằm, rằm lớn (Giêng, Phật đản, Vu Lan, Trung thu), vị trí trong tháng âm (sin/cos), nghỉ hè (01/06–20/08),
ngày cầu nối, cuối tuần dài. Tất cả tính từ lịch → biết trước, không rò rỉ.
```bash
git -C ~/dubaoHue pull        # hoặc pack.sh lại từ máy nhà
bash gpu/run_a2.sh            # ~1–2 giờ, chạy nền; theo dõi: tail -f results/a2_run.log
cat results/A2_so_sanh.txt    # khi thấy "A2 XONG HẾT" → chụp gửi Claude
```
- So lich+sukien với lich2+sukien trong CÙNG lần chạy: 5 mô hình neuralforecast mặc định (1 seed) + TimesFM-3,
  Chronos-2 (mặc định + tuỳ chọn tốt nhất). Thư mục riêng `results/bo_a2`, `results/fm_a2`.
- Nếu lịch mở rộng thắng → BO v3 tiếp theo dùng `"goc lich2+sukien"` thay cho `"goc lich+sukien"`.

## Bước thời tiết: dự báo GFS cho TimesFM-3 / Chronos-2 (15/12/2026)
```
cd ~/dubaoHue && git pull
bash gpu/run_tt.sh                 # chạy nền; theo dõi: tail -f results/tt_run.log
cat results/TT_so_sanh.txt         # khi log có "TT XONG HẾT"
```
- So `lich+sukien` với `lich+sukien+tt` (thêm tt_mua, tt_tmax, tt_thieu) trên 4 fold, kèm `lich2+sukien+tt` để tham khảo.
- Biến thời tiết của ngày gốc t chỉ lấy từ bản dự báo phát hành ngày t (k = 1…15); từ ngày 16 trở đi = thiếu (cờ tt_thieu).
  Log mỗi bài phải có dòng "KIỂM TRA RÒ RỈ THỜI TIẾT OK".
- Nếu tốt hơn: chấm cuối bằng `FM_PARAMS=$PWD/results/fm_tt/params.json EXOGS=lich+sukien+tt ...` (run_eval.sh).

---
# Bài 2 (30/12/2026): LSTM, PSO so với GA, nhiều seed tối ưu
Cài máy như bước 1–3 ở trên (bỏ qua `bench.py`), rồi trên máy GPU:
```bash
bash gpu/run_lstm_seeds.sh thu          # chạy thử, in ước lượng tổng giờ
tail -f results/lstm_gpu/_run.log       # đợi dòng "THỬ XONG" (Ctrl+C chỉ thoát xem, không dừng chạy)
bash gpu/run_lstm_seeds.sh              # chạy đủ 5 seed, tiếp tục từ phần chạy thử
OPT_SEEDS="42 43 44 45 46 47 48 49 50 51" bash gpu/run_lstm_seeds.sh   # (hoặc) đủ 10 seed
cat results/lstm_gpu/TONG_HOP.txt       # khi log có "LSTM XONG HẾT"
```
- Bị ngắt: gõ lại đúng lệnh cũ. Có dòng `!!!`: chụp log gửi Claude trước khi làm tiếp.
- Tải về bằng `fetch.sh` (bước 6), kiểm tra có `results/_tu_gpu/results/lstm_gpu/TONG_HOP.txt` rồi mới Destroy máy.
