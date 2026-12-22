# Dự án: Web dự báo lượng khách di tích Huế (khóa luận + bài báo)

Trả lời người dùng bằng tiếng Việt. Người dùng muốn làm **đủ phạm vi** (bộ mô hình SOTA bên dưới, MSTL/VMD/CEEMDAN, GA/PSO/GWO, web), không thu hẹp, và cần **hiểu** mọi phần để bảo vệ: giải thích trước khi code, chú thích tiếng Việt ở chỗ quan trọng, để người dùng tự kiểm chứng. Cách phân công đề xuất (chưa chốt): phần lõi (giao thức, chống rò rỉ, đánh giá) người dùng tự viết, Claude hướng dẫn và review; phần lặp lại Claude viết.

## Tài liệu
- `BRD – …md`, `SRS – …md`: bản 0.2 (01/12/2026). Bản gốc trước khi sửa nằm trong `_ban_goc/`.
- GVHD: thầy Trần Thái Hòa. Góp ý 01/12/2026: làm nền trước, mở rộng từng bước, mỗi bước so với nền.
- Repo của thầy (HOAHCE): chưa có link, cần để làm B0. Theo người dùng, repo có Seasonal Naive, Ridge, LSTM, GRU, CNN, Transformer + kết hợp; Optuna 15 lần thử; biến lịch + cờ ngày lũ; train bắt đầu 10/11/2022 (966 ngày). Chưa kiểm chứng.

## Dữ liệu (`data/hue_*_daily_visitors_clean.csv`; bản giống hệt ở thư mục gốc)
- 4 di tích × 1.393 ngày (01/11/2022–24/08/2026). Cột `split`: train 975 (đến 02/07/2025), validation 208 (03/07/2025–26/01/2026), test 210 (27/01–24/08/2026).
- Sạch: không thiếu ngày, không trùng, nội địa + quốc tế = tổng.
- **`visitors` là lượt vé bán.** Ngày miễn phí vé, khách nội địa gần 0 (không được đếm), khách quốc tế bình thường.
- Ngày 0 khách: Đại Nội 4, Tự Đức 5, Khải Định 11, Minh Mạng 15 (gồm đầu chuỗi 11/2022, 15/11/2023, 27–30/10/2025, 03/11/2025).
- Test cao hơn train 33–58% chủ yếu do mùa vụ; so cùng kỳ với 2025 chỉ từ −12% đến +5%.
- `events.csv`: 46 sự kiện có nguồn, chỉ còn loại có kế hoạch (`holiday_break`, `free_entry`, `festival`), dùng được cho ngày tương lai.
- Việc còn mở với `events.csv`: 30/4/2024 có lẽ nghỉ 5 ngày (27/4–1/5), cần văn bản xác nhận; 8 dòng thiếu link.
- **`_luu_tru/` (11/12/2026, góp ý GVHD: dữ liệu không dùng thì bỏ khỏi CSDL; người dùng muốn "bỏ tạm", có thể đưa lại):** `weather_hue_daily.csv` (trước ở `data/`, Open-Meteo ERA5) và `events_khong_dung.csv` (14 dòng `weather_disruption`/`closure`/`post_disaster` tách từ `events.csv`). Chỉ B1/B2 cũ, `tests/test_core.py` và `tools/make_notebook.py` đọc từ đây; `load_events` nhận danh sách file để ghép lại. Code thời tiết (`core/weather.py`, nhánh `panel.weather` trong features/SARIMAX/GRU) vẫn giữ cho B2 lưu trữ. Notebook SOTA không dùng; đã kiểm tra biến sự kiện biết trước giống hệt trước khi tách.

## Giao thức đã chốt (bất biến, có test)
- Bỏ 01–09/11/2022 ở cả 4 di tích, nên train còn 966 ngày (trùng với repo).
- Dự báo trực tiếp, mốc 1/7/14/30 ngày. Notebook SOTA (từ 12/12/2026): chân trời h = gộp các ngày t+1…t+h; B1/B2 cũ chấm tại đúng t+h. Lag luôn ≥ h.
- Chấm validation: học trên train. Chấm test: chọn cấu hình trên validation, học lại trên train + validation.
- Ngày mục tiêu cuối được học = ngày đầu tập chấm − h. Tham số giữ cố định khi chạy qua tập chấm, trạng thái cập nhật tới ngày gốc t.
- Ngày bất thường = 0 khách hoặc < 15% trung vị 28 ngày trước đó. Không dùng làm mục tiêu huấn luyện, không tính vào chỉ số validation. `closed` không bao giờ là biến đầu vào của ngày cần dự báo.
- Chỉ số trên thang số khách gốc (GVHD yêu cầu 12/12/2026): MAE, MSE, RMSE, MAPE, sMAPE, R² (riêng từng di tích rồi trung bình), giữ thêm MASE; sMAPE là chỉ số xếp hạng chính. Mốc so sánh: Naive và Seasonal Naive-7.
- Mọi bước Bn báo cả mức thay đổi so với bước trước (cùng mô hình) lẫn so với nền, kèm kiểm định Diebold–Mariano.
- Tối ưu (B4): mọi thuật toán cùng ngân sách 100–200 lần đánh giá × 5 seed.

## Bộ mô hình (chốt 09/12/2026, thay hẳn bộ cũ)
Thầy đã làm đề tài với ETS, SARIMAX, ARIMAX, TBATS, RandomForest, ARX-Ridge, LSTM, GRU, MLP, 1D-CNN, Transformer gốc, TFT → **không dùng các mô hình này nữa**, chỉ giữ Seasonal Naive-7 làm mốc.
Bộ mới: PatchTST, iTransformer, TimeMixer, TimeXer, TSMixerx, N-HiTS, NBEATSx (`neuralforecast`) + Chronos-2, TimesFM 3.0 (zero-shot, có/không biến ngoại sinh).
B1/B2 cũ (`backend/core/models/`, `results/B1_*`, `results/B2_*`, `Bao_cao_B1_B2.docx` (thư mục gốc)) chỉ còn là lưu trữ/tham chiếu, không phải kết quả chính. Kết luận B2 vẫn dùng được làm định hướng: sự kiện biết trước giúp, thời tiết tại ngày gốc gây nhiễu.

## Kế hoạch thí nghiệm
Giai đoạn hiện tại: tiền xử lý + baseline bộ mới, siêu tham số mặc định (`notebooks/sota_baseline_colab.ipynb`, chạy Colab T4, kết quả ra `results/sota/`). Sau đó: B3 + MSTL/VMD/CEEMDAN (cửa sổ trượt, tính một lần rồi lưu cache) → B4 GA/PSO/GWO so với Optuna và random search, trên bộ mô hình mới.

Notebook SOTA: mỗi mô hình dự báo 30 bước một lần (chân trời h = trung bình bước 1…h), rolling-origin từng ngày, không học lại ở mỗi cutoff; test học lại trên train + validation; log1p + z-score fit trên train; ngày bất thường thay bằng trung vị 28 ngày trước ở đầu vào, `available_mask = 0` khi học, loại khỏi chỉ số. Có cell kiểm tra rò rỉ (sửa dữ liệu sau t, dự báo không đổi). Chạy thử trên máy bằng `QUICK=1 DUBAOHUE_ROOT=... python notebooks/sota_baseline_colab.py`; sửa file `.py` rồi sinh lại `.ipynb` (dòng `# COLAB: ` thành lệnh `!` trong notebook).

## Code (`backend/`)
- `core/data.py` đọc, kiểm tra, tạo Panel và đánh dấu ngày bất thường. `core/features.py` ma trận trễ. `core/calendar_vn.py` bảng Tết/Giỗ Tổ 2022–2027. `core/metrics.py` chỉ số và DM. `core/models/` gồm Naive, SeasonalNaive7, ETS, SARIMAX, Ridge, RF, XGBoost, GRU theo giao diện `fit(panel, h, train_end)` / `predict(panel, dates)`.
- `experiments/b1_baseline.py` sinh `results/B1_*.csv` và `B1_run_config.json`.
- `tests/test_core.py`: 40 test (chống rò rỉ cho mọi mô hình, khớp statsmodels, tái lập). Chạy mất khoảng 15 phút trên laptop.

### Cài trên máy mới (Windows, Python 3.12)
```
cd backend
python -m venv .venv
.venv\Scripts\python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
.venv\Scripts\python -m pytest tests -q
.venv\Scripts\python -m experiments.b1_baseline
```

## [Lưu trữ – bộ mô hình cũ] Kết quả B1 (sMAPE % trên test, trung bình 4 di tích; mốc 1/7/14/30 ngày)
XGBoost 12,1 / 17,0 / 17,7 / 18,5 · GRU 12,3 / 16,6 / 18,7 / 21,3 · SARIMAX 12,3 / 19,1 / 22,8 / 29,9 · Naive 16,7 / 22,3 / 25,6 / 36,5.
GRU tốt nhất trên validation ở cả 4 mốc (mô hình được chọn theo giao thức). Các mô hình học máy và học sâu dự báo thấp hơn thực tế 3–13%.
Đề xuất BO-01 (chờ thầy duyệt): sMAPE mốc 1 ngày ≤ 15% ở mỗi di tích và thấp hơn Naive ít nhất 20%.

## [Lưu trữ – bộ mô hình cũ] Kết quả B2 ablation (07/12/2026, góp ý GVHD: thêm từng nhóm thuộc tính)
Chạy `experiments.b2_calendar_events` với `--no-events/--no-weather`, tổng hợp bằng `experiments.b2_ablation_summary` → `results/B2_ablation_*.csv`. Sự kiện + thời tiết vào Ridge/RF/XGBoost (qua `design()`), SARIMAX (exog: biết trước tại ngày s, không biết trước + thời tiết tại s−h; bỏ cột hằng trên train) và GRU (chuỗi 28 ngày quá khứ thêm kênh thời tiết + cờ không biết trước; vector ngày đích thêm cờ biết trước). ETS không nhận exog; Naive/SN7 là mốc.
- Sự kiện là nhóm giúp nhiều nhất, ở MỌI mô hình nhận được: `B2_evt` tốt nhất ở gần hết ô. SARIMAX 12,3/19,1/22,8/29,9 → 11,8/18,0/21,5/27,4; XGBoost thắng B1 13/16 ca, Ridge 12/16, RF 9/16, không thua ca nào.
- Thời tiết gây nhiễu ở MỌI mô hình, kể cả GRU dù được xem cả chuỗi 28 ngày (h=14: 18,3 → 21,6 so với chỉ lịch). RF thua B1 7/16, XGBoost 4/16, GRU 2/16 (gộp cả 3: GRU thua 4/16). Gộp cả 3 kém hơn bỏ thời tiết. Biến thể tốt nhất: lịch + sự kiện (`B2_evt`).
- DM theo từng di tích yếu lực với SARIMAX: sMAPE giảm ~1 điểm nhưng chỉ 2/16 ca có ý nghĩa.
- Độ nhạy số học: chạy song song giới hạn 2 luồng/tiến trình (`OMP_NUM_THREADS=2`, ghi trong run_config). So với bản mặc định luồng: SARIMAX/ETS/Ridge/RF khớp tuyệt đối, XGBoost lệch ≤0,13 điểm sMAPE, **GRU lệch tới ~1 điểm** → chênh lệch GRU < ~1 điểm không đáng tin; nên tăng số seed hoặc báo khoảng dao động. Các biến thể trong cùng lần chạy dùng cùng thiết lập nên so với nhau là công bằng.
- ETS "thắng 2/16" dù sMAPE giống hệt B1: do B1 chạy Python 3.12, B2 chạy 3.13 + thư viện mới (sai khác số rất nhỏ nhưng đều). So sánh giữa các biến thể B2 với nhau là sạch; so với B1 có lẫn sai khác môi trường.
- Chạy song song: `--part`/`--finalize` (36 việc = 4 biến thể × 9 phần, ~15 phút trên Xeon 36 nhân). Phải khởi chạy qua WMI (`Win32_Process.Create`), vì tiến trình con của phiên Claude Code bị tắt khi phiên kết thúc.

## Kết quả baseline bộ mới (10/12/2026, `results/sota/`, siêu tham số mặc định, 1 seed)
sMAPE test (h 1/7/14/30): TimesFM-3+exog 10,5/11,9/12,1/12,8 · Chronos-2+exog 10,4/11,9/12,9/14,4 · TimesFM-3 11,8/14,4/14,7/15,4 · TSMixerx 13,4/15,0/16,8/16,0 · Chronos-2 11,8/15,6/16,2/16,5 · NBEATSx/iTransformer/TimeXer/NHITS 15–23 · PatchTST, TimeMixer kém nhất ở h dài · SN7 22,3/22,3/25,6/34,9 (khớp B1 cũ → khung đánh giá nhất quán).
- TimesFM-3+exog tốt nhất trên validation ở cả 4 mốc → mô hình được chọn. Thắng SN7 có ý nghĩa 16/16; thắng TimesFM-3 không exog 11/16 (Chronos-2: 10/16) → biến lịch/sự kiện giúp rõ ở foundation model. TimesFM-3+exog vs Chronos-2+exog: 1 thắng, 0 thua → gần ngang nhau.
- Mô hình neuralforecast mặc định (input 60 ngày, 1 seed) kém hơn cả XGBoost cũ (B2_evt 11,5/14,9/15,2/16,8); cần tối ưu siêu tham số ở B4.
- Chạy trên máy: 22 tiến trình (mô hình × validation/test), `ONLY`/`PHASE`/`FC_CSV`, 3 luồng/tiến trình, ~2 giờ (PatchTST, TimesFM+exog, Chronos+exog chậm nhất trên CPU).

## Thực nghiệm 1/2 (11/12/2026, góp ý GVHD: so sánh bình đẳng) — `results/sota_tn/`, `docs/Bao_cao_thuc_nghiem_1_2.docx`
Thiết kế: TN1 = mọi mô hình trên dữ liệu gốc (không exog); TN2 = mọi mô hình nhận được exog × 4 cấu hình `goc`/`lich` (17 biến lịch)/`sukien` (3 cờ evt_)/`lich+sukien`, so với chính nó ở `goc` (DM). PatchTST, TimeMixer không nhận exog → chỉ TN1; TimeXer chỉ nhận exog quá khứ. Cùng giao thức, siêu tham số mặc định, seed 42. `results/sota/` là thiết kế cũ (chưa xoá, chờ người dùng).
- **Chân trời h = trung bình sai số các ngày 1…h** (người dùng chốt 12/12/2026; "dự báo 7 ngày là ngày 1…7, không phải ngày thứ 7"). Notebook giữ đủ 30 bước; `metrics_by_step.csv` cho từng ngày k; DM với chân trời h so chuỗi sai số trung bình 1…h theo ngày gốc. Kết quả chạy lại 12/12/2026 (bản 11/12 chấm tại đúng t+h đã bị thay).
- TN1 test sMAPE (h 1/7/14/30): TimesFM-3 11,8/13,8/14,4/15,0 (tốt nhất validation 4/4, test 3/4) · Chronos-2 11,8/14,6/15,4/16,1 (ngang TimesFM, DM 0/0) · neuralforecast tốt nhất mỗi h kém FM 2–7 điểm, chỉ thắng SN7 5–8/16 (gần như chỉ h1) · SN7 22,3/22,3/23,9/28,1. TimesFM, Chronos thắng SN7 16/16.
- TN2: exog giúp mọi mô hình; ô tốt nhất (28 ô) trên test: lich+sukien 20, lich 6, sukien 1, goc 1 (validation: 13/10/5/0). Lịch đóng góp chính (lich > sukien 7/7 mô hình). lich+sukien vs lich: thắng NHITS 10, TimesFM 6, NBEATSx 5/16; 0 ở Chronos/TSMixerx/TimeXer; iTransformer thua 2/16. lich+sukien vs goc: thắng 6–15/16. TimeXer (chỉ exog quá khứ) kém goc ở h1 với mọi cấu hình.
- Chọn theo validation: TimesFM-3 [lich+sukien] cả 4 h → test 10,5/11,7/11,9/12,3 (Chronos-2 [lich+sukien] 10,4/11,6/12,1/12,8, DM 0/0).
- Theo từng ngày: sai số tăng chủ yếu trong tuần đầu rồi chững (TimesFM gốc 11,8 → 14,4 ngày 7 → 15,4 ngày 30); exog giảm độ tăng; TSMixerx gốc vỡ ở cuối tháng (28,7% ngày 30).
- Báo cáo bản mới: `docs/Bao_cao_thuc_nghiem_1_2_v2.docx` (bản cũ đang mở trong Word nên không ghi đè được).
- Chạy: 60 tiến trình (mô hình × cấu hình × pha), `ONLY`/`EXOGS`/`PHASE`, gộp bằng `FC_CSV`. Máy 2 CPU = 2 processor group; luồng torch dồn vào nhóm 0 → phải ghim luồng (SetThreadGroupAffinity) để chia đều; người dùng muốn CPU ≤ ~80%.

## Tối ưu siêu tham số (12/12/2026) — `notebooks/bo_tuning.py`, `gpu/` (chạy GPU thuê, xem `gpu/HUONG_DAN.md`)
- BO (Optuna TPE, 50 lần thử, lần đầu = mặc định) chấm trên 1 tập validation: validation tốt lên (sMAPE ~30 → ~22) nhưng test KÉM hơn mặc định (validation là mùa thấp điểm, test có Tết/cao điểm). Kết quả này ở `results/bo/` (giao thức cũ, chỉ để tham khảo).
- GVHD duyệt: kiểm định chéo theo thời gian, KHÔNG trộn năm (rò rỉ). 4 fold: Tết 2025 (11/2024–02/2025), 30/4–đầu hè (03–06/2025), hè (07–09/2025), lũ–đông (10/2025–01/2026); điểm = sMAPE trung bình 4 fold. `BO_CV=expanding` (mặc định) | `sliding` (730 ngày) | `val`. Kết quả → `results/bo_<chế độ>/`. GVHD chưa chốt mở rộng hay trượt.
- **Sửa rò rỉ nhẹ (cách A, người dùng chọn):** trước đây notebook học tới sát ngày đầu tập chấm nhưng dự báo từ ngày gốc sớm hơn 30 ngày (trọng số đã thấy dữ liệu sau ngày gốc) và z-score lấy thống kê của cả train. Nay: học tới **ngày đầu tập chấm − 30** (`learn_dates`), chuẩn hoá lại theo đúng dữ liệu học của mỗi pha/fold (`make_long`), có assert + phép thử nhiễu (`leak_test` trong BO). Kết quả TN1/TN2 hiện có chạy theo cách cũ → cần chạy lại mặc định với giao thức mới để làm mốc (`gpu/run_eval.sh results/sota_gpu_macdinh`).
- Chấm cuối với tham số chọn bằng cửa sổ trượt phải đặt `TRAIN_WINDOW=730` cho notebook.
- 13/12/2026: BO v2 (`BO_SPACE=v2`, 60 lần thử; `batch_size` của neuralforecast = số chuỗi nên vô ích → dò `windows_batch_size`, `loss`, `num_lr_decays` + tham số riêng mô hình) chạy trên vast.ai RTX 4080S. Trên 4 fold v2 ≈ v1 (thắng/thua lẫn lộn, chênh < 0,5 trừ NBEATSx goc −1, TimeMixer +1,2). Tối ưu tuỳ chọn suy luận FM (`notebooks/fm_tuning.py`) chỉ lợi 0,1–0,3 điểm.
- **Thứ tự người dùng chốt 13/12/2026:** PSO (`notebooks/pso_tuning.py`, `gpu/run_pso.sh`; cấu hình `goc` và `lich+sukien`; cùng không gian v2, 4 fold, 60 lần học, hạt đầu = mặc định) → so PSO với BO → sau đó mới phân rã dữ liệu (B3) và cửa sổ trượt.
- **Kết quả 14/12/2026** (`results/_tu_gpu_v2/`; chấm cuối BO v2 và PSO dùng 5 seed, mặc định/BO v1 chỉ 1 seed → so với 2 bản đó có lẫn hiệu ứng trung bình seed). Rò rỉ OK 84/84. Test sMAPE h1/7/14/30: TimesFM-3 [lich+sukien, tuỳ chọn FM tối ưu] 10,28/11,32/11,60/11,92 (tốt nhất; mặc định 10,52/11,69/11,91/12,25). NF tốt nhất: NBEATSx [l+s] BO v2 11,88/13,68/14,67/16,03; TSMixerx [l+s] PSO 13,18/13,59/14,17/14,71. Tối ưu giúp nhiều ở h dài (NBEATSx goc h30 25,7 → 17,2).
- DM test BO v2 vs PSO (12 bài × 16 ô): BO thắng 17, thua 9, còn lại không khác biệt → hai thuật toán gần ngang; BO hơn ở goc (TSMixerx, PatchTST, iTransformer), PSO hơn ở TimeXer goc, iTransformer l+s. Cả hai thắng mặc định rõ ở NBEATSx/NHITS (13–16/16), không giúp TSMixerx goc (thua 4) và iTransformer goc.
- **Vấn đề chọn mô hình:** theo giao thức (chọn trên validation), h7/14/30 chọn NBEATSx [l+s] (val 17,71 < TimesFM 18,26) nhưng test kém TimesFM 2–4 điểm. Theo điểm 4 fold CV thì TimesFM (17,45) < NBEATSx (18,53) → chọn đúng. GVHD đã đồng ý chọn mô hình theo kiểm định chéo nhiều fold (người dùng xác nhận 14/12/2026) → chọn mô hình cuối theo 4 fold. Cửa sổ trượt 730 (BO v1) kém mở rộng 22/22 bài trên 4 fold.
- **14/12/2026:** đề xuất 14 hướng cải thiện gửi thầy (`docs/De_xuat_cai_thien_do_chinh_xac_v2.docx`). Người dùng chốt **làm dữ liệu trước**: A1 tách nội địa/quốc tế, A2 âm lịch rằm/mùng 1, A3 biến lịch bổ sung, A4 rà soát `events.csv`.

- **Thầy trả lời đề xuất (14/12/2026, Zalo):** cách chống rò rỉ OK nhưng hiệu năng còn thấp. Tối ưu với **không gian tìm kiếm rộng hơn** (hẹp quá dễ kẹt cục bộ); dò bằng **1 seed**, ổn rồi mới chấm 5 seed. 4 câu hỏi mục 2 (cửa sổ, fine-tune FM, học lại định kỳ, dữ liệu ngoài) em tự quyết theo thực nghiệm; trượt hay mở rộng đều được. **Mở rộng dữ liệu được khuyến khích** (người dùng: cào dự báo thời tiết hay gì cũng được). Tiêu chí: kết quả cuối cao, ổn định, không rò rỉ; phương pháp + cách triển khai thực nghiệm là đóng góp chính.
- Lưu ý dữ liệu thời tiết: chỉ được dùng **dự báo phát hành tại ngày gốc t** (không dùng thời tiết thực đo của ngày tương lai = rò rỉ). Open-Meteo Previous Runs API lưu dự báo cũ từ 01/2024 (đã tra 14/12/2026), tối đa 7 ngày trước → không phủ train 2022–2023, không phủ h > 7. **Nguồn chọn: NOAA GFS trên AWS** (có từ 01/11/2022, 16 ngày, miễn phí); đã thử tải được (`tools/gfs_thu.py`, cần `pip install eccodes`), ghi chép đầy đủ ở `docs/Du_lieu_du_bao_thoi_tiet.md`. Chưa tải đủ 1.393 ngày (~10 GB, ~2–3 giờ song song).
- **Mục tiêu người dùng (14/12/2026): kết quả cuối cao và ổn định hơn** — ưu tiên việc nào cải thiện thật kết quả chọn theo 4 fold, không làm cho đủ danh sách. Gộp dự báo (ensemble) người dùng **tạm bỏ** (14/12/2026), có thể xét lại sau. Thứ tự: A1 → tối ưu không gian rộng 1 seed → thời tiết GFS.
- **Code đợt GPU 15/12/2026 (người dùng duyệt A1 + BO rộng):**
  - Notebook có `SPLIT=tong|ndqt` (Cell 4b): `ndqt` = 8 chuỗi con `"<di tích>|nd"`/`"|qt"`, ngày bất thường lấy theo chuỗi tổng áp cho cả 2, ngày miễn vé không che (có cờ `evt_free_entry`), `to_sites()` cộng về tổng trước khi chấm. SN7 luôn dùng chuỗi tổng (`Y_IN_TOT`). `SITES` = để chấm, `SER` = chuỗi mô hình thấy.
  - `bo_tuning.py`: `BO_SPACE=v3` (không gian rộng hơn v2 ở mọi chiều, 20 lần thử ngẫu nhiên đầu, tổ hợp không hợp lệ → TrialPruned); thư mục `bo_cv_expanding_v3[_ndqt]`.
  - GPU: `gpu/run_a1.sh` (bước A1: mặc định NF + fm_tuning TimesFM/Chronos [lich+sukien], tong vs ndqt, bảng `results/A1_so_sanh.txt` qua `gpu/so_sanh_a1.py`) → `run_bo.sh` với `BAI=chinh` (7 bài: l+s cho 5 mô hình nhận exog, goc cho PatchTST/TimeMixer), `BO_TRIALS=100` → `run_eval.sh` 1 seed. Hướng dẫn ở cuối `gpu/HUONG_DAN.md`.
  - Đã chạy thử trên máy (QUICK=1, neuralforecast 3.4 cài tạm ở scratchpad): notebook ndqt + NHITS OK, rò rỉ OK; BO v3 ndqt TimeXer chạy được. Chưa thử được fm_tuning ở ndqt (máy không có timesfm/chronos).
- **Kết quả A1 (`results/A1_so_sanh.txt` trên máy GPU): tách nội địa/quốc tế KHÔNG giúp → dùng `SPLIT=tong`.** sMAPE 4 fold tong → ndqt: TimesFM-3 [l+s] tối ưu 17,45 → 17,78, mặc định 17,62 → 17,89; Chronos-2 19,69 → 19,78 (mặc định 19,97 → 19,79); NBEATSx +2,26, NHITS +1,62, TSMixerx +1,90, TimeXer +3,83 (thua 3–4/4 fold); iTransformer/TimeMixer ≈; chỉ PatchTST goc lợi (−1,38, vẫn rất kém). Theo fold: tách thiệt nhất ở fold Tết (đỉnh nội địa nhọn; TimesFM 16,7 → 18,7), lợi nhẹ ở lũ–đông (quốc tế chiếm tỉ trọng; 23,6 → 22,8). Đây là kết quả âm cần ghi vào khóa luận.
- **BO v3 + chấm cuối (15/12/2026, `results/_tu_gpu_v3/results/`, file gốc `ketqua_gpu_1512.tar.gz`):** BO v3 `tong`, 100 lần thử/bài (song song nên 100–104; tốt nhất đều nằm trong 100 lần đầu, iTransformer #87). Điểm 4 fold tốt nhất (v1 / v2 / v3): TSMixerx 18,36/19,17/**18,21** · NBEATSx 19,41/**18,53**/18,98 · NHITS 19,99/19,73/**19,43** · TimeXer 20,95/21,42/**20,81** · iTransformer 20,55/20,39/**20,12** · PatchTST 22,70/22,70/**21,59** · TimeMixer **23,27**/24,45/23,56. → Không gian rộng chỉ lợi 0–1 điểm, tối ưu đã bão hoà; không NF nào vượt TimesFM (17,45). Cấu hình thắng khá nhỏ (input 56–112, 500–3000 bước), lợi chủ yếu từ lr/loss/scaler.
  - Chọn tham số mỗi mô hình = bộ có điểm 4 fold tốt nhất trong v1/v2/v3 (`params_chon_5seed.json`). Chấm 5 seed (`sota_gpu_5seed`) test h1/7/14/30: TSMixerx [l+s] 12,55/13,36/14,07/15,18 · NBEATSx [l+s] (v2) 11,88/13,68/14,67/16,03 (khớp tuyệt đối lần 14/12 → tái lập) · NHITS 12,54/14,60/15,74/17,37 · TimeXer 16,24/17,94/18,44/18,63 · iTransformer 14,86/17,54/18,75/19,58 · PatchTST [goc] 14,14/17,05/18,37/19,90 · TimeMixer [goc] (v1) 14,23/17,58/19,72/21,93.
  - `sota_gpu_v3` (1 seed, gồm FM + mốc `goc` mặc định theo giao thức mới): TimesFM-3 [l+s] 10,28/11,32/11,60/11,92 (giống hệt 14/12; tốt nhất validation và 4 fold → **mô hình cuối**), Chronos-2 [l+s] 10,31/11,56/12,09/12,54; NF `goc` mặc định h30 23,8–25,7 → tối ưu + lịch/sự kiện giảm 6–8 điểm ở h dài. iTransformer dao động seed lớn (1 seed h30 20,67 vs 5 seed 19,58).
  - Sự cố: chạy BO + chấm song song làm hết VRAM (TimeMixer test lỗi OOM, đã chạy bù); lỡ chạy `run_eval` 2 lần cùng thư mục → tắt cả hai (`kill -- -PGID`), xoá phần dở, chạy lại. Rò rỉ OK ở mọi phần.
- Người dùng bỏ hướng "ngày lễ của thị trường khách quốc tế" (14/12/2026). Thứ tự còn lại: A1 tách nội địa/quốc tế → A2/A3 (rằm/mùng 1, nghỉ hè, ngày cầu nối) → Google Trends → lịch tàu biển Chân Mây → dự báo thời tiết.
- **14/12/2026 (máy nhà):** A2/A3 code xong – `core/lunar_vn.py` (âm lịch VN, thuật toán Hồ Ngọc Đức múi +7, khớp 6 Tết + 6 Giỗ Tổ 2022–2027), `calendar_vn.calendar_ext` (am_mung1, am_ram, am_ram_lon, am_ngay_sin/cos, nghi_he 01/06–20/08, cau_noi, cuoi_tuan_dai); notebook thêm cấu hình `lich2`, `lich2+sukien` (chỉ chạy khi gọi qua EXOGS, mặc định vẫn 4 cấu hình cũ). Đo trên GPU: `gpu/run_a2.sh` → `results/A2_so_sanh.txt` (QUICK trên máy: rò rỉ OK). GFS: `tools/gfs_tai.py` tải đủ 1.393 ngày gốc (32 luồng, ~1,5 giờ, cache `data/_gfs_cache/`, chạy lại được) → `data/gfs_hue_du_bao.csv` (ngay_goc, k=1…15, ngay_dich, mua_mm, tmax_c); khớp ví dụ 15/09/2025 trong docs.
- **15/12/2026:** dữ liệu GFS đã push (`data/gfs_hue_du_bao.csv`, thiếu ngày gốc 30/11/2022 do file NOAA hỏng). Đối chiếu ERA5: mưa tương quan 0,75 (k=1) → 0,16 (k=15), Tmax sai 1,3 → 2,9 °C. Notebook thêm cấu hình `lich+sukien+tt`, `lich2+sukien+tt` (chỉ TimesFM-3/Chronos-2; neuralforecast tự bỏ qua): `wx_for(t)` tạo tt_mua (log1p, z), tt_tmax (z), tt_thieu theo từng ngày gốc – lịch sử dùng dự báo 1 ngày, t+1…t+15 dùng bản phát hành t (thiếu → t−1), k>15 = 0 + cờ; chuẩn hoá bằng hằng số từ trước 01/10/2024; `wx_leak_check` ở Cell 9. GPU: `gpu/run_tt.sh` → `results/TT_so_sanh.txt`.
- **R² gộp (16/12/2026):** bài DEFI 2026 của thầy (GRU toàn cục) báo R² **gộp 4 di tích** (một cột, một trung bình chung) và chấm **đúng ngày h** → cao hơn R² riêng rất nhiều (75% phương sai gộp là chênh lệch quy mô giữa di tích; SN7 gộp 0,67 vs riêng −0,45). Tính lại từ predictions của thầy khớp tuyệt đối (GRU gộp 0,940/0,879/0,877; riêng ĐN 0,79/0,53/0,52). Cùng ô: TimesFM-3 [l+s] gộp 0,958/0,959/0,951, riêng TB 0,81/0,79/0,75 (GRU 0,69/0,44/0,40). Báo cáo `docs/So_sanh_R2_bai_bao_DEFI_2026.docx` (đã gửi thầy; thầy: "chỉnh lại để chạy rồi xuất kết quả ra để viết bài"). Notebook Cell 11 nay xuất cả `R2_gop`, `RMSE_gop`; `tools/xuat_ket_qua.py` xuất Excel cả 2 cách chấm h → `results/ket_qua_viet_bai/`.
- **Báo cáo 3 vòng tối ưu** (`tools/bao_cao_toi_uu_3_vong.py` → `docs/Bao_cao_toi_uu_3_vong.docx`, `results/ket_qua_viet_bai/toi_uu_3_vong.xlsx`): DM test vs mặc định BO v1 51/8, BO v2 80/14, PSO 84/8 (thắng/thua, 12 bài × 16 ô); mặc định/BO v1 1 seed, BO v2/PSO 5 seed.
- **Thực nghiệm nhỏ Đại Nội** (`backend/experiments/tn_dainoi.py` → `results/tn_dainoi/`): LSTM/GRU/BiGRU, RF, XGBoost, ARIMA, SARIMA, AR-GARCH, 6 chỉ số, cùng giao thức.
- **GRU + PSO trên máy nhà** (`results/pso_gru/`, GRU thêm vào `EXTRA_CLASSES`, chỉ chạy khi gọi tên; `pso_tuning.py` có `PSO_PARALLEL`/`PSO_THREADS` học song song các hạt, kết quả giống tuần tự): l+s, 60 lần học, 4 fold. **Xong 22/12/2026** (bị cúp điện/tắt máy nhiều lần, chạy tiếp bằng `chay_tiep.cmd`, journal giữ các lần đã xong; venv nay ở `C:\Users\Admin\venvs\sota`): 4 fold 25,29 → **20,17** (fold 21,87/15,59/16,94/26,27), ngang iTransformer (20,12), kém TimesFM 2,7. Tham số: input 56, encoder 2×64, decoder 2×64, dropout 0,34, MAE, lr 1,6e-4, 3000 bước (`results/pso_gru/params.json`). Test 5 seed sMAPE 1..h (h1/7/14/30): GRU PSO 15,16/15,29/15,44/15,53, mặc định 18,21/18,70/18,95/18,85 (DM 7/0).
- **LSTM + PSO (22/12/2026, `results/pso_lstm/`, `results/lstm_eval/`)**: cùng cách như GRU. 4 fold mặc định 22,05 → PSO **20,34** (fold 20,41/18,92/16,21/25,82). Tham số: input 28, encoder 2×128, decoder 2×64, dropout 0,34, MAE, lr 3,9e-4, 1000 bước. Test 5 seed sMAPE 1..h: LSTM PSO 15,32/14,57/14,07/14,21, mặc định 15,52/16,14/16,59/17,29 (DM 2/0); LSTM PSO vs GRU PSO 0/0; vs TimesFM 0/11; vs SN7 16/0. Bảng: `tools/bao_cao_gru.py` → `results/gru_eval/bang_gru.xlsx` (không đưa bài DEFI vào).

## Việc tiếp theo
1. ~~Chạy baseline bộ mới~~ (xong 10/12/2026 trên máy, xem trên). ~~Thực nghiệm 1/2~~ (xong 11/12/2026).
2. Thêm kiểm định Diebold–Mariano so với Seasonal Naive-7 cho bộ mới; mô hình học sâu cần nhiều seed.
3. Còn mở: âm lịch rằm/mùng 1 (FR-34), ngưỡng BO-01, vé bán ≠ khách thực tế, cập nhật BRD/SRS theo bộ mô hình mới.
