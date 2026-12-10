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
- `events.csv`: 60 sự kiện có nguồn. Loại có kế hoạch (`holiday_break`, `free_entry`, `festival`) dùng được cho ngày tương lai. Loại không biết trước (`weather_disruption`, `closure`, `post_disaster`) chỉ dùng làm mặt nạ hoặc biến trạng thái tại ngày gốc t. `post_disaster` suy từ dữ liệu nên không bao giờ làm biến đầu vào.
- Việc còn mở với `events.csv`: 30/4/2024 có lẽ nghỉ 5 ngày (27/4–1/5), cần văn bản xác nhận; 8 dòng thiếu link.
- `data/weather_hue_daily.csv`: thời tiết theo ngày cùng khung 01/11/2022–24/08/2026, lấy từ Open-Meteo Historical Weather API (ERA5), đã đối chiếu khớp với đợt lũ 26/10–3/11/2025. Cột: `precipitation_mm`, `rain_mm`, `temp_max_c`, `temp_min_c`, `windspeed_max_kmh`, `windgust_max_kmh`, `weathercode`. Đã nối vào `features.design()` qua `core/weather.py`: vì thời tiết thật của ngày mục tiêu không biết trước được (khác `holiday_break`/`festival`), chỉ dùng `precipitation_mm`/`temp_max_c` shift theo h (giống `lag_k`/`roll7` của số khách) — `{var}_t0`, `{var}_roll7` tại ngày gốc t. Bỏ gió/weathercode vì trùng tín hiệu với `weather_disruption`/`closure` trong `events.csv`.

## Giao thức đã chốt (bất biến, có test)
- Bỏ 01–09/11/2022 ở cả 4 di tích, nên train còn 966 ngày (trùng với repo).
- Dự báo trực tiếp, mốc 1/7/14/30 ngày, chấm tại đúng t+h. Lag luôn ≥ h.
- Chấm validation: học trên train. Chấm test: chọn cấu hình trên validation, học lại trên train + validation.
- Ngày mục tiêu cuối được học = ngày đầu tập chấm − h. Tham số giữ cố định khi chạy qua tập chấm, trạng thái cập nhật tới ngày gốc t.
- Ngày bất thường = 0 khách hoặc < 15% trung vị 28 ngày trước đó. Không dùng làm mục tiêu huấn luyện, không tính vào chỉ số validation. `closed` không bao giờ là biến đầu vào của ngày cần dự báo.
- Chỉ số trên thang số khách gốc; sMAPE là chỉ số xếp hạng chính. Mốc so sánh: Naive và Seasonal Naive-7.
- Mọi bước Bn báo cả mức thay đổi so với bước trước (cùng mô hình) lẫn so với nền, kèm kiểm định Diebold–Mariano.
- Tối ưu (B4): mọi thuật toán cùng ngân sách 100–200 lần đánh giá × 5 seed.

## Bộ mô hình (chốt 09/12/2026, thay hẳn bộ cũ)
Thầy đã làm đề tài với ETS, SARIMAX, ARIMAX, TBATS, RandomForest, ARX-Ridge, LSTM, GRU, MLP, 1D-CNN, Transformer gốc, TFT → **không dùng các mô hình này nữa**, chỉ giữ Seasonal Naive-7 làm mốc.
Bộ mới: PatchTST, iTransformer, TimeMixer, TimeXer, TSMixerx, N-HiTS, NBEATSx (`neuralforecast`) + Chronos-2, TimesFM 3.0 (zero-shot, có/không biến ngoại sinh).
B1/B2 cũ (`backend/core/models/`, `results/B1_*`, `results/B2_*`, `Bao_cao_B1_B2.docx` (thư mục gốc)) chỉ còn là lưu trữ/tham chiếu, không phải kết quả chính. Kết luận B2 vẫn dùng được làm định hướng: sự kiện biết trước giúp, thời tiết tại ngày gốc gây nhiễu.

## Kế hoạch thí nghiệm
Giai đoạn hiện tại: tiền xử lý + baseline bộ mới, siêu tham số mặc định (`notebooks/sota_baseline_colab.ipynb`, chạy Colab T4, kết quả ra `results/sota/`). Sau đó: B3 + MSTL/VMD/CEEMDAN (cửa sổ trượt, tính một lần rồi lưu cache) → B4 GA/PSO/GWO so với Optuna và random search, trên bộ mô hình mới.

Notebook SOTA: mỗi mô hình dự báo 30 bước một lần (chân trời k = bước k), rolling-origin từng ngày, không học lại ở mỗi cutoff; test học lại trên train + validation; log1p + z-score fit trên train; ngày bất thường thay bằng trung vị 28 ngày trước ở đầu vào, `available_mask = 0` khi học, loại khỏi chỉ số. Có cell kiểm tra rò rỉ (sửa dữ liệu sau t, dự báo không đổi). Chạy thử trên máy bằng `QUICK=1 DUBAOHUE_ROOT=... python notebooks/sota_baseline_colab.py`; sửa file `.py` rồi sinh lại `.ipynb` (dòng `# COLAB: ` thành lệnh `!` trong notebook).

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

## Việc tiếp theo
1. ~~Chạy baseline bộ mới~~ (xong 10/12/2026 trên máy, xem trên).
2. Thêm kiểm định Diebold–Mariano so với Seasonal Naive-7 cho bộ mới; mô hình học sâu cần nhiều seed.
3. Còn mở: âm lịch rằm/mùng 1 (FR-34), ngưỡng BO-01, vé bán ≠ khách thực tế, cập nhật BRD/SRS theo bộ mô hình mới.
