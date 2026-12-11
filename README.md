# Dự báo lượng khách di tích Huế

Khóa luận và nghiên cứu (đang thực hiện): dự báo lượng khách theo ngày cho Đại Nội, lăng Tự Đức, lăng Minh Mạng và lăng Khải Định; so sánh nhiều mô hình và đóng gói thành web cho người không biết lập trình.

## Nguồn dữ liệu
- `data/hue_*_daily_visitors_clean.csv`: lượt vé bán theo ngày, 01/11/2022–24/08/2026. Nguồn: Trung tâm Bảo tồn Di tích Cố đô Huế. Khi dùng lại dữ liệu này, vui lòng ghi rõ nguồn.
- `events.csv`: sự kiện biết trước (Festival Huế, kỳ nghỉ lễ dài, ngày miễn phí vé), do tác giả tự tổng hợp; mỗi dòng có cột nguồn.
- `_luu_tru/`: dữ liệu không dùng trong mô hình, tạm chuyển ra khỏi cơ sở dữ liệu chính (xem `_luu_tru/README.md`), chỉ để chạy lại thí nghiệm B1/B2 cũ:
  - `events_khong_dung.csv`: 14 sự kiện không biết trước (gián đoạn do thời tiết, đóng cửa, sau thiên tai).
  - `weather_hue_daily.csv`: thời tiết Huế theo ngày (01/11/2022–24/08/2026), 16.4637°N 107.5909°E. Lấy qua [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (dữ liệu tái phân tích ERA5, lấy ngày 04/12/2026). Cột: `precipitation_mm`, `rain_mm`, `temp_max_c`, `temp_min_c`, `windspeed_max_kmh`, `windgust_max_kmh`, `weathercode` (mã WMO). Đã đối chiếu với đợt lũ 26/10–3/11/2025 trong `events_khong_dung.csv` (mưa 97–103mm/ngày, weathercode 65 = mưa to) — khớp.

## Cấu trúc
- `BRD – …md`, `SRS – …md`: yêu cầu nghiệp vụ và đặc tả phần mềm.
- `backend/core/`: đọc dữ liệu, tạo đặc trưng, mô hình, chỉ số đánh giá.
- `backend/experiments/`: các thí nghiệm theo bước (B1 = nền).
- `backend/tests/`: kiểm thử, gồm kiểm tra chống rò rỉ dữ liệu.
- `notebooks/sota_baseline_colab.ipynb`: bộ mô hình mới, Thực nghiệm 1 (dữ liệu gốc) và 2 (biến ngoại sinh).
- `results/`: kết quả thí nghiệm (`results/sota_tn/` = Thực nghiệm 1/2).

## Chạy (Windows, Python 3.12)
```
cd backend
python -m venv .venv
.venv\Scripts\python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
.venv\Scripts\python -m pytest tests -q
.venv\Scripts\python -m experiments.b1_baseline
```

Đây là sản phẩm đang làm dở; tài liệu và kết quả chưa được giảng viên hướng dẫn duyệt.
