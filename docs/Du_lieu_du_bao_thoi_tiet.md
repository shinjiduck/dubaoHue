# Dữ liệu dự báo thời tiết cho mô hình (ghi chép 14/12/2026)

## Vì sao phải là *dự báo*, không phải thời tiết thực đo
Tại ngày gốc t, ta chưa biết thời tiết thật của ngày t+1…t+30. Nếu đưa thời tiết thực đo (ERA5, trạm đo) của
ngày cần dự báo vào mô hình là **rò rỉ** (mô hình "nhìn thấy tương lai"). Chỉ hợp lệ khi dùng **bản dự báo đã
phát hành tại ngày t**. B2 cũ chỉ dùng thời tiết thực đo *tại ngày t* (không rò rỉ nhưng ít thông tin) → gây nhiễu.

## Các nguồn đã tra
| Nguồn | Phủ | Xa nhất | Kết luận |
|---|---|---|---|
| Open-Meteo Previous Runs API | từ 01/2024 | 7 ngày | Không phủ train 2022–2023 → loại |
| Open-Meteo Historical Forecast API | từ 2022 | — | Ghép phần đầu của mỗi lần chạy ≈ thực đo → **rò rỉ**, loại |
| **NOAA GFS trên AWS** (`noaa-gfs-bdp-pds`) | **có từ 01/11/2022** (đã thử 01/11/2022, 15/06/2023, 01/01/2025) | **16 ngày (384 giờ)** | **Chọn** — miễn phí, không cần tài khoản |
| ECMWF TIGGE / S2S | từ 2006 / 46 ngày | 15 / 46 ngày | Cần đăng ký nghiên cứu, nặng; để dự phòng |

## Cách lấy (đã chạy thử, `tools/gfs_thu.py`)
- Bản chạy **00Z ngày t** (= 07:00 giờ VN, NOAA phát hành khoảng 3,5 giờ sau → có trong buổi sáng ngày t).
- Lưới 0,5° (`pgrb2.0p50`), ô gần Huế nhất: 16,5°N 107,5°E.
- Chỉ tải các message cần qua byte-range theo file `.idx` (~7 MB / ngày gốc thay vì vài GB).
- **Mưa ngày t+k** = APCP tích luỹ (0–(24k+18) giờ) − APCP (0–(24(k−1)+18) giờ) → cửa sổ 18Z–18Z = 01:00–01:00 giờ VN.
- **Nhiệt độ cao nhất ngày t+k** = TMAX 6 giờ kết thúc lúc 12Z (13:00–19:00 giờ VN).
- Có được k = 1…15. Ngày 16–30 **không có dự báo** → điền mức trung bình (0 sau chuẩn hoá) + cờ `wx_missing = 1`.

## Thử nghiệm (so với ERA5 thực đo trong `_luu_tru/weather_hue_daily.csv`)
- Bản 00Z 15/09/2025: dự báo mưa rất lớn ngày t+13, t+14 (28–29/09: 182, 216 mm); thực tế mưa lớn 27–28/09
  (67, 97 mm, bão cuối tháng 9) → bắt được trước ~2 tuần, lệch ~1 ngày, lượng mưa phóng đại.
- Bản 00Z 10/11/2022: không bắt được đợt mưa 20–21/11 (thực đo 23, 58 mm; dự báo 2,0 và 0,1 mm ở t+10, t+11).
- Nhiệt độ lệch 0,5–2 °C (GFS hơi thấp hơn thực đo).
- → Đúng như kỳ vọng: có ích ở chân trời ngắn và với hiện tượng lớn (bão, lũ); xa hơn ~10 ngày chất lượng giảm.

## Chi phí tải đủ
1.393 ngày gốc × ~7 MB ≈ 10 GB; tuần tự ~100 giây/ngày (≈ 40 giờ) → chạy song song 16 luồng ≈ 2–3 giờ.
Kết quả lưu thành bảng dài `origin_date, k, precip_mm, tmax_c` (1.393 × 15 dòng), tính một lần rồi dùng lại.

## Chuẩn hoá khi đưa vào mô hình (chưa làm)
- Mưa: `log1p(mm)` (phân phối lệch mạnh: phần lớn ~0, vài ngày bão hàng trăm mm) + cờ mưa to (ngưỡng chọn trên train).
- Nhiệt: z-score.
- Thống kê chuẩn hoá fit **chỉ trên dữ liệu học của từng pha/fold** (như `make_long` với số khách).
- Biến thời tiết của ngày t+k phải lấy từ **bản phát hành ngày t**, nên mỗi ngày gốc có một bộ giá trị riêng cho
  t+1…t+30 (khác biến lịch). Cần kiểm tra mô hình nào nhận được biến ngoại sinh "theo ngày gốc" như vậy
  (TimesFM/Chronos nhận covariate tương lai theo từng lần gọi → được; neuralforecast `futr_exog` lấy theo ngày
  đích, không phân biệt ngày gốc → cần cách đưa riêng).

## Đã tải đủ (16/12/2026, `tools/gfs_tai.py`) → `data/gfs_hue_du_bao.csv`
- 1.392/1.393 ngày gốc × k = 1…15 = 20.880 dòng (`ngay_goc, k, ngay_dich, mua_mm, tmax_c`). Thiếu 30/11/2022
  (file f084 trên NOAA hỏng, tải lại 10 lần vẫn lỗi) → coi là "không có dự báo".
- So với ERA5 thực đo (`_luu_tru/weather_hue_daily.csv`, 20.760 cặp) – chất lượng giảm dần theo chân trời:

| k (ngày tới) | tương quan mưa | tương quan log(1+mưa) | MAE nhiệt cao nhất (°C) | bắt được mưa to ≥ 30 mm |
|---|---|---|---|---|
| 1 | 0,75 | 0,77 | 1,30 | 66% |
| 3 | 0,56 | 0,72 | 1,49 | 52% |
| 7 | 0,34 | 0,54 | 1,91 | 35% |
| 10 | 0,22 | 0,40 | 2,41 | 23% |
| 15 | 0,16 | 0,29 | 2,91 | 18% |

→ Có ích rõ ở tuần đầu (h ≤ 7), sau ~10 ngày gần như chỉ còn mức khí hậu. Khi đưa vào mô hình nên dùng log(1+mưa).
