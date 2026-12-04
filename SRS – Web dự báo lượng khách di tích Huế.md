# SRS – Web dự báo lượng khách di tích Huế

Nov 30, 2026 · @ShinjiDuck

## 1. Giới thiệu

**Mục đích.** Tài liệu đặc tả đầy đủ hệ thống phải làm gì để đáp ứng 13 yêu cầu nghiệp vụ trong BRD; là căn cứ để thiết kế, lập trình, kiểm thử và nghiệm thu. Phiên bản 0.2 (bản nháp, 01/12/2026): sửa theo kết quả kiểm tra 4 file dữ liệu, gồm quy tắc lag, horizon, ngày bất thường, mốc so sánh và giao thức chấm test.

**Phạm vi sản phẩm.** Ứng dụng web "Hue Visitor Forecast" chạy trên trình duyệt, cho phép tải dữ liệu khách theo ngày, tiền xử lý, huấn luyện và so sánh nhiều mô hình, chọn mô hình tốt nhất, dự báo tương lai và xuất kết quả. Giai đoạn 2 bổ sung tối ưu siêu tham số và giải thích mô hình.

**Thuật ngữ**

| Thuật ngữ | Ý nghĩa |
| --- | --- |
| Chuỗi (series) | Dữ liệu khách theo ngày của một di tích |
| Horizon (h) | Số ngày dự báo trước. Chấm điểm tại đúng ngày t+1, t+7, t+14, t+30 (t = ngày gốc) |
| Ngày bất thường | Ngày 0 khách, hoặc dưới 15% trung vị 28 ngày trước đó (chỉ nhìn quá khứ) |
| Lag | Giá trị của k ngày trước, dùng làm đầu vào; luôn có k ≥ h |
| Mô hình toàn cục (global) | Một mô hình học chung từ nhiều di tích, có biến đánh dấu di tích |
| Mô hình cục bộ (local) | Mỗi di tích một mô hình riêng |
| Run | Một lần chạy: dữ liệu + cấu hình tiền xử lý + danh sách mô hình + kết quả |
| HPO | Tối ưu siêu tham số |
| sMAPE, MAE, RMSE, R², DA | Chỉ số đánh giá; công thức ở FR-M4 |

**Tài liệu tham chiếu:** BRD – Web dự báo lượng khách di tích Huế; Đề cương cơ bản; Tổng quan tài liệu – Mô hình dự báo nhu cầu du lịch; [Hyndman & Athanasopoulos – FPP3](https://otexts.com/fpp3/).

## 2. Mô tả tổng quan

**Nhóm người dùng**

| Nhóm | Đặc điểm | Chức năng dùng |
| --- | --- | --- |
| Nghiên cứu viên / phân tích | Biết thống kê cơ bản, không muốn viết code | Tất cả module M1–M7 |
| Cán bộ quản lý di tích | Không chuyên kỹ thuật | Xem kết quả, dự báo tương lai, xuất file (M5) |

**Môi trường vận hành**

- Trình duyệt Chrome, Edge, Firefox bản hiện hành; màn hình ≥ 1280 px.
- Máy chủ: backend FastAPI + worker + Redis chạy bằng Docker trên VPS hoặc Render/Railway; frontend triển khai trên Vercel hoặc Netlify; chỉ CPU, khoảng 2 GB RAM.
- Backend Python 3.10 trở lên; frontend Node.js 20 trở lên, TypeScript.

**Ràng buộc thiết kế**

- Tách hai phần: backend FastAPI (Python) cung cấp REST API; frontend React + TypeScript chỉ gọi API, không chứa logic mô hình. Tác vụ dài (huấn luyện, tối ưu) chạy nền qua hàng đợi; frontend hỏi trạng thái để hiển thị tiến độ.
- Mọi mô hình cài theo một giao diện chung (`fit`, `predict`, `get_params`) để thêm mô hình mới không phải sửa giao diện.
- Dữ liệu tải lên và kết quả gắn với mã run, tự xóa sau 7 ngày.
- TFT/Transformer không có trong giai đoạn 1 vì cần GPU.

**Giả định và phụ thuộc:** thư viện statsmodels, scikit-learn, xgboost, PyTorch (hoặc Keras), statsforecast, prophet, vmdpy (VMD), EMD-signal (CEEMDAN), requests (lấy thời tiết Open-Meteo), optuna, mealpy/pyswarms, shap; backend fastapi, uvicorn, pydantic, rq (hoặc celery) + Redis, SQLAlchemy; frontend React, Vite, shadcn/ui, Recharts hoặc ECharts, TanStack Query; dữ liệu mẫu là 4 file `hue_*_daily_visitors_clean.csv`.

## 3. Kiến trúc hệ thống

&#91;embedded content: kiến trúc giai đoạn 1 · 4 tầng, 7 module\]

Frontend và backend chỉ nói chuyện qua REST API, nên có thể làm song song và thay frontend mà không động tới mô hình. Mọi module gọi mô hình qua lớp mô hình chung, nên thêm mô hình mới (TFT, N-BEATS) chỉ cần viết một lớp. Huấn luyện và tối ưu có thể mất vài phút, nên API trả về mã job ngay và worker chạy phía sau.

**API chính (phiên bản /api/v1)**

| Phương thức | Đường dẫn | Việc làm | Trả về | FR |
| --- | --- | --- | --- | --- |
| POST | /datasets | Tải file lên, kiểm tra | dataset\_id, danh sách lỗi/cảnh báo, thống kê | FR-01…FR-04 |
| POST | /datasets/sample | Nạp dữ liệu mẫu 4 di tích Huế | dataset\_id | FR-07 |
| GET | /datasets/{id}/series | Chuỗi ngày và số liệu khám phá để vẽ biểu đồ | JSON chuỗi, trung bình theo thứ/tháng | FR-05, FR-06 |
| POST | /datasets/{id}/weather | Lấy thời tiết Open-Meteo cho khoảng ngày của dữ liệu, hoặc nhận file tải lên | số ngày đã khớp, cảnh báo thiếu | FR-33 |
| POST | /datasets/{id}/events | Tải `events.csv` | số sự kiện, lỗi định dạng | FR-34 |
| POST | /datasets/{id}/preprocess | Áp cấu hình tiền xử lý (gồm biến ngoài, phân rã) | prep\_id, xem trước, mốc ngày train/val/test | FR-08…FR-14, FR-35 |
| POST | /runs | Tạo lần chạy: mô hình, horizon, chế độ, bước thí nghiệm B1–B4 | run\_id, job\_id | FR-15…FR-21, FR-36 |
| GET | /jobs/{id} | Trạng thái job | queued / running / done / failed, % theo mô hình | FR-19 |
| DELETE | /jobs/{id} | Hủy job | trạng thái cancelled | FR-19 |
| GET | /runs/{id}/results | Chỉ số, xếp hạng, dự báo trên test | JSON | FR-22…FR-27 |
| GET | /runs/compare?base={id}&with={id} | So sánh một run với run nền | bảng thay đổi sai số, kết quả Diebold–Mariano | FR-37 |
| POST | /runs/{id}/forecast | Dự báo N ngày tới bằng mô hình tốt nhất | job\_id → chuỗi dự báo | FR-28 |
| GET | /runs/{id}/export?format=csv\|xlsx\|json | Tải file kết quả | file | FR-29 |
| POST | /runs/{id}/tuning | Chạy tối ưu GA, PSO (GWO), Optuna, Random search | job\_id | FR-30, FR-31 |
| GET | /runs/{id}/shap | Giá trị SHAP | JSON | FR-32 |

Tài liệu API chi tiết (schema từng trường) do FastAPI tự sinh tại /docs.

## 4. Yêu cầu chức năng

37 yêu cầu trong 8 module; cột BR cho biết yêu cầu nghiệp vụ nào trong BRD được đáp ứng.

### M1. Quản lý dữ liệu

| Mã | Yêu cầu | Quy tắc / chi tiết | Ưu tiên | BR |
| --- | --- | --- | --- | --- |
| FR-01 | Tải lên một hoặc nhiều file CSV/XLSX | ≤ 20 MB/file; nhiều file được gộp theo cột địa điểm; đọc được UTF-8 có BOM | Must | BR-01 |
| FR-02 | Nhận diện cột | Tự nhận `date`, `destination`, `visitors`; người dùng sửa lại được | Must | BR-01 |
| FR-03 | Kiểm tra dữ liệu | Báo lỗi: ngày trùng trong cùng di tích, sai định dạng ngày, giá trị âm; cảnh báo: ngày thiếu, chuỗi < 365 ngày, nội địa + quốc tế ≠ tổng | Must | BR-01 |
| FR-04 | Xem trước và thống kê nhanh | 20 dòng đầu; mỗi di tích: số ngày, khoảng ngày, số ngày 0 khách, min/max/trung bình | Must | BR-01 |
| FR-05 | Biểu đồ chuỗi gốc | Đường theo ngày, bật/tắt từng di tích, ngày 0 khách được đánh dấu | Must | BR-05 |
| FR-06 | Biểu đồ khám phá | Trung bình theo thứ, theo tháng; phân rã xu hướng–mùa vụ | Should | BR-05 |
| FR-07 | Dữ liệu mẫu | Nút nạp sẵn 4 di tích Huế; tải file mẫu trống | Should | BR-01 |

### M2. Tiền xử lý

| Mã | Yêu cầu | Quy tắc / chi tiết | Ưu tiên | BR |
| --- | --- | --- | --- | --- |
| FR-08 | Xử lý ngày thiếu | Nội suy tuyến tính / giá trị trước / 0 | Must | BR-02 |
| FR-09 | Xử lý ngày bất thường | Đánh dấu `closed=1` cho ngày 0 khách và ngày gián đoạn; mặc định không dùng làm mục tiêu huấn luyện. **Không dùng `closed` làm biến đầu vào của ngày cần dự báo** vì suy ra từ chính biến mục tiêu; chỉ lần đóng cửa có kế hoạch, biết trước mới vào mô hình qua FR-34 | Must | BR-02 |
| FR-10 | Ngoại lai | Phát hiện bằng IQR trên cửa sổ 28 ngày; giữ / cắt ngưỡng | Should | BR-02 |
| FR-11 | Biến đổi | log1p (mặc định bật); chuẩn hóa Min-Max hoặc Standard, fit chỉ trên train; tự đảo ngược khi xuất | Must | BR-02 |
| FR-12 | Đặc trưng trễ | Lag h … h+13, thêm 21 và 28 chỉ khi ≥ h; trung bình trượt 7 và 28 ngày (tính từ ngày t−h) | Must | BR-02 |
| FR-13 | Đặc trưng lịch | Thứ, tháng, cuối tuần, ngày lễ cố định (1/1, 30/4, 1/5, 2/9), Giỗ Tổ, cửa sổ ±5 ngày quanh Tết Nguyên đán | Must | BR-02 |
| FR-14 | Chia dữ liệu | Mặc định dùng cột `split` nếu có (975/208/210 ngày); nếu không, chia theo thời gian 70/15/15; test luôn sau cùng | Must | BR-03 |

**M2 bổ sung – Biến ngoài và phân rã (theo góp ý GVHD 01/12/2026)**

| Mã | Yêu cầu | Quy tắc / chi tiết | Ưu tiên | BR |
| --- | --- | --- | --- | --- |
| FR-33 | Biến thời tiết | Tự lấy thời tiết theo ngày của Huế (khoảng 16,46°B; 107,59°Đ) từ Open-Meteo Historical Weather API cho đúng khoảng ngày của dữ liệu, hoặc nhận file `weather.csv` người dùng tải lên; biến: lượng mưa, nhiệt độ TB/cao nhất, độ ẩm, gió; tùy chọn trễ 1 ngày | Should | BR-11 |
| FR-34 | Biến lịch mở rộng và sự kiện | Ngoài FR-13: nghỉ hè (tháng 6–8), kỳ nghỉ lễ dài ngày, ngày âm lịch (rằm, mùng 1); nhận file `events.csv` (Festival Huế, sự kiện lớn, đóng cửa do thiên tai) → biến 0/1 theo loại sự kiện và số ngày đến/sau sự kiện | Should | BR-11 |
| FR-35 | Phân rã dữ liệu | Phương pháp: STL/MSTL (chu kỳ 7 và 365) – Must; VMD, CEEMDAN – Should. Mỗi thành phần được dự báo riêng rồi cộng lại (hoặc dùng thành phần làm đặc trưng). **Bắt buộc phân rã theo cửa sổ trượt: tại mỗi ngày gốc t chỉ dùng dữ liệu ≤ t**, không phân rã cả chuỗi rồi mới chia | Should | BR-12 |

### M3. Cấu hình và huấn luyện

| Mã | Yêu cầu | Quy tắc / chi tiết | Ưu tiên | BR |
| --- | --- | --- | --- | --- |
| FR-15 | Chọn mô hình | Chọn nhiều mô hình từ danh mục 14 mô hình (bảng ngay dưới); Naive và Seasonal Naive-7 luôn được chạy kèm làm mốc; với h > 7, Seasonal Naive-7 dùng cùng thứ gần nhất đã biết (lag = bội số 7 nhỏ nhất ≥ h) | Must | BR-03 |
| FR-16 | Chọn horizon | 1, 7, 14, 30; cách dự báo trực tiếp (mỗi horizon một mô hình, đặc trưng lag ≥ h) | Must | BR-03 |
| FR-17 | Chế độ mô hình | Toàn cục (mặc định) hoặc cục bộ theo di tích | Should | BR-03 |
| FR-18 | Siêu tham số | Có giá trị mặc định; người dùng nâng cao sửa được | Should | BR-03 |
| FR-19 | Chạy và theo dõi | Thanh tiến độ từng mô hình; nút Hủy; lỗi một mô hình không dừng các mô hình khác | Must | BR-03 |
| FR-20 | Tái lập | Seed cố định (mặc định 42); học sâu chạy 3 seed lấy trung bình; lưu `run_config.json` | Must | BR-07 |
| FR-21 | Huấn luyện lại | Mặc định: chọn cấu hình trên validation, rồi huấn luyện lại trên train + validation trước khi chấm test; tùy chọn chỉ dùng train. Ngày mục tiêu cuối được học = ngày đầu tập chấm − h | Should | BR-03 |

**Danh mục mô hình (FR-15)**

| Nhóm | Mô hình | Điểm mạnh với dữ liệu Huế | Thư viện | Ưu tiên |
| --- | --- | --- | --- | --- |
| Mốc | Naive (ngày mai = hôm nay) | Mốc đơn giản nhất | tự viết | Must |
| Mốc | Seasonal Naive-7 (= cùng thứ tuần trước) | Bắt được chu kỳ tuần; mốc bắt buộc | tự viết | Must |
| Thống kê | Holt–Winters / ETS (mùa vụ 7 ngày) | San bằng mũ có xu hướng + mùa vụ, nhanh, dễ giải thích | statsmodels / statsforecast | Must |
| Thống kê | SARIMAX (chu kỳ 7 ngày + biến ngày lễ, đóng cửa) | Chuẩn Box–Jenkins, đưa được ngày lễ vào | statsmodels | Must |
| Thống kê | Hồi quy điều hòa động (ARIMA + số hạng Fourier) | Xử lý cùng lúc mùa vụ tuần và năm (365 ngày) mà SARIMA không làm được | statsmodels | Should |
| Thống kê | Theta | Đơn giản nhưng thắng nhiều cuộc thi dự báo | statsmodels / statsforecast | Should |
| Thống kê | MSTL + ARIMA/ETS (phân rã nhiều mùa vụ) | Tách xu hướng, mùa tuần, mùa năm rồi dự báo phần còn lại; phương pháp phân rã thắng trong nghiên cứu khách Cần Thơ | statsmodels / statsforecast | Should |
| Thống kê | TBATS | Thiết kế riêng cho chuỗi ngày có nhiều mùa vụ; chạy chậm | statsforecast / tbats | Could |
| Thống kê | Prophet | Xu hướng + mùa vụ + ngày lễ có sẵn, tham số dễ hiểu cho người không chuyên | prophet | Should |
| Học máy | Ridge | Mốc tuyến tính trên ma trận trễ | scikit-learn | Must |
| Học máy | Random Forest | Tốt nhất ở mốc 1 ngày trong nghiên cứu HOAHCE | scikit-learn | Must |
| Học máy | XGBoost hoặc LightGBM | Gradient boosting, nhanh, nhiều siêu tham số để tối ưu (bài báo) | xgboost / lightgbm | Must |
| Học sâu | LSTM | Kinh điển trong dự báo du lịch | PyTorch | Must |
| Học sâu | GRU (mô hình chung 4 di tích) | Tốt nhất trong nghiên cứu HOAHCE thứ nhất | PyTorch | Must |

Người dùng mới thấy sẵn một gói "đề xuất" 6 mô hình (Seasonal Naive-7, ETS, SARIMAX, Random Forest, XGBoost, GRU) để không phải chọn từ 14. Các mô hình thống kê chạy riêng từng di tích và học trực tiếp từ chuỗi, không dùng ma trận trễ của FR-12.

### M4. Đánh giá và xếp hạng

| Mã | Yêu cầu | Quy tắc / chi tiết | Ưu tiên | BR |
| --- | --- | --- | --- | --- |
| FR-22 | Tính chỉ số | MAE, RMSE, sMAPE, R², DA trên thang gốc (số khách), theo từng di tích và trung bình; MAPE chỉ tính trên ngày > 0; không tính ngày bất thường vào chỉ số validation. DA = tỉ lệ ngày dự báo đúng chiều tăng/giảm so với giá trị thực tại ngày gốc t | Must | BR-03 |
| FR-23 | Xếp hạng | Theo chỉ số người dùng chọn (mặc định sMAPE); đánh dấu mô hình tốt nhất | Must | BR-04 |
| FR-24 | Thời gian chạy | Ghi giây huấn luyện của từng mô hình | Should | BR-04 |
| FR-25 | Kiểm định | Diebold–Mariano giữa mô hình tốt nhất và từng mô hình còn lại | Could | BR-04 |

Công thức chỉ số chính (y = thực tế, ŷ = dự báo, n = số ngày test; số hạng sMAPE bằng 0 khi y = ŷ = 0):

```latex
\mathrm{MAE}=\frac{1}{n}\sum|y_t-\hat y_t| \qquad \mathrm{RMSE}=\sqrt{\frac{1}{n}\sum(y_t-\hat y_t)^2} \qquad \mathrm{sMAPE}=\frac{100\%}{n}\sum\frac{2|y_t-\hat y_t|}{|y_t|+|\hat y_t|}
```

### M5. Trực quan hóa và xuất

| Mã | Yêu cầu | Quy tắc / chi tiết | Ưu tiên | BR |
| --- | --- | --- | --- | --- |
| FR-26 | Dự báo vs thực tế | Biểu đồ đường trên tập test, bật/tắt từng mô hình và di tích | Must | BR-05 |
| FR-27 | So sánh sai số | Bảng chỉ số có sắp xếp + biểu đồ cột sai số theo mô hình | Must | BR-04, BR-05 |
| FR-28 | Dự báo tương lai | Mô hình tốt nhất huấn luyện lại trên toàn bộ dữ liệu, dự báo mọi ngày từ 1 đến N (N ≤ 30) sau ngày cuối, mỗi ngày một horizon; nếu dùng thời tiết thì chỉ dùng kịch bản (b) | Must | BR-06 |
| FR-29 | Xuất | `forecast.csv`, `metrics.csv`, `result.xlsx` (2 sheet), ảnh PNG, `run_config.json` | Must | BR-08 |

### M6. Tối ưu siêu tham số (giai đoạn 2)

| Mã | Yêu cầu | Quy tắc / chi tiết | Ưu tiên | BR |
| --- | --- | --- | --- | --- |
| FR-30 | Chạy tối ưu heuristic | Bắt buộc: GA, PSO; mốc so sánh: Random search, Optuna (TPE); tùy chọn: GWO. Cấu hình số vòng, kích thước quần thể, khoảng tìm kiếm; hàm mục tiêu = sMAPE trên validation, bỏ ngày bất thường; mọi thuật toán cùng ngân sách số lần đánh giá và chạy ít nhất 5 seed | Should | BR-09 |
| FR-31 | Kết quả tối ưu | Đường hội tụ theo vòng; bảng mặc định vs từng thuật toán (sai số test trung bình ± độ lệch chuẩn theo seed, thời gian chạy) | Should | BR-09 |

### M7. Giải thích mô hình (giai đoạn 2)

| Mã | Yêu cầu | Quy tắc / chi tiết | Ưu tiên | BR |
| --- | --- | --- | --- | --- |
| FR-32 | SHAP | Biểu đồ tóm tắt và waterfall cho 1 ngày, chỉ với Random Forest/XGBoost; mô hình khác hiện thông báo không hỗ trợ | Could | BR-10 |

### M8. Thí nghiệm theo bước

| Mã | Yêu cầu | Quy tắc / chi tiết | Ưu tiên | BR |
| --- | --- | --- | --- | --- |
| FR-36 | Chế độ thí nghiệm | Chọn cấu hình: B1 Nền / B2 + Biến ngoài / B3 + Phân rã / B4 + Tối ưu; mỗi cấu hình là một run riêng, cùng dữ liệu, cùng cách chia, cùng seed | Must | BR-13 |
| FR-37 | So sánh với nền | Bảng mức thay đổi sai số (%) của mỗi bước so với B1 theo mô hình × di tích × horizon; kiểm định Diebold–Mariano; xuất `ablation.csv` | Must | BR-11, BR-12, BR-13 |

## 5. Yêu cầu dữ liệu

Hệ thống nhận đúng định dạng của 4 file dữ liệu đã làm sạch (mỗi file 1.393 dòng, 01/11/2022–24/08/2026); file khác chỉ cần có 3 cột bắt buộc.

**Từ điển dữ liệu đầu vào**

| Cột | Kiểu | Bắt buộc | Ý nghĩa | Ví dụ |
| --- | --- | --- | --- | --- |
| `date` | Ngày YYYY-MM-DD | Có | Ngày quan sát | 2026-08-24 |
| `destination` | Văn bản | Có nếu nhiều di tích | Tên di tích | Đại Nội |
| `destination_id` | Số nguyên | Không | Mã di tích (5 Đại Nội, 6 Tự Đức, 7 Minh Mạng, 8 Khải Định) | 5 |
| `visitors` | Số nguyên ≥ 0 | Có | Biến mục tiêu: tổng lượt khách | 3196 |
| `domestic_visitors`, `international_visitors` | Số nguyên ≥ 0 | Không | Khách nội địa / quốc tế; tổng phải bằng `visitors` | 1521 / 1675 |
| `log1p_visitors` | Số thực | Không | log(1 + visitors); hệ thống tự tính nếu thiếu | 8.07 |
| `split` | train / validation / test | Không | Chia sẵn; nếu có thì ưu tiên dùng | test |
| `is_zero_day` | True/False | Không | Ngày 0 khách | False |
| `data_quality_flag` | Văn bản | Không | Trạng thái chất lượng (hiện toàn bộ là `observed_complete`) | observed\_complete |

**Dữ liệu biến ngoài (FR-33, FR-34)**

| File | Cột | Nguồn | Ghi chú |
| --- | --- | --- | --- |
| `weather.csv` | date, precipitation\_sum (mm), temperature\_2m\_mean, temperature\_2m\_max (°C), relative\_humidity\_2m\_mean (%), wind\_speed\_10m\_max (km/h) | Open-Meteo Historical Weather API, tọa độ TP Huế | Một dòng mỗi ngày, dùng chung cho 4 di tích |
| `events.csv` | date\_start, date\_end, event\_type (festival / closure / disruption / holiday / other), planned (0/1: có biết trước không), name, destination (bỏ trống = tất cả), source | Tự tổng hợp từ thông báo chính thức, báo chí | Mỗi dòng ghi nguồn; ví dụ đóng cửa 28–30/10/2025 |

**Quy tắc chống rò rỉ cho biến ngoài và phân rã:** biến lịch và sự kiện đã lên kế hoạch được dùng cho ngày tương lai; thời tiết báo cáo 2 kịch bản — (a) thời tiết quan sát của ngày dự báo (cận trên), (b) chỉ thời tiết đến ngày t; đóng cửa, gián đoạn không biết trước (planned=0) không được làm biến của ngày tương lai; phân rã chỉ trên dữ liệu ≤ t.

**Quy tắc xử lý đặc thù của bộ dữ liệu Huế**

| Tình huống trong dữ liệu | Quy tắc |
| --- | --- |
| 28–30/10/2025: cả 4 di tích 0 khách; 15/11/2023: Đại Nội và Minh Mạng; 27/10 và 03/11/2025: Minh Mạng | Coi là ngày đóng cửa: `closed=1` (FR-09); không tính MAPE ngày đó |
| Ngày gián đoạn: rất ít khách nhưng khác 0 (ví dụ 03/11/2025 Đại Nội 90; 31/10/2025 Minh Mạng 17; 27/10/2024 Minh Mạng 18) | Đánh dấu như ngày đóng cửa (FR-09); nguyên nhân cần xác minh và ghi vào `events.csv` |
| 0 khách ở đầu chuỗi 11/2022: Minh Mạng ngày 01–09, Khải Định 01–08, Tự Đức 01–02 | Bỏ 01–09/11/2022 ở cả 4 di tích khi huấn luyện (train còn 966 ngày) |
| Tên trong file là "Lăng vua Tự Đức"… | Hiển thị tên ngắn theo `destination_id` |
| Chia sẵn 975 / 208 / 210 ngày (test từ 27/01/2026) | Dùng nguyên để so sánh được với các nghiên cứu HOAHCE |
| Trung bình tập test cao hơn train 33–58%, phần lớn do test chỉ gồm 27/01–24/08 (không có mùa mưa); so cùng kỳ 2025 chỉ từ −12% đến +5% | Cảnh báo xu hướng dựa trên so sánh cùng kỳ, không so trung bình hai tập |

**Dữ liệu đầu ra**

| File | Cột |
| --- | --- |
| `forecast.csv` | date, destination, model, horizon, actual, predicted |
| `metrics.csv` | destination, model, horizon, MAE, RMSE, sMAPE, R2, DA, train\_time\_s |
| `run_config.json` | thời điểm chạy, file đầu vào, các bước tiền xử lý, cách chia, mô hình, siêu tham số, seed |
| `result.xlsx` | sheet Dự báo, sheet Chỉ số |

## 6. Yêu cầu giao diện

Frontend React gồm 6 trang theo thứ tự luồng làm việc, có thanh bước ở đầu trang; bước sau chỉ mở khi bước trước xong. Mỗi trang gọi các API ở mục 3.

| Màn hình | Thành phần chính | FR |
| --- | --- | --- |
| SC-01 Dữ liệu | Ô kéo-thả file, nút "Dùng dữ liệu mẫu Huế", chọn cột, bảng 20 dòng, thẻ thống kê, danh sách lỗi/cảnh báo, biểu đồ chuỗi gốc | FR-01…FR-07 |
| SC-02 Tiền xử lý | Các ô tick và danh sách chọn cho từng bước, xem trước dữ liệu sau xử lý, thanh hiển thị mốc ngày train/val/test | FR-08…FR-14 |
| SC-03 Mô hình | Danh sách mô hình có ô tick + tooltip giải thích, chọn horizon, global/local, phần "Nâng cao" thu gọn để sửa siêu tham số, nút Chạy, thanh tiến độ, nút Hủy | FR-15…FR-21 |
| SC-04 Kết quả | Bảng chỉ số (mô hình tốt nhất tô nổi), biểu đồ dự báo vs thực tế, biểu đồ cột sai số, chọn di tích, phần dự báo N ngày tới, nút Xuất | FR-22…FR-29 |
| SC-05 Tối ưu (GD2) | Chọn mô hình và thuật toán, số vòng, quần thể, khoảng tìm kiếm; đường hội tụ; bảng trước/sau | FR-30, FR-31 |
| SC-06 Giải thích (GD2) | Biểu đồ SHAP tóm tắt; chọn một ngày để xem waterfall | FR-32 |

**Quy tắc giao diện chung:** tiếng Việt; số có dấu chấm nghìn (3.196); mỗi chỉ số và mô hình có tooltip; thông báo lỗi nói rõ cách sửa; mọi biểu đồ tải được thành PNG.

## 7. Yêu cầu phi chức năng

| Mã | Nhóm | Yêu cầu | Ngưỡng |
| --- | --- | --- | --- |
| NFR-01 | Hiệu năng | Tải và kiểm tra 4 file mẫu (5.572 dòng) | ≤ 3 giây |
| NFR-02 | Hiệu năng | Chạy 5 mô hình không phải học sâu cho 4 di tích, 1 horizon (job nền) | ≤ 90 giây trên CPU |
| NFR-03 | Hiệu năng | LSTM/GRU chế độ "chạy nhanh" | ≤ 3 phút/mô hình trên CPU |
| NFR-04 | Phản hồi | API không phải huấn luyện trả lời nhanh; giao diện không bị treo khi job đang chạy; tiến độ cập nhật đều | ≤ 500 ms; cập nhật ≤ 2 giây/lần |
| NFR-05 | Tái lập | Cùng dữ liệu + cấu hình + seed → cùng kết quả | Sai khác 0 với mô hình không phải học sâu |
| NFR-06 | Đúng phương pháp | Không rò rỉ dữ liệu: mọi biến đổi fit trên tập huấn luyện; đặc trưng ngày t chỉ dùng dữ liệu ≤ t−h; chỉ số tính trên thang số khách gốc | Có unit test |
| NFR-07 | Dễ dùng | Người mới hoàn thành luồng SC-01 → SC-04 không cần hướng dẫn | ≥ 4/5 người thử, ≤ 15 phút |
| NFR-08 | Bảo trì | Thêm mô hình mới chỉ cần một lớp theo giao diện chung; frontend không phải sửa nếu API không đổi | Không sửa code frontend |
| NFR-09 | Bảo trì | Một repo GitHub (thư mục backend/, frontend/), README, test tự động, docker-compose dựng cả hệ thống bằng một lệnh | Cài lại được trong ≤ 10 phút |
| NFR-10 | Bảo mật | Giới hạn dung lượng tải lên; CORS chỉ cho phép domain frontend; kiểm tra đầu vào bằng pydantic; dữ liệu tự xóa sau 7 ngày | Có test cho từng điểm |
| NFR-11 | Tương thích | Chrome, Edge, Firefox bản hiện hành; màn hình ≥ 1280 px | Kiểm thử thủ công |
| NFR-12 | Tin cậy | Lỗi một mô hình hoặc một job không làm sập backend; job lỗi báo rõ nguyên nhân | 0 lần sập trong bộ test |

## 8. Ma trận truy vết và tiêu chí nghiệm thu

Mọi yêu cầu nghiệp vụ trong BRD đều có ít nhất một yêu cầu chức năng và một ca nghiệm thu.

| BR | Yêu cầu chức năng | Ca nghiệm thu |
| --- | --- | --- |
| BR-01 Tự đưa dữ liệu vào | FR-01, FR-02, FR-03, FR-04, FR-07 | AT-01, AT-02 |
| BR-02 Làm sạch, chuẩn bị | FR-08 … FR-13 | AT-03 |
| BR-03 Chạy nhiều mô hình công bằng | FR-14 … FR-19, FR-21, FR-22 | AT-04 |
| BR-04 Chỉ ra mô hình tốt nhất | FR-23, FR-24, FR-25, FR-27 | AT-04 |
| BR-05 Biểu đồ dễ hiểu | FR-05, FR-06, FR-26, FR-27 | AT-05 |
| BR-06 Dự báo ngày tới | FR-28 | AT-05 |
| BR-07 Tái lập | FR-20 | AT-06 |
| BR-08 Xuất kết quả | FR-29 | AT-07 |
| BR-09 Tối ưu heuristic | FR-30, FR-31 | AT-08 |
| BR-10 Giải thích | FR-32 | AT-09 |
| BR-11 Biến ngoài | FR-33, FR-34, FR-37 | AT-10 |
| BR-12 Phân rã dữ liệu | FR-35, FR-37 | AT-11 |
| BR-13 Thí nghiệm theo bước | FR-36, FR-37 | AT-12 |

**Ca nghiệm thu (dùng dữ liệu mẫu 4 di tích Huế)**

- [ ] **AT-01** Tải 4 file mẫu → hệ thống nhận đúng 4 di tích, mỗi di tích 1.393 ngày, 0 lỗi, báo số ngày 0 khách: Đại Nội 4, Tự Đức 5, Khải Định 11, Minh Mạng 15.
- [ ] **AT-02** Tải file có 2 dòng trùng ngày → báo lỗi nêu đúng 2 ngày đó, không cho sang bước tiền xử lý.
- [ ] **AT-03** Bật đánh dấu đóng cửa → ngày 28–30/10/2025 có `closed=1` ở cả 4 di tích; scaler chỉ fit trên các ngày ≤ mốc cuối huấn luyện (kiểm tra tự động).
- [ ] **AT-04** Chọn 5 mô hình, horizon 1 → bảng có đủ 5 × 4 di tích chỉ số; mô hình đứng đầu được tô nổi; Naive và Seasonal Naive-7 luôn có mặt làm mốc.
- [ ] **AT-05** Biểu đồ dự báo vs thực tế hiển thị 210 ngày test; dự báo 7 ngày tới bắt đầu từ 25/08/2026.
- [ ] **AT-06** Chạy lại cùng cấu hình 2 lần → chỉ số của Ridge, Random Forest, XGBoost giống hệt.
- [ ] **AT-07** Xuất → có đủ 5 loại file; mở `result.xlsx` thấy 2 sheet; số trong file khớp bảng trên màn hình.
- [ ] **AT-08** (GD2) Chạy PSO cho XGBoost với cùng số lần đánh giá như Optuna → có đường hội tụ và bảng 3 dòng mặc định / Optuna / PSO.
- [ ] **AT-09** (GD2) Mô hình tốt nhất là RF → có biểu đồ SHAP; là GRU → hiện thông báo không hỗ trợ.

* [ ] **AT-10** Lấy thời tiết cho dữ liệu mẫu → khớp đủ 1.393 ngày; tải `events.csv` có sự kiện đóng cửa 28–30/10/2025 → biến sự kiện = 1 đúng 3 ngày đó.
* [ ] **AT-11** Bật phân rã MSTL → kiểm tra tự động: thành phần tại ngày gốc t không đổi khi sửa dữ liệu sau ngày t (chứng minh không rò rỉ).
* [ ] **AT-12** Chạy B1 và B2 cho Random Forest, horizon 1 → có bảng thay đổi sai số (%) theo 4 di tích và p-value Diebold–Mariano.

## 9. Thiết kế thí nghiệm (cho khóa luận và bài báo)

Theo góp ý của thầy Trần Thái Hòa (01/12/2026): làm thí nghiệm nền trước, sau đó mở rộng dần; mỗi bước chỉ thêm một thành phần và so với bước nền.

**Giao thức chung (giữ nguyên ở mọi bước)**

- Dữ liệu: 4 di tích, chia sẵn 975 / 208 / 210 ngày (cột `split`); bỏ 01–09/11/2022 nên train dùng 966 ngày.
- Chấm validation: học trên train. Chấm test: cấu hình đã chọn trên validation, học lại trên train + validation.
- Chống rò rỉ: với horizon h, ngày mục tiêu cuối được học = ngày đầu tập chấm − h; tham số giữ cố định khi chạy qua tập chấm, trạng thái cập nhật tới ngày gốc t.
- Horizon: 1, 7, 14, 30 ngày, dự báo trực tiếp.
- Chỉ số: MAE, RMSE, sMAPE, R², DA trên thang số khách gốc; sMAPE là chỉ số xếp hạng chính.
- Seed: mô hình không phải học sâu seed 42; học sâu 3 seed (42, 43, 44) lấy trung bình.
- Kiểm tra độ ổn định: thêm đánh giá rolling-origin trên tập test.
- Kết quả mỗi bước lưu vào `results/B{n}_metrics.csv`; bước sau luôn so với `results/B1_metrics.csv`.

| Bước | Thêm gì | Mô hình chạy | Sản phẩm | Dùng cho |
| --- | --- | --- | --- | --- |
| B1 Nền | Số khách quá khứ + lịch cơ bản (FR-12, FR-13) | Naive, Seasonal Naive-7, ETS, SARIMAX, Ridge, Random Forest, XGBoost, GRU (mở rộng dần đủ 14 mô hình) | Bảng nền 8 mô hình × 4 di tích × 4 horizon | Khóa luận + bài báo |
| B2 + Biến ngoài | Thời tiết, lịch mở rộng, sự kiện (FR-33, FR-34) | Các mô hình nhận được biến ngoài: SARIMAX, RF, XGBoost, GRU | Mức giảm sai số so với B1, từng nhóm biến | Khóa luận + bài báo |
| B3 + Phân rã | STL/MSTL, VMD, CEEMDAN theo cửa sổ trượt (FR-35) | 2–3 mô hình tốt nhất của B2 | So sánh các cách phân rã với B2 | Bài báo |
| B4 + Tối ưu | GA, PSO (GWO) vs Optuna, Random search, cùng ngân sách (FR-30) | XGBoost/LightGBM và GRU của cấu hình tốt nhất B3 | Sai số ± độ lệch theo seed, đường hội tụ, thời gian | Bài báo |

Thí nghiệm B1–B4 viết trước dưới dạng script/notebook trong `backend/experiments/` dùng chung module của `backend/core/`; web chỉ bọc lại khi giao thức đã ổn định.
