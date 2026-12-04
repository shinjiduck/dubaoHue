# BRD – Web dự báo lượng khách di tích Huế

Nov 30, 2026 · @ShinjiDuck

## 1. Tóm tắt điều hành

Dự án xây một web giúp nhà nghiên cứu và cán bộ quản lý di tích Huế dự báo lượng khách theo ngày cho 4 di tích (Đại Nội, lăng Tự Đức, lăng Minh Mạng, lăng Khải Định), so sánh nhiều mô hình và chọn mô hình tốt nhất mà không cần viết code.

| Mục | Nội dung |
| --- | --- |
| Vấn đề | Lượng khách dao động mạnh theo mùa và dịp lễ; việc dự báo hiện nằm trong notebook nghiên cứu, người không biết lập trình không dùng được |
| Giải pháp | Web: tải dữ liệu → tiền xử lý → chạy nhiều mô hình → xếp hạng → trực quan hóa → xuất kết quả |
| Giá trị | Bố trí nhân sự, vé, an ninh theo ngày; công cụ thử nghiệm mô hình nhanh cho nghiên cứu |
| Giai đoạn 1 (MVP) | So sánh 14 mô hình (7 mô hình thống kê), mốc dự báo 1–30 ngày, biểu đồ, xuất file |
| Giai đoạn 2 | Tối ưu siêu tham số (Optuna, PSO, GA, GWO), giải thích mô hình bằng SHAP |
| Tài liệu liên quan | SRS (yêu cầu chi tiết), Đề cương cơ bản, Tổng quan tài liệu |

Tài liệu này thay cho phần yêu cầu nghiệp vụ trong bản "Tài liệu yêu cầu" trước đó.

**Định hướng nghiên cứu theo góp ý của giảng viên hướng dẫn (thầy Trần Thái Hòa, 01/12/2026):** làm thí nghiệm nền trước, sau đó mở rộng dần; mỗi bước được so với kết quả nền.

1. **Nền:** chỉ dùng số khách quá khứ + biến lịch cơ bản.
2. **+ Biến ngoài:** thời tiết, lịch mở rộng, sự kiện.
3. **+ Phân rã dữ liệu:** STL/MSTL, VMD, CEEMDAN.
4. **+ Tối ưu heuristic:** GA, PSO (GWO nếu kịp), so với Optuna.

Khóa luận tập trung vào hệ thống web và bước 1–2; bài báo tập trung vào đóng góp của bước 2–4 so với nền.

## 2. Bối cảnh và vấn đề nghiệp vụ

Dữ liệu 1.393 ngày (01/11/2022–24/08/2026) của 4 di tích cho thấy lượng khách biến động lớn và có quy luật, nên dự báo tốt sẽ giúp quản lý vận hành.

| Di tích | Khách trung bình/ngày | Ngày đông nhất | Tỉ lệ khách quốc tế |
| --- | --- | --- | --- |
| Đại Nội | \~3.900 | 12.844 (01/05/2025) | 44,6% |
| Lăng Khải Định | \~1.500 | 5.289 (01/05/2026) | 48,3% |
| Lăng Tự Đức | \~1.100 | 5.422 (01/05/2025) | 45,3% |
| Lăng Minh Mạng | \~560 | 2.938 (01/05/2026) | 45,8% |

**Các vấn đề nghiệp vụ**

- **Biến động mùa vụ lớn:** tháng 7, tháng 2–4 và tháng 6 (rõ ở Đại Nội, Khải Định) cao điểm; tháng 9–12 (mùa mưa) chỉ còn khoảng một nửa. Thứ Bảy đông nhất tuần.
- **Đỉnh lễ đột biến:** dịp 30/4–1/5 Đại Nội gấp khoảng 3 lần ngày thường — dễ quá tải nếu không chuẩn bị trước.
- **Tăng trưởng nhanh:** trung bình mỗi ngày năm 2025 cao hơn 2023 từ 6% (Khải Định) đến 70% (Tự Đức), Đại Nội tăng 35%; kinh nghiệm năm trước không còn đủ để ước lượng. Riêng 2026 đà tăng chững lại: so cùng kỳ 27/01–24/08 với 2025, Đại Nội −4%, Tự Đức −12%, Khải Định +1%, Minh Mạng +5%.
- **Ngày đóng cửa, gián đoạn bất thường:** 28–30/10/2025 cả 4 di tích bằng 0 khách; một số ngày khác vẫn có khách nhưng rất ít (ví dụ 03/11/2025 Đại Nội 90 khách); các sự kiện này cần được ghi nhận để không làm lệch dự báo.
- **Công cụ hiện có khó dùng:** hai nghiên cứu trên cùng dữ liệu (repo HOAHCE) chỉ là notebook Python, chạy một lần, cần GPU cho mô hình lớn.

Nguồn số liệu: 4 file dữ liệu đã làm sạch (`hue_*_daily_visitors_clean.csv`), gốc từ Trung tâm Bảo tồn Di tích Cố đô Huế.

## 3. Mục tiêu nghiệp vụ và chỉ số thành công

| Mã | Mục tiêu | Chỉ số thành công | Mục tiêu con số |
| --- | --- | --- | --- |
| BO-01 | Cung cấp dự báo lượng khách theo ngày đủ tin cậy để lập kế hoạch vận hành | Sai số sMAPE của mô hình tốt nhất trên tập test, mốc 1 ngày | ≤ 15% và thấp hơn mốc tốt hơn trong hai mốc Naive, Seasonal Naive-7; tỉ lệ giảm theo từng di tích chốt sau B1 (cần thống nhất với GVHD) |
| BO-02 | Giúp cán bộ chuẩn bị trước cho tuần tới | Có dự báo mốc 7 ngày kèm biểu đồ | Xem được trong ≤ 3 thao tác |
| BO-03 | Cho người không biết lập trình tự thử nghiệm mô hình | Tỉ lệ người thử hoàn thành luồng tải dữ liệu → xuất kết quả không cần hướng dẫn | ≥ 4/5 người, trong ≤ 15 phút |
| BO-04 | So sánh công bằng, tái lập được, đủ chuẩn để dùng trong báo cáo khoa học | Chạy lại cùng cấu hình cho cùng kết quả | 100% với mô hình không phải học sâu |
| BO-05 | Nâng độ chính xác bằng tối ưu heuristic và giải thích được dự báo | RMSE sau tối ưu GA/PSO so với cấu hình mặc định và Optuna; có biểu đồ SHAP | Giảm RMSE; con số cụ thể chốt sau thí nghiệm nền |
| BO-06 | Đo được đóng góp của biến ngoài và phân rã dữ liệu (nội dung bài báo) | Mức giảm sai số của từng bước so với nền, có kiểm định Diebold–Mariano | Báo cáo đủ 4 bước × 4 di tích × 4 mốc |

Các con số mục tiêu là đề xuất ban đầu, cần thống nhất với giảng viên.

## 4. Phạm vi dự án

| Trong phạm vi | Ngoài phạm vi |
| --- | --- |
| Dữ liệu khách theo ngày dạng CSV/Excel, một hoặc nhiều địa điểm | Kết nối trực tiếp hệ thống bán vé, dữ liệu thời gian thực |
| Tiền xử lý: ngày thiếu, ngày đóng cửa, log1p, chuẩn hóa, đặc trưng trễ và lịch | Google Trends, dữ liệu mạng xã hội (hướng phát triển sau) |
| Biến ngoài: thời tiết theo ngày (Open-Meteo), lịch mở rộng, sự kiện (Festival Huế, ngày đóng cửa) | Dự báo thời tiết tương lai làm đầu vào thời gian thực |
| Phân rã dữ liệu: STL/MSTL, VMD, CEEMDAN (theo cửa sổ trượt) |  |
| 14 mô hình: mốc (Naive, Seasonal Naive-7); thống kê (ETS/Holt–Winters, SARIMAX, ARIMA + Fourier, Theta, MSTL, TBATS, Prophet); học máy (Ridge, Random Forest, XGBoost/LightGBM); học sâu (LSTM, GRU) | TFT, Transformer (cần GPU) |
| Dự báo điểm mốc 1, 7, 14, 30 ngày; xếp hạng; biểu đồ; xuất CSV/Excel/PNG | Khoảng tin cậy cho mọi mô hình |
| Tối ưu heuristic (GA, PSO, GWO) so với Optuna; SHAP; báo cáo PDF | Tài khoản, phân quyền, nhiều người dùng cùng lúc |
| Triển khai bản demo công khai | Ứng dụng di động, bảo trì sau bàn giao |

## 5. Các bên liên quan

| Bên liên quan | Vai trò trong dự án | Lợi ích mong đợi | Mức ảnh hưởng |
| --- | --- | --- | --- |
| Giảng viên hướng dẫn | Phê duyệt phạm vi, nghiệm thu | Sản phẩm đúng phương pháp, có thể công bố | Cao |
| Sinh viên thực hiện (BA + phát triển) | Phân tích, thiết kế, lập trình, kiểm thử | Sản phẩm khóa luận/nghiên cứu | Cao |
| Nhà phân tích, nghiên cứu viên | Người dùng chính | So sánh mô hình nhanh, xuất số liệu viết báo | Trung bình |
| Cán bộ Trung tâm Bảo tồn Di tích Cố đô Huế | Người dùng xem kết quả, nguồn dữ liệu | Biết trước ngày đông/vắng để bố trí nhân sự, vé, an ninh | Trung bình |
| Nhóm tác giả repo HOAHCE | Nguồn dữ liệu và phương pháp tham chiếu | Được trích dẫn đúng | Thấp |

Việc Trung tâm Bảo tồn có thực sự dùng sản phẩm hay không chưa được xác nhận; hiện đây là người dùng giả định.

## 6. Quy trình hiện tại và quy trình mục tiêu

&#91;embedded content: quy trình trước và sau · 4 bước → 5 bước tự phục vụ\]

Quy trình hiện tại là giả định dựa trên cách hai nghiên cứu HOAHCE được thực hiện; cần xác nhận với Trung tâm Bảo tồn nếu họ là người dùng thật. Điểm thay đổi chính: bước viết code thủ công được thay bằng các lựa chọn trên giao diện, và kết quả có thể chạy lại khi có dữ liệu mới.

## 7. Yêu cầu nghiệp vụ

Ưu tiên theo MoSCoW: Must = bắt buộc cho MVP, Should = nên có, Could = giai đoạn 2. Mỗi BR được chi tiết hóa thành yêu cầu chức năng trong SRS.

| Mã | Yêu cầu nghiệp vụ | Phục vụ mục tiêu | Ưu tiên |
| --- | --- | --- | --- |
| BR-01 | Người dùng tự đưa dữ liệu khách theo ngày của mình vào hệ thống và được báo lỗi rõ ràng nếu dữ liệu sai | BO-03 | Must |
| BR-02 | Hệ thống làm sạch và chuẩn bị dữ liệu theo lựa chọn của người dùng, xử lý được ngày đóng cửa và ngày lễ | BO-01 | Must |
| BR-03 | Chạy nhiều mô hình dự báo cùng lúc trên cùng dữ liệu và cùng cách chia, để so sánh công bằng | BO-01, BO-04 | Must |
| BR-04 | Chỉ ra mô hình tốt nhất theo chỉ số người dùng chọn | BO-01 | Must |
| BR-05 | Trình bày kết quả bằng biểu đồ dễ hiểu cho người quản lý | BO-02 | Must |
| BR-06 | Dự báo các ngày sắp tới (1–30 ngày) bằng mô hình tốt nhất | BO-02 | Must |
| BR-07 | Kết quả tái lập được và lưu lại cấu hình mỗi lần chạy | BO-04 | Must |
| BR-08 | Xuất dự báo và bảng so sánh để đưa vào báo cáo | BO-03, BO-04 | Should |
| BR-09 | Tự tìm siêu tham số tốt hơn bằng thuật toán heuristic (GA, PSO) và so với cách thông thường | BO-05 | Should |
| BR-10 | Giải thích yếu tố nào ảnh hưởng đến dự báo | BO-05 | Could |
| BR-11 | Đưa biến ngoài (thời tiết, lịch, sự kiện) vào mô hình và đo mức cải thiện | BO-06 | Should |
| BR-12 | Phân rã chuỗi thành các thành phần trước khi dự báo và đo mức cải thiện | BO-06 | Should |
| BR-13 | Chạy thí nghiệm theo từng bước (nền → + biến ngoài → + phân rã → + tối ưu) và so sánh với nền | BO-04, BO-06 | Must |

## 8. Giả định, ràng buộc, rủi ro và phê duyệt

**Giả định**

- Dữ liệu 4 di tích được phép dùng khi ghi nguồn Trung tâm Bảo tồn Di tích Cố đô Huế.
- Các ngày 0 khách là ngày đóng cửa hoặc chưa ghi nhận, không phải lỗi nhập liệu (cần xác minh).
- Người dùng có máy tính và trình duyệt; không cần GPU.

**Ràng buộc**

- Nhóm thực hiện 1–2 người, bán thời gian; không có ngân sách hạ tầng trả phí.
- Phải xong trước mốc nộp/bảo vệ do giảng viên đặt (chưa chốt).

**Rủi ro**

| Rủi ro | Ảnh hưởng | Cách giảm thiểu |
| --- | --- | --- |
| Đà tăng thay đổi (tăng mạnh 2023–2025, chững lại năm 2026) khiến mô hình dự báo lệch: ngoại suy đà tăng có thể cao hơn thực tế, học từ dữ liệu cũ có thể thấp hơn | Cao | Huấn luyện lại trên train + validation trước khi chấm test; so cùng kỳ thay vì so trung bình các tập; đánh giá nhiều mốc thời gian |
| Phân rã cả chuỗi trước khi chia làm rò rỉ dữ liệu tương lai, kết quả đẹp giả | Cao | Phân rã theo cửa sổ trượt, chỉ dùng dữ liệu đến ngày t; ghi rõ trong bài báo |
| Thời tiết tương lai chưa biết khi dự báo thật | Trung bình | Báo cáo hai kịch bản: thời tiết quan sát (cận trên) và chỉ dùng thời tiết đến ngày t |
| Thiếu dữ liệu sự kiện đầy đủ (Festival, lũ, đóng cửa) | Trung bình | Tự tổng hợp từ tin tức chính thức, ghi nguồn từng dòng; hỏi Trung tâm Bảo tồn nếu được |
| Ngày đóng cửa làm lệch mô hình và làm hỏng MAPE | Trung bình | Đánh dấu sự kiện; dùng sMAPE/MAE làm chỉ số chính |
| Mô hình học sâu và tối ưu heuristic chạy lâu | Trung bình | Chế độ "chạy nhanh"; huấn luyện chạy nền qua hàng đợi; chạy thí nghiệm bài báo trên Colab/GPU |
| Phạm vi phình to | Trung bình | Làm đúng thứ tự 4 bước, xong nền mới mở rộng; kiến trúc tách backend/frontend: làm lõi và API trước, frontend dùng thư viện giao diện có sẵn |
| Không có người dùng thật để kiểm thử | Thấp | Mời 5 bạn cùng lớp làm người dùng thử |

**Phê duyệt**

| Vai trò | Họ tên | Ngày | Ý kiến |
| --- | --- | --- | --- |
| Người lập | Nguyễn Hoàng Thảo |  |  |
| Giảng viên hướng dẫn |  |  |  |
