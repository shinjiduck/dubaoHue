# Dữ liệu lưu trữ (không thuộc cơ sở dữ liệu chính)

Theo góp ý của GVHD (11/12/2026): dữ liệu không đưa vào mô hình thì bỏ khỏi cơ sở dữ liệu. Các file dưới đây được
**tạm chuyển ra** khỏi `data/` và `events.csv`, giữ lại để chạy lại thí nghiệm B1/B2 cũ (bộ mô hình cũ) và các test
chống rò rỉ liên quan. Bộ mô hình mới (`notebooks/sota_baseline_colab.ipynb`, Thực nghiệm 1/2) không đọc thư mục này.

- `weather_hue_daily.csv`: thời tiết Huế theo ngày (Open-Meteo, ERA5), trước đây ở `data/`. B2 cho thấy thời tiết
  tại ngày gốc gây nhiễu ở mọi mô hình, và thời tiết thật của ngày cần dự báo không biết trước được.
- `events_khong_dung.csv`: 14 sự kiện **không biết trước** tách ra từ `events.csv` – 10 `weather_disruption`,
  3 `closure`, 1 `post_disaster`. Không dùng được làm biến cho ngày tương lai. Ngày đóng cửa vẫn được nhận ra từ
  chính số vé (0 hoặc < 15% trung vị 28 ngày trước) nên không cần các dòng này.

Muốn đưa trở lại: chuyển `weather_hue_daily.csv` về `data/`, nối các dòng của `events_khong_dung.csv` vào cuối `events.csv`.
