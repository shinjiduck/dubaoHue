# Chạy thí nghiệm 3 bước cho GRU, LSTM (máy PC)

Mục đích: tách phần đóng góp của từng bước, mỗi lần chỉ đổi một thứ.

| Bước | Cấu hình | Tham số | Kết quả |
|---|---|---|---|
| S0 Baseline | `goc`: chỉ chuỗi lượt khách | mặc định | **cần chạy** |
| S1 + Calendar | `lich`: thêm biến lịch | mặc định | **cần chạy** |
| S2 + Events | `lich+sukien` | mặc định | đã có (`results/{gru,lstm}_eval`) |
| S3 + PSO | `lich+sukien` | PSO | đã có |

## Cách chạy
1. Tại `C:\Users\Admin\Documents\KhoaLuan\dubaoHue`: `git pull`
2. Bấm đúp `results\ba_buoc\chay_tat_ca.cmd`: mở 2 cửa sổ (GRU, LSTM), mỗi cửa sổ 16 luồng, ước khoảng 3 giờ.
3. Bị tắt máy giữa chừng: bấm đúp lại, phần đã xong được bỏ qua.
4. Xong khi 2 cửa sổ hiện `LAN_GRU_XONG` và `LAN_LSTM_XONG`, không có dòng `LOI`. Có `LOI` thì mở file log được ghi ở dòng đó.
5. Tổng hợp (Python nào có pandas, numpy, scipy, openpyxl đều được):
   ```
   set PYTHONUTF8=1
   C:\Users\Admin\venvs\sota\Scripts\python.exe tools\ba_buoc.py
   ```
   Ra `results/ba_buoc/three_steps_EN.xlsx`. Dòng `ĐỐI CHỨNG LSTM` phải lệch gần 0% so với lần chạy cũ; nếu lệch nhiều
   thì môi trường đã đổi, chưa được so S0/S1 với S2/S3.
6. Đưa kết quả về: `git add results/ba_buoc`, commit, `git push`.

Không chọn hay sửa tham số theo kết quả test. Nếu máy khác đường dẫn: đặt biến `ROOT` và `PY` trước khi chạy `lan.cmd`.
