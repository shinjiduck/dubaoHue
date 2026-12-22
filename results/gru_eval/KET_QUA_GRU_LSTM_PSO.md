# Tối ưu siêu tham số bằng PSO cho GRU và LSTM (22/12/2026)

Theo góp ý của GVHD: chạy PSO lần lượt với GRU và LSTM, rồi đánh giá xem tối ưu bằng PSO có tốt hơn không và tốt hơn với mô hình nào.

## Thiết lập

- **Dữ liệu và biến:** 4 di tích, biến ngoại sinh `lich+sukien`, giao thức rolling-origin, dự báo 30 bước một lần. Mô hình học tới ngày đầu tập chấm − 30 và có kiểm tra rò rỉ; tất cả các lần chạy đều OK.
- **PSO:**
  - Hệ số co Clerc–Kennedy, bầy 10 hạt, 60 lần học, hạt đầu tiên là cấu hình mặc định, seed 42.
  - Không gian tìm kiếm v2, có 12 tham số.
  - Điểm cần tối ưu là sMAPE trung bình của 4 fold thời gian (mở rộng dần, đều học từ 10/11/2022):

    | Fold | Giai đoạn chấm |
    |---|---|
    | Tết 2025 | 11/2024–02/2025 |
    | 30/4–đầu hè | 03–06/2025 |
    | Hè | 07–09/2025 |
    | Lũ–đông | 10/2025–01/2026 |

  - Tập test không được dùng khi tối ưu.
- **Chấm test:** 27/01–24/08/2026, học lại trên train + validation, trung bình 5 seed (42–46). Chân trời h = trung bình sai số các ngày 1…h. Ngày bất thường bị loại khỏi chỉ số.
- **Kiểm định Diebold–Mariano:** dùng tổn thất cửa sổ (MAE trung bình các bước 1…h theo ngày gốc), chấm trên 16 ô = 4 di tích × 4 chân trời, mức ý nghĩa 5%.

## 1. Điểm 4 fold (sMAPE %, thấp hơn là tốt hơn)

| Mô hình | Tết | 30/4–hè | Hè | Lũ–đông | **TB 4 fold** |
|---|---|---|---|---|---|
| GRU mặc định | 24,76 | 28,81 | 20,07 | 27,50 | 25,29 |
| GRU PSO | 21,87 | 15,59 | 16,94 | 26,27 | **20,17** (−5,12) |
| LSTM mặc định | 21,88 | 22,70 | 16,84 | 26,79 | 22,05 |
| LSTM PSO | 20,41 | 18,92 | 16,21 | 25,82 | **20,34** (−1,71) |

Bộ tham số tốt nhất:

| Tham số | GRU PSO | LSTM PSO |
|---|---|---|
| input_size (số ngày nhìn lại) | 56 | 28 |
| encoder (số lớp × số đơn vị) | 2 × 64 | 2 × 128 |
| decoder (số lớp × số đơn vị) | 2 × 64 | 2 × 64 |
| encoder_dropout | 0,34 | 0,34 |
| learning_rate | 1,57e-4 | 3,95e-4 |
| max_steps | 3000 | 1000 |
| windows_batch_size | 128 | 128 |
| loss / scaler | MAE / identity | MAE / identity |

Thời gian cho một lần học (4 fold, trung vị của 60 lần): GRU khoảng 52 phút, LSTM khoảng 19 phút. Các hạt của LSTM dồn về cấu hình nhỏ (trung vị 1000 bước học, nhìn lại 28 ngày).

## 2. Tập test (sMAPE %, trung bình ngày 1…h, 5 seed)

| Mô hình | h=1 | h=7 | h=14 | h=30 |
|---|---|---|---|---|
| GRU mặc định | 18,21 | 18,70 | 18,95 | 18,85 |
| GRU PSO | 15,16 | 15,29 | 15,44 | 15,53 |
| LSTM mặc định | 15,52 | 16,14 | 16,59 | 17,29 |
| **LSTM PSO** | 15,32 | **14,57** | **14,07** | **14,21** |
| *Tham chiếu:* TimesFM-3 [l+s] | 10,28 | 11,32 | 11,60 | 11,92 |
| *Tham chiếu:* TSMixerx [l+s] | 12,55 | 13,36 | 14,07 | 15,18 |
| *Tham chiếu:* NBEATSx [l+s] | 11,88 | 13,68 | 14,67 | 16,03 |
| *Tham chiếu:* Seasonal Naive-7 | 22,27 | 22,27 | 23,94 | 28,10 |

Các chỉ số khác ở h=1 / h=30:

| Mô hình | R² riêng (TB 4 di tích) | R² gộp | RMSE gộp |
|---|---|---|---|
| GRU mặc định | 0,536 / 0,523 | 0,864 / 0,865 | 734 / 732 |
| GRU PSO | 0,616 / 0,606 | 0,908 / 0,904 | 604 / 616 |
| LSTM mặc định | 0,573 / 0,463 | 0,891 / 0,865 | 656 / 732 |
| LSTM PSO | 0,585 / 0,663 | 0,905 / 0,918 | 614 / 572 |
| TimesFM-3 | 0,813 / 0,774 | 0,959 / 0,952 | 402 / 438 |

## 3. Kiểm định Diebold–Mariano trên test (số ô thắng / thua có ý nghĩa, trên 16 ô)

| Mô hình | So với | Thắng | Thua |
|---|---|---|---|
| GRU PSO | GRU mặc định | 7 | 0 |
| LSTM PSO | LSTM mặc định | 2 | 0 |
| LSTM mặc định | GRU mặc định | 3 | 0 |
| LSTM PSO | GRU PSO | 0 | 0 |
| GRU PSO | TimesFM-3 | 0 | 14 |
| LSTM PSO | TimesFM-3 | 0 | 11 |
| GRU PSO | NBEATSx / TSMixerx | 0 / 0 | 3 / 4 |
| LSTM PSO | NBEATSx / TSMixerx | 1 / 0 | 4 / 4 |
| GRU PSO | Seasonal Naive-7 | 13 | 0 |
| LSTM PSO | Seasonal Naive-7 | 16 | 0 |

## Kết luận

1. **PSO giúp cả hai mô hình và không làm kém đi ở ô nào.** Mức lợi phụ thuộc vào chất lượng của cấu hình mặc định:
   - GRU có cấu hình mặc định kém, nên lợi nhiều: −5,1 điểm trên 4 fold, khoảng −3 điểm trên test, thắng có ý nghĩa 7/16 ô.
   - LSTM có cấu hình mặc định tốt hơn, nên lợi ít hơn: −1,7 điểm trên 4 fold. Trên test, h=1 gần như không đổi, nhưng h=30 giảm khoảng 3 điểm. Chỉ 2/16 ô thắng có ý nghĩa.
2. **Sau tối ưu, GRU và LSTM ngang nhau** (DM 0/0, điểm 4 fold chênh 0,17). LSTM PSO nhỉnh hơn ở chân trời dài trên test và học nhanh hơn khoảng 3 lần.
3. **Cả hai vẫn kém TimesFM-3 rõ rệt** (khoảng 3–4 điểm sMAPE, thua 11–14/16 ô). Ở chân trời dài, hai mô hình ngang nhóm TSMixerx/NBEATSx; ở chân trời ngắn thì kém hơn.

## Tệp

| Nội dung | Đường dẫn |
|---|---|
| Kết quả PSO (journal, lịch sử, tham số `params.json`, log) | `results/pso_gru/`, `results/pso_lstm/` |
| Lệnh chấm validation/test và dự báo | `results/gru_eval/`, `results/lstm_eval/` (`*.cmd`, `_parts/`) |
| Bảng tổng hợp | `results/gru_eval/bang_gru.xlsx`, sinh bằng `PYTHONIOENCODING=utf-8 backend/.venv/Scripts/python tools/bao_cao_gru.py` (có thêm bảng chấm "đúng ngày h") |
