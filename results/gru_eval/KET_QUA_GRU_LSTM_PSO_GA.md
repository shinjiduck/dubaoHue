# Tối ưu siêu tham số bằng PSO, GA và phân rã Wavelet cho GRU và LSTM (24–25/12/2026)

Theo góp ý của GVHD: tối ưu siêu tham số bằng PSO, GA, Wavelet, chạy lần lượt từng cái (bắt đầu với GRU và LSTM), đánh giá tối ưu có tốt hơn không và tốt hơn với mô hình nào, rồi mở rộng dần. Tệp này gồm PSO (22/12), GA (24/12) và Wavelet (25/12, mục 4); bản chỉ có PSO ở `KET_QUA_GRU_LSTM_PSO.md`.

## Bảng tổng hợp

sMAPE %, thấp hơn là tốt hơn.
- **4 fold:** điểm dùng khi tối ưu.
- **Test:** trung bình ngày 1…h, 5 seed, 27/01–24/08/2026.
- **DM:** số ô thắng / thua có ý nghĩa trên 16 ô (4 di tích × 4 h).

| Mô hình | Cách | 4 fold | Test h=1 | h=7 | h=14 | h=30 | R² riêng h30 | R² gộp h30 | DM vs mặc định | DM vs PSO | DM vs SN7 | DM vs TimesFM-3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GRU | Mặc định | 25,29 | 18,21 | 18,70 | 18,95 | 18,85 | 0,523 | 0,865 | – | – | 8/0 | 0/16 |
| GRU | **PSO** | **20,17** | **15,16** | **15,29** | **15,44** | 15,53 | 0,606 | 0,904 | 7/0 | – | 13/0 | 0/14 |
| GRU | GA | 21,25 | 17,80 | 17,94 | 18,05 | 18,91 | 0,265 | 0,829 | 0/3 | 0/12 | 5/0 | 0/16 |
| GRU | PSO + Wavelet | 22,30* | 15,67 | 15,57 | 15,52 | **15,46** | 0,609 | 0,906 | 9/0 | 0/3 | 13/0 | 0/14 |
| LSTM | Mặc định | 22,05 | 15,52 | 16,14 | 16,59 | 17,29 | 0,463 | 0,865 | – | – | 11/0 | 0/16 |
| LSTM | **PSO** | **20,34** | **15,32** | **14,57** | **14,07** | **14,21** | 0,663 | 0,918 | 2/0 | – | 16/0 | 0/11 |
| LSTM | GA | 20,70 | 15,97 | 15,11 | 14,62 | 14,77 | 0,639 | 0,914 | 2/0 | 0/4 | 16/0 | 0/12 |
| LSTM | PSO + Wavelet | 21,54* | 15,60 | 14,78 | 14,36 | 14,73 | 0,651 | 0,916 | 3/0 | 0/1 | 16/0 | 0/10 |
| *Tham chiếu* | TimesFM-3 [l+s] | 17,45 | 10,28 | 11,32 | 11,60 | 11,92 | 0,774 | 0,952 | | | | |
| *Tham chiếu* | Seasonal Naive-7 | – | 22,27 | 22,27 | 23,94 | 28,10 | −0,674 | 0,607 | | | | |

\* Wavelet chấm 4 fold với 32 luồng CPU. Đối chứng không wavelet cùng thiết lập: GRU 20,18, LSTM 20,64 (mục 4).

**Tóm tắt:**
- PSO là cách tối ưu tốt nhất cho cả GRU và LSTM.
- GA kém PSO; với GRU, GA quá khớp fold hè nên test không hơn mặc định.
- Thêm wavelet nhân quả không giúp.
- Mọi biến thể đều thắng Seasonal Naive-7 nhưng thua TimesFM-3.

Excel: `bang_gru.xlsx`, sheet `Tong_hop`.

## Thiết lập

- **Dữ liệu và biến:** 4 di tích, biến ngoại sinh `lich+sukien`, giao thức rolling-origin, dự báo 30 bước một lần. Mô hình học tới ngày đầu tập chấm − 30 và có kiểm tra rò rỉ; mọi lần chạy đều OK.
- **Điều kiện chung cho hai thuật toán (để so công bằng):**
  - cùng không gian tìm kiếm v2 (12 tham số, mã hoá về [0,1)^12)
  - cùng hàm mục tiêu: sMAPE trung bình của 4 fold thời gian (mở rộng dần, đều học từ 10/11/2022)
  - cùng ngân sách 60 lần học, quần thể/bầy 10, seed 42
  - cùng điểm xuất phát: thế hệ 0 của GA trùng vòng 0 của PSO (điểm đầu là cấu hình mặc định); GA lấy lại điểm của 10 lần học này, không học lại, nhưng vẫn tính vào ngân sách

  | Fold | Giai đoạn chấm |
  |---|---|
  | Tết 2025 | 11/2024–02/2025 |
  | 30/4–đầu hè | 03–06/2025 |
  | Hè | 07–09/2025 |
  | Lũ–đông | 10/2025–01/2026 |

- **PSO:** hệ số co Clerc–Kennedy (w = 0,7298, c1 = c2 = 1,49618), giới hạn vận tốc 0,25.
- **GA:** giữ lại 1 cá thể tốt nhất (elitism), chọn cha mẹ bằng đấu loại 3 cá thể, lai đồng nhất với xác suất 0,9, đột biến Gauss từng gen với xác suất 1/12 và σ = 0,15. Con trùng điểm đã học thì đột biến lại. Ngân sách 10 + 9 × 5 + 5 = 60.
- Tập test không được dùng khi tối ưu.
- **Chấm test:** 27/01–24/08/2026, học lại trên train + validation, trung bình 5 seed (42–46). Chân trời h = trung bình sai số các ngày 1…h. Ngày bất thường bị loại khỏi chỉ số.
- **Kiểm định Diebold–Mariano:** tổn thất cửa sổ (MAE trung bình các bước 1…h theo ngày gốc), 16 ô = 4 di tích × 4 chân trời, mức ý nghĩa 5%.

## 1. Điểm 4 fold (sMAPE %, thấp hơn là tốt hơn)

| Mô hình | Tết | 30/4–hè | Hè | Lũ–đông | **TB 4 fold** |
|---|---|---|---|---|---|
| GRU mặc định | 24,76 | 28,81 | 20,07 | 27,50 | 25,29 |
| GRU GA | 21,91 | 19,93 | 14,73 | 28,42 | 21,25 (−4,04) |
| GRU PSO | 21,87 | 15,59 | 16,94 | 26,27 | **20,17** (−5,12) |
| LSTM mặc định | 21,88 | 22,70 | 16,84 | 26,79 | 22,05 |
| LSTM GA | 20,15 | 18,98 | 18,75 | 24,92 | 20,70 (−1,35) |
| LSTM PSO | 20,41 | 18,92 | 16,21 | 25,82 | **20,34** (−1,71) |

Điểm tốt nhất tới mỗi vòng/thế hệ (vòng 0 chung):

| Vòng / thế hệ | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| GRU PSO | 22,25 | 21,24 | 20,71 | 20,66 | 20,17 | 20,17 | – |
| GRU GA | 22,25 | 22,25 | 21,71 | 21,46 | 21,25 | 21,25 | 21,25 |
| LSTM GA | 22,05 | 20,94 | 20,94 | 20,87 | 20,82 | 20,70 | 20,70 |

(Điểm vòng 0 của GRU là 22,25 chứ không phải 25,29 vì trong 10 điểm ngẫu nhiên đầu có điểm tốt hơn cấu hình mặc định.)

Bộ tham số tốt nhất:

| Tham số | GRU PSO | GRU GA | LSTM PSO | LSTM GA |
|---|---|---|---|---|
| input_size (số ngày nhìn lại) | 56 | 168 | 28 | 28 |
| encoder (số lớp × số đơn vị) | 2 × 64 | 3 × 200 | 2 × 128 | 2 × 200 |
| decoder (số lớp × số đơn vị) | 2 × 64 | 3 × 64 | 2 × 64 | 2 × 64 |
| encoder_dropout | 0,34 | 0,21 | 0,34 | 0,30 |
| learning_rate | 1,57e-4 | 1,0e-3 | 3,95e-4 | 1,51e-4 |
| max_steps | 3000 | 300 | 1000 | 2000 |
| windows_batch_size | 128 | 256 | 128 | 256 |
| loss / scaler | MAE / identity | HuberLoss / standard | MAE / identity | HuberLoss / identity |

Thời gian: GA chậm hơn PSO rõ. Mỗi thế hệ phải chờ cá thể chậm nhất rồi mới lai ghép được, và đột biến hay sinh cấu hình nặng. Trên máy 72 luồng (10 cá thể × 7 luồng), mỗi thế hệ LSTM mất khoảng 1,7–2 giờ, còn GRU mất 4–5 giờ.

## 2. Tập test (sMAPE %, trung bình ngày 1…h, 5 seed)

| Mô hình | h=1 | h=7 | h=14 | h=30 |
|---|---|---|---|---|
| GRU mặc định | 18,21 | 18,70 | 18,95 | 18,86 |
| GRU GA | 17,80 | 17,94 | 18,05 | 18,91 |
| GRU PSO | **15,16** | 15,29 | 15,44 | 15,53 |
| LSTM mặc định | 15,52 | 16,14 | 16,59 | 17,29 |
| LSTM GA | 15,98 | 15,11 | 14,62 | 14,77 |
| **LSTM PSO** | 15,32 | **14,57** | **14,07** | **14,21** |
| *Tham chiếu:* TimesFM-3 [l+s] | 10,28 | 11,32 | 11,60 | 11,92 |
| *Tham chiếu:* TSMixerx [l+s] | 12,55 | 13,36 | 14,07 | 15,18 |
| *Tham chiếu:* NBEATSx [l+s] | 11,88 | 13,68 | 14,67 | 16,03 |
| *Tham chiếu:* Seasonal Naive-7 | 22,27 | 22,27 | 23,94 | 28,10 |

Các chỉ số khác ở h=1 / h=30:

| Mô hình | MAE (lượt) | R² riêng (TB 4 di tích) | R² gộp | RMSE gộp |
|---|---|---|---|---|
| GRU mặc định | 442 / 454 | 0,536 / 0,523 | 0,864 / 0,865 | 734 / 732 |
| GRU GA | 446 / 468 | 0,309 / 0,265 | 0,848 / 0,829 | 778 / 824 |
| GRU PSO | 353 / 363 | 0,616 / 0,606 | 0,908 / 0,904 | 604 / 616 |
| LSTM mặc định | 366 / 419 | 0,573 / 0,463 | 0,891 / 0,865 | 656 / 732 |
| LSTM GA | 374 / 344 | 0,539 / 0,639 | 0,897 / 0,914 | 639 / 583 |
| LSTM PSO | 358 / 333 | 0,585 / 0,663 | 0,905 / 0,918 | 614 / 572 |
| TimesFM-3 | 233 / 269 | 0,813 / 0,774 | 0,959 / 0,952 | 402 / 438 |

## 3. Kiểm định Diebold–Mariano trên test (số ô thắng / thua có ý nghĩa, trên 16 ô)

| Mô hình | So với | Thắng | Thua |
|---|---|---|---|
| GRU PSO | GRU mặc định | 7 | 0 |
| GRU GA | GRU mặc định | 0 | 3 |
| **GRU PSO** | **GRU GA** | **12** | **0** |
| LSTM PSO | LSTM mặc định | 2 | 0 |
| LSTM GA | LSTM mặc định | 2 | 0 |
| **LSTM PSO** | **LSTM GA** | **4** | **0** |
| LSTM mặc định | GRU mặc định | 3 | 0 |
| LSTM PSO | GRU PSO | 0 | 0 |
| GRU PSO / GRU GA | TimesFM-3 | 0 / 0 | 14 / 16 |
| LSTM PSO / LSTM GA | TimesFM-3 | 0 / 0 | 11 / 12 |
| GRU PSO | NBEATSx / TSMixerx | 0 / 0 | 3 / 4 |
| LSTM PSO | NBEATSx / TSMixerx | 1 / 0 | 4 / 4 |
| GRU PSO / GRU GA | Seasonal Naive-7 | 13 / 5 | 0 / 0 |
| LSTM PSO / LSTM GA | Seasonal Naive-7 | 16 / 16 | 0 / 0 |

## Kết luận

1. **PSO tốt hơn GA ở cả hai mô hình**, với cùng ngân sách, không gian và điểm xuất phát:
   - Trên 4 fold, PSO hơn GA 1,08 điểm ở GRU và 0,36 điểm ở LSTM.
   - Trên test, PSO thắng GA có ý nghĩa 12/16 ô ở GRU và 4/16 ô ở LSTM, không thua ô nào.
   - GA cải thiện nhanh ở 1–2 thế hệ đầu rồi gần như dừng (mỗi thế hệ sau chỉ bớt 0,05–0,1 điểm). PSO giảm đều hơn qua các vòng.
2. **GA trên GRU bị quá khớp với các fold.** Cấu hình GA chọn (nhìn lại 168 ngày, chỉ 300 bước học, lr 1e-3) rất tốt ở fold hè (14,73) nhưng kém ở fold lũ–đông (28,42). Lên test nó không hơn mặc định (h30 18,91 so với 18,86; thua 3/16 ô). Đây là kết quả âm: điểm 4 fold tốt hơn chưa bảo đảm test tốt hơn, nhất là khi cải thiện dồn vào một fold.
3. **GA trên LSTM vẫn có ích.** Cấu hình GA gần giống PSO (cùng nhìn lại 28 ngày, encoder 2 lớp), cải thiện rõ ở chân trời dài (h30 17,29 → 14,77), chỉ kém PSO một chút.
4. **Tối ưu giúp mô hình nào hơn:**
   - GRU lợi nhiều hơn khi dùng PSO, vì cấu hình mặc định kém: −5,1 điểm trên 4 fold, khoảng −3 điểm trên test ở mọi h, thắng 7/16 ô.
   - LSTM lợi ít hơn vì mặc định đã khá: h=1 gần như không đổi, h=30 giảm khoảng 3 điểm, thắng 2/16 ô.
   - Sau PSO, GRU và LSTM ngang nhau (DM 0/0). LSTM PSO nhỉnh hơn ở chân trời dài và học nhanh hơn khoảng 3 lần.
5. **Mọi biến thể GRU/LSTM vẫn kém TimesFM-3 rõ rệt** (3–4 điểm sMAPE, thua 11–16/16 ô).
6. Với GA, nên đặt giới hạn thời gian mỗi lần học và cho cá thể vào học ngay khi có chỗ trống (không chờ cả thế hệ) để đỡ tốn thời gian.

## 4. Phân rã Wavelet (25/12/2026)

**Cách làm.** Chuỗi số vé (log1p + z-score) được tách bằng biến đổi wavelet Haar "à trous" **nhân quả** (Renaud, Starck & Murtagh 2005) thành 5 thành phần:

| Thành phần | Thang thời gian |
|---|---|
| d1 | 1–2 ngày |
| d2 | 2–4 ngày |
| d3 | 4–8 ngày (nhịp tuần) |
| d4 | 8–16 ngày |
| c4 | xu hướng nền |

- Công thức: c_j(t) = ½(c_{j−1}(t) + c_{j−1}(t − 2^{j−1})), d_j = c_{j−1} − c_j. Các thành phần cộng lại đúng bằng chuỗi gốc.
- Thành phần tại ngày t chỉ phụ thuộc dữ liệu đến t. DWT thông thường thì dùng cả hai phía và xử lý biên, nên rò rỉ tương lai.
- 5 thành phần đưa vào GRU/LSTM làm **biến quá khứ** (`hist_exog`), cùng biến lịch + sự kiện. Cấu hình `lich+sukien+wl`.
- **Giữ nguyên tham số PSO** để chênh lệch chỉ do wavelet.

**Kiểm tra rò rỉ (đều OK):**
1. Wavelet tính trên cả chuỗi giống hệt khi cắt chuỗi tại ngày gốc.
2. Phép thử nhiễu của tối ưu (dựng lại dữ liệu và wavelet): sửa dữ liệu sau ngày cuối được học thì dự báo giữ nguyên.
3. Phép thử của notebook khi chấm test (tính lại wavelet từ chuỗi đã sửa).

**Điểm 4 fold.** Bản không wavelet được chạy lại với cùng số luồng CPU để đối chứng (GRU lệch 0,01, LSTM lệch 0,3 so với lúc tối ưu, do sai khác số học):

| Mô hình | Tết | 30/4–hè | Hè | Lũ–đông | **TB 4 fold** |
|---|---|---|---|---|---|
| GRU PSO (đối chứng) | 21,87 | 15,61 | 16,97 | 26,29 | **20,18** |
| GRU PSO + Wavelet | 25,44 | 18,44 | 17,32 | 27,99 | 22,30 (+2,12) |
| LSTM PSO (đối chứng) | 20,71 | 19,82 | 16,23 | 25,79 | **20,64** |
| LSTM PSO + Wavelet | 22,29 | 21,01 | 17,10 | 25,76 | 21,54 (+0,90) |

**Tập test** (sMAPE %, ngày 1…h, 5 seed):

| Mô hình | h=1 | h=7 | h=14 | h=30 |
|---|---|---|---|---|
| GRU PSO | **15,16** | **15,29** | **15,44** | 15,53 |
| GRU PSO + Wavelet | 15,67 | 15,57 | 15,52 | **15,46** |
| LSTM PSO | **15,32** | **14,57** | **14,07** | **14,21** |
| LSTM PSO + Wavelet | 15,60 | 14,78 | 14,36 | 14,73 |

- R² riêng / gộp ở h=30: GRU + Wavelet 0,609 / 0,906 (PSO 0,606 / 0,904); LSTM + Wavelet 0,651 / 0,916 (PSO 0,663 / 0,918).
- DM: GRU + Wavelet so với GRU PSO thắng 0, thua 3; LSTM + Wavelet so với LSTM PSO thắng 0, thua 1. So với mặc định: 9/0 (GRU), 3/0 (LSTM). So với SN7: 13/0, 16/0. So với TimesFM-3: 0/14, 0/10.

**Kết luận Wavelet:**
- Thêm thành phần wavelet nhân quả **không cải thiện** GRU/LSTM. Trên 4 fold, điểm kém đi rõ (GRU +2,1, LSTM +0,9). Trên test, kết quả ngang hoặc kém nhẹ (DM thua 3/16 và 1/16 ô, không thắng ô nào).
- Lý do khả dĩ: mô hình đã đọc trực tiếp 28–56 ngày quá khứ. Các thành phần wavelet chỉ là cách viết lại chính chuỗi đó, không thêm thông tin mới, mà thêm 5 biến khiến mô hình dễ khớp nhiễu.
- Nhiều nghiên cứu báo "wavelet + LSTM" cải thiện lớn vì phân rã cả chuỗi bằng DWT hai phía, tức là rò rỉ tương lai. Với cách phân rã nhân quả, lợi ích đó không còn. Đây là kết quả âm nên ghi vào khóa luận.
- Hạn chế: tham số PSO được tìm khi chưa có wavelet. Chạy PSO lại với wavelet (5–12 giờ) có thể bù một phần, nhưng khó vượt bản không wavelet với mức chênh này.

## Tệp

| Nội dung | Đường dẫn |
|---|---|
| Code PSO/GA (`TUNE_ALGO=pso\|ga`) | `notebooks/pso_tuning.py` |
| Kết quả PSO (journal, lịch sử, `params.json`, log) | `results/pso_gru/`, `results/pso_lstm/` |
| Kết quả GA (journal, lịch sử `*_ga_history.csv`, `*_best.json`, `params.json`, log) | `results/ga_gru/`, `results/ga_lstm/` |
| Wavelet (code trong Cell 5 notebook, chấm 4 fold bằng `notebooks/cv_co_dinh.py`) | `results/wavelet/` (`cv_*.json`, `cv_*.log`, `_parts/*_wl_test`) |
| Lệnh chấm validation/test và dự báo | `results/gru_eval/`, `results/lstm_eval/` (`*_{macdinh,toiuu,ga}_{validation,test}.cmd`, `_parts/`) |
| Bảng tổng hợp | `results/gru_eval/bang_gru.xlsx`, sinh bằng `PYTHONIOENCODING=utf-8 backend/.venv/Scripts/python tools/bao_cao_gru.py` (có thêm bảng chấm "đúng ngày h") |
