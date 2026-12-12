# BO cấu hình gốc – GIAO THỨC CŨ (chỉ để tham khảo)

Chạy trên máy nhà 12/12/2026: Optuna TPE, 50 lần thử, 7 mô hình neuralforecast, cấu hình `goc`.
Chấm trên 1 tập validation (07/2025–01/2026), mô hình học tới sát ngày đầu validation (giao thức cũ, rò rỉ nhẹ –
xem CLAUDE.md, mục Tối ưu siêu tham số). Validation tốt lên (sMAPE ~30 → ~22) nhưng test kém hơn mặc định.

Kết quả chính thức: kiểm định chéo 4 fold theo thời gian, chạy trên GPU (`results/bo_cv_expanding/`, `results/bo_cv_sliding730/`).
PatchTST còn đang chạy nốt lúc commit (chưa đủ 50 lần thử).
