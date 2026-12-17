# Tổng Kết Thực Nghiệm Mô Hình v2 (`04_modeling/v2_24q_iterative`)

- **Phạm vi thực nghiệm:** Tái hiện toàn bộ benchmark `23` mô hình (Truyền thống + Hộp đen) trong thư mục độc lập `04_modeling/v2_24q_iterative/`, giữ nguyên toàn bộ kết quả gốc của nhóm ở `04_modeling/` và `data/splits/`.
- **Hai cải tiến đầu vào (không rò rỉ dữ liệu):**
  1. Tách `Thành phố Thủ Đức` thành **3 quận độc lập** (`Quận 2`, `Quận 9`, `Quận Thủ Đức`) → tổng **24 quận/huyện** sạch.
  2. Thay điền khuyết trung vị (`median`) bằng **`IterativeImputer` (`BayesianRidge`) trên không gian `log1p`** — chỉ `fit` trên tập Train (`1.454` mẫu), rồi `transform` sang Train và Hold-out Test (`364` mẫu, cùng `random_state=42`).
- **Mã nguồn & Bảng đối chiếu:**
  - Tạo split không rò rỉ: [prepare_splits_v2.py](../prepare_splits_v2.py)
  - Huấn luyện & đánh giá 23 mô hình: [run_benchmark_v2.py](../run_benchmark_v2.py)
  - Đối chiếu trực tiếp v1 vs v2: [compare_v1_v2.py](../compare_v1_v2.py) → [comparison_v1_vs_v2.csv](./comparison_v1_vs_v2.csv)

---

## 1. Kết Luận Chính: v2 (24 Quận + IterativeImputer) vs v1 (22 Quận + Median)

- **22/22** mô hình đa biến tăng `CV5 R2 (log1p)`.
- **21/22** mô hình đa biến tăng `Test R2 (log1p)` (duy nhất `HistGradientBoosting | FS3` giảm nhẹ `-0.0052` trên log nhưng giữ `MAE` tỷ tương đương `7.24` vs `7.26`).
- **16/22** mô hình đa biến tăng `Test R2 (tỷ VNĐ)` khi quy đổi `expm1`.
- **Tách tác động `IterativeImputer` thuần túy (`FS1_32_CleanVIF`, không có cột quận):** Toàn bộ **9/9** mô hình đều tăng cả `Test R2 (log)` lẫn `Test R2 (tỷ)`, nổi bật là `HistGradientBoosting` (`0.8788 → 0.8890`, `MAE`: `7.97 → 7.38` tỷ) và `Poly2_Core_Ridge` (`0.8696 → 0.8738`, `Test R2(tỷ)`: `0.7286 → 0.7659`).
- **Tác động kết hợp tách 24 quận (`FS2_55_WithQH`):** Toàn bộ **9/9** mô hình tăng `Test R2 (log)`, trong đó `Poly2_Core_Ridge` đạt `CV5 R2 = 0.8972`, `Test R2(log) = 0.8892`, đẩy `Test R2(tỷ)` từ `0.7651` lên **`0.7998`** (`MAE`: `8.02 → 7.66` tỷ).
- **Nhóm dẫn đầu trên `FS3_67_SpatialExt`:**
  - **`LightGBM`** đạt `Test R2 (log)` cao nhất: **`0.9042`** (v1: `0.9027`), `CV5 R2 = 0.8908`, `MAE = 7.24` tỷ.
  - **`XGBoost`** đạt `Test R2 (tỷ VNĐ)` cao nhất (**`0.8285`**, v1: `0.7893`) và `MAE` thấp nhất (**`7.08` tỷ**, v1: `7.31` tỷ), `Test R2 (log) = 0.8986`.

---

## 2. Biểu Đồ Đánh Giá & Đối Chiếu

- ![So sánh Test R2 v1 vs v2](../figures/05_v1_vs_v2_comparison.png)
- ![Distribution Plot Truyền thống v2](../figures/01_dist_plot_traditional_log.png)
- ![Distribution Plot Hộp đen v2](../figures/02_dist_plot_blackbox_log.png)
- ![Distribution Plot thang tỷ VNĐ v2](../figures/03_dist_plot_best_ty_vnd.png)
- ![So sánh Test R2 theo bộ biến v2](../figures/04_model_comparison_bar.png)

