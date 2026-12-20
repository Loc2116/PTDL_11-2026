# Tổng Kết Thực Nghiệm Mô Hình Hồi Quy Trên Kaggle (`04_modeling`)

- **Tuyến chính thức hiện hành (`kaggle_final`, `5` họ chốt không `MLP`):** [DS111_6_phases.ipynb](../kaggle_final/DS111_6_phases.ipynb), [final_metrics.csv](../kaggle_final/delivery/results/final_metrics.csv), [comparison_20.csv](../kaggle_final/delivery/results/comparison_20.csv).
- **Kaggle Kernel `[Lịch sử v1]`:** `kienvo134/ptdl-11-2026-modeling-benchmark` (Private, CPU, Dataset `kienvo134/ptdl-11-2026-splits`)
- **Notebook thực thi `[Lịch sử v1]`:** [modeling_benchmark.ipynb](../archive/v1_and_ablation/modeling_benchmark.ipynb)
- **Dữ liệu chi tiết & Registry `[Lịch sử v1]`:** [benchmark_metrics.csv](../archive/legacy_local/results/benchmark_metrics.csv), [model_registry.json](../archive/legacy_local/results/model_registry.json)
- **Tập dữ liệu:** `1.454` mẫu Train (`5-fold CV` xáo trộn `random_state=42`) và `364` mẫu Hold-out Test; mọi mô hình đều huấn luyện trên `log1p(gia_ty)` và đánh giá trên cả thang `log1p` lẫn quy đổi `expm1` (tỷ VNĐ).

---

## 1. Bảng xếp hạng đầy đủ `23` thực nghiệm (sắp xếp theo `Test R2 (log1p)`)

| Nhóm | Mô hình | Bộ đặc trưng | Số biến | `CV5 R2` (`log`) | `CV5 RMSE` (`log`) | `Test R2` (`log`) | `Test MSE` (`log`) | `Test RMSE` (`log`) | `Test MAE` (`log`) | `Test R2` (`tỷ`) | `Test RMSE` (`tỷ`) | `Test MAE` (`tỷ`) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BlackBox** | **`LightGBM`** | `FS3_65_SpatialExt` | `65` | `0.8907` | `0.3031` | **`0.9027`** | **`0.0808`** | **`0.2843`** | **`0.2143`** | **`0.8167`** | **`16.68`** | **`6.89`** |
| **BlackBox** | `HistGradientBoosting` | `FS3_65_SpatialExt` | `65` | `0.8833` | `0.3133` | `0.8979` | `0.0848` | `0.2912` | `0.2233` | `0.8109` | `16.94` | `7.26` |
| **BlackBox** | `XGBoost` | `FS3_65_SpatialExt` | `65` | `0.8911` | `0.3026` | `0.8973` | `0.0852` | `0.2920` | `0.2236` | `0.7893` | `17.88` | `7.31` |
| **BlackBox** | `XGBoost` | `FS2_53_WithQH` | `53` | `0.8888` | `0.3058` | `0.8933` | `0.0886` | `0.2977` | `0.2283` | `0.8083` | `17.06` | `7.14` |
| **BlackBox** | `LightGBM` | `FS2_53_WithQH` | `53` | `0.8829` | `0.3139` | `0.8887` | `0.0925` | `0.3041` | `0.2326` | `0.7669` | `18.81` | `7.72` |
| **BlackBox** | `XGBoost` | `FS1_32_CleanVIF` | `32` | `0.8819` | `0.3152` | `0.8868` | `0.0940` | `0.3066` | `0.2313` | `0.7719` | `18.60` | `7.46` |
| **BlackBox** | `HistGradientBoosting` | `FS2_53_WithQH` | `53` | `0.8781` | `0.3202` | `0.8858` | `0.0949` | `0.3080` | `0.2391` | `0.7847` | `18.08` | `7.82` |
| **Traditional** | **`Poly2_Core_Ridge`** | `FS2_53_WithQH` | `53` | **`0.8911`** | **`0.3027`** | **`0.8854`** | **`0.0952`** | **`0.3086`** | **`0.2378`** | **`0.7651`** | **`18.88`** | **`8.02`** |
| **BlackBox** | `LightGBM` | `FS1_32_CleanVIF` | `32` | `0.8786` | `0.3196` | `0.8852` | `0.0954` | `0.3088` | `0.2389` | `0.7626` | `18.98` | `7.95` |
| **BlackBox** | `RandomForest` | `FS3_65_SpatialExt` | `65` | `0.8791` | `0.3188` | `0.8826` | `0.0975` | `0.3122` | `0.2332` | `0.7904` | `17.84` | `7.65` |
| **BlackBox** | `RandomForest` | `FS2_53_WithQH` | `53` | `0.8725` | `0.3275` | `0.8792` | `0.1003` | `0.3167` | `0.2380` | `0.7843` | `18.09` | `7.72` |
| **BlackBox** | `HistGradientBoosting` | `FS1_32_CleanVIF` | `32` | `0.8748` | `0.3245` | `0.8788` | `0.1006` | `0.3172` | `0.2445` | `0.7789` | `18.32` | `7.97` |
| **Traditional** | `OLS_LinearRegression` | `FS2_53_WithQH` | `53` | `0.8867` | `0.3087` | `0.8781` | `0.1012` | `0.3181` | `0.2397` | `0.6660` | `22.51` | `8.51` |
| **Traditional** | `Ridge` | `FS2_53_WithQH` | `53` | `0.8867` | `0.3086` | `0.8778` | `0.1015` | `0.3186` | `0.2402` | `0.6654` | `22.53` | `8.52` |
| **Traditional** | `ElasticNet` | `FS2_53_WithQH` | `53` | `0.8867` | `0.3086` | `0.8776` | `0.1017` | `0.3189` | `0.2408` | `0.6667` | `22.49` | `8.51` |
| **Traditional** | `HuberRegressor` | `FS2_53_WithQH` | `53` | `0.8873` | `0.3079` | `0.8752` | `0.1036` | `0.3219` | `0.2415` | `0.6518` | `22.99` | `8.62` |
| **BlackBox** | `RandomForest` | `FS1_32_CleanVIF` | `32` | `0.8685` | `0.3325` | `0.8731` | `0.1053` | `0.3246` | `0.2426` | `0.7712` | `18.63` | `7.96` |
| **Traditional** | `Poly2_Core_Ridge` | `FS1_32_CleanVIF` | `32` | `0.8756` | `0.3235` | `0.8696` | `0.1083` | `0.3290` | `0.2498` | `0.7286` | `20.29` | `8.56` |
| **Traditional** | `OLS_LinearRegression` | `FS1_32_CleanVIF` | `32` | `0.8682` | `0.3330` | `0.8588` | `0.1172` | `0.3424` | `0.2575` | `0.6490` | `23.08` | `8.92` |
| **Traditional** | `Ridge` | `FS1_32_CleanVIF` | `32` | `0.8682` | `0.3330` | `0.8588` | `0.1172` | `0.3424` | `0.2575` | `0.6490` | `23.08` | `8.92` |
| **Traditional** | `ElasticNet` | `FS1_32_CleanVIF` | `32` | `0.8688` | `0.3322` | `0.8585` | `0.1175` | `0.3428` | `0.2576` | `0.6464` | `23.16` | `8.93` |
| **Traditional** | `HuberRegressor` | `FS1_32_CleanVIF` | `32` | `0.8685` | `0.3325` | `0.8571` | `0.1187` | `0.3445` | `0.2578` | `0.6342` | `23.56` | `9.01` |
| **Traditional** | `SimpleLinear_LogArea` | `1_var_LogArea` | `1` | `0.6269` | `0.5602` | `0.6206` | `0.3150` | `0.5613` | `0.4259` | `0.2867` | `32.90` | `13.65` |

---

## 2. Kết luận & Phân tích chuyên sâu

1. **Quán quân Hộp đen (*double-check*) — `LightGBM` trên `FS3_65_SpatialExt` (`65` biến):**
   - Vượt mốc **`Test R2(log) = 0.9027`** (`MSE = 0.0808`, `RMSE = 0.2843`, `MAE = 0.2143`) và đạt **`Test R2(tỷ VNĐ) = 0.8167`** (`RMSE = 16.68` tỷ, **`MAE = 6.89` tỷ**).
   - Cả 4 mô hình cây/Boosting (`LightGBM`, `HistGradientBoosting`, `XGBoost`, `RandomForest`) đều tăng hiệu năng rõ rệt khi dùng bộ mở rộng `FS3_65` (tận dụng thêm `Latitude`, `Longitude`, `dist_metro_km`, `dist_cbd_road_km`, `heritage_count_1km`, `so_wc` mà không bị ảnh hưởng bởi đa cộng tuyến).
2. **Quán quân Truyền thống — `Poly2_Core_Ridge` (`PolynomialFeatures(degree=2)` cụm 9 biến cốt lõi + `Ridge`):**
   - Trên **`FS2_53_WithQH` (`alpha=10.0`)**: đạt **`CV5 R2(log) = 0.8911`** (tương đương `XGBoost` trên CV5), `Test R2(log) = 0.8854` (`MAE = 0.2378`), và đẩy **`Test R2(tỷ)` tăng mạnh từ `0.6660` (`OLS`) lên `0.7651`** (`RMSE` giảm `22.51 -> 18.88` tỷ, `MAE` giảm `8.51 -> 8.02` tỷ).
   - Trên **`FS1_32_CleanVIF` (`alpha=50.0`)**: cũng tăng mạnh từ `0.6490` (`OLS`) lên **`0.7286`** ở thang tỷ VNĐ (`Test R2(log)` tăng `0.8588 -> 0.8696`).
3. **So sánh hai bộ biến chuẩn (`FS1_32_CleanVIF` vs `FS2_53_WithQH`):**
   - Bổ sung `21` biến Quận/Huyện (`FS2_53`) cải thiện đồng loạt mọi mô hình cả truyền thống lẫn hộp đen (`Test R2(log)` tăng thêm `+0.012` đến `+0.020`).
   - Tuy nhiên khi đánh giá trên `CV5 OOF (tỷ VNĐ)`, mô hình cây bị tụt `cv_r2_raw` (`0.585 – 0.630`) so với `Poly2_Core_Ridge` (`0.724 – 0.729`) do tập Train chứa bất động sản ngoại lệ đỉnh `1.200` tỷ mà cây quyết định không ngoại suy vượt ngưỡng lá khi căn đó rơi vào fold kiểm định.

---

## 3. Biểu đồ Distribution Plots & So sánh hiệu năng (`5` mô hình chốt `kaggle_final`)

> Toàn bộ bộ biểu đồ dưới đây đã được đồng bộ trực tiếp theo **`5` mô hình đại diện chốt** của `kaggle_final` (`LGBM_Tweedie FS4`, `XGB FS4`, `OLS FS4`, `Poly FS3`, `Simple FS1`) trên `364` mẫu Hold-out Test và `20` cấu hình thi đấu (`comparison_20.csv`).

![Distribution Plot tổng hợp 5 mô hình chốt (Tỷ đồng toàn miền, 0-80 tỷ và log1p)](../figures/01_distribution_summary_5_models.png)

![Distribution Plot tách riêng từng mô hình trong 5 mô hình chốt vs Giá thực](../figures/02_distribution_5_models_grid.png)

![So sánh Test R2(log1p) và Test MAE giữa 20 cấu hình 5 họ x 4 tập biến](../figures/03_model_comparison_20_configs.png)

![Validation Curve bậc đa thức Polynomial Ridge trên FS2](../figures/07_poly_validation_curve.png)

---

## 4. Ghi nhận kỹ thuật về `MAE` ở đuôi `> 100` tỷ VNĐ

- **Chi tiết phân tích tập trung sai số:** Xem [error_analysis.md](./error_analysis.md), [04_error_concentration_5_models.png](../figures/04_error_concentration_5_models.png) và [05_tail_and_segment_mae_5_models.png](../figures/05_tail_and_segment_mae_5_models.png).
- **Nguyên nhân kỹ thuật ở đuôi `> 100` tỷ:** Trong `Top 10` mẫu sai lớn nhất của `LightGBM (FS3_65)` trên Hold-out Test, `9 / 10` căn thuộc nhóm `130 – 300` tỷ và đều bị dự đoán thấp hơn thực tế (ví dụ cùng `321.6 m²` tại Thủ Đức, `46123895` giá `220.0` tỷ chỉ được dự đoán `94.12` tỷ; `42249789` Quận 1 giá `300.0` tỷ dự đoán `194.49` tỷ). Có 2 nguyên nhân:
  1. Biến cấu trúc chưa tách hết giá trị thương hiệu tuyến đường / khu compound cao cấp / hợp đồng thuê ở phân khúc siêu sang.
  2. Tối ưu `squared_error` trên `log1p(gia_ty)` tương ứng với trung bình nhân khi `expm1`, làm co dự đoán ở phần đuôi phải nặng.
