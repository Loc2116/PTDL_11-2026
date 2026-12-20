# Phân Tích Nguyên Nhân MAE & Mức Độ Tập Trung Sai Số (`04_modeling`)

- **Dữ liệu dự đoán chính thức (`5` mô hình chốt `kaggle_final`):** [predictions_oof.csv](../kaggle_final/delivery/results/predictions_oof.csv) và [sample_errors.csv](../kaggle_final/delivery/results/sample_errors.csv).
- **Dữ liệu dự đoán `[Lịch sử v1]` (đối chiếu phần bên dưới):** [train_oof_predictions.csv](../archive/legacy_local/results/train_oof_predictions.csv) (`1.454` dòng x `52` cột, `5-fold OOF`) và [test_predictions.csv](../archive/legacy_local/results/test_predictions.csv) (`364` dòng x `52` cột, Hold-out Test).
- **Lưu ý tái lập phiên bản `[Lịch sử v1]`:** Kết quả dự đoán vòng benchmark v1 xuất từ `best_params` trong [benchmark_metrics.csv](../archive/legacy_local/results/benchmark_metrics.csv) trên môi trường local (`sklearn 1.9.1`, `xgboost 3.4.1`, `lightgbm 4.7.0`). Toàn bộ nhóm Truyền thống, `RandomForest` và `LightGBM` khớp `0.0000` (hoặc `< 0.05` tỷ) với Kaggle (`sklearn 1.6.1`); riêng `HistGradientBoosting` và `XGBoost` có chênh lệch nhỏ `0.01 – 0.37` tỷ `MAE` do khác phiên bản thư viện.

---

## 1. Kết luận cốt lõi

**`MAE` cao (`6.89 – 8.92` tỷ trên Test) KHÔNG phải do mô hình sai đồng đều trên nhiều mẫu, và cũng KHÔNG phải chỉ do 1 mẫu duy nhất — mà bị kéo lên bởi nhóm `4% – 10%` bất động sản ngoại lai siêu sang (`> 100` tỷ VNĐ) luôn bị dự đoán hụt (underpredict).**

- Trên `2/3` thị trường đại trà (`<= 20` tỷ VNĐ, `242 / 364` căn Test = `66.48%`), mô hình tốt nhất (`LightGBM FS3_65`) đạt **`Median AE = 1.05` tỷ** (ở phân khúc `<= 10` tỷ) và **`2.35` tỷ** (ở `10 – 20` tỷ), sai số tương đối trung vị chỉ **`15.86% – 18.72%`**.
- Toàn bộ `50%` mẫu sai ít nhất chỉ đóng góp **`6.4%`** tổng sai số tuyệt đối (`AE`), trong khi **`Top 10%` (`36` căn tệ nhất) chiếm tới `59.1%` tổng sai số** (và `Top 1` chỉ chiếm `5.0%`).

---

## 2. Chỉ số tập trung sai số: `MAE` vs `Median AE` & `Top-K`

### 2.1. Trên tập Hold-out Test (`364` mẫu)

| Mô hình | `MAE` (`tỷ`) | `Median AE` (`tỷ`) | Tỷ lệ `MAE / MedAE` | `MedAPE` (`%`) | `Top 1` mẫu (`%` AE) | `Top 5` (`%` AE) | `Top 10` (`%` AE) | `Top 5%` (`18` mẫu) | `Top 10%` (`36` mẫu) | `50%` mẫu tốt nhất |
| :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`LightGBM (FS3_65)`** | **`6.89`** | **`2.20`** | `3.13x` | `18.1%` | `5.0%` (`125.9t`) | `21.4%` | `32.7%` | `44.3%` | `59.1%` | `6.4%` |
| **`Poly2_Core_Ridge (FS2_53)`** | `8.02` | `2.48` | `3.23x` | `20.7%` | `5.4%` (`158.4t`) | `19.4%` | `31.2%` | `43.0%` | `60.2%` | `7.0%` |
| `OLS (FS2_53)` | `8.51` | `2.31` | `3.68x` | `20.9%` | `6.3%` (`196.6t`) | `23.0%` | `37.3%` | `49.3%` | `64.9%` | `6.1%` |
| `OLS (FS1_32)` | `8.92` | `2.42` | `3.69x` | `21.9%` | `6.3%` (`204.2t`) | `22.0%` | `36.3%` | `48.2%` | `63.4%` | `6.1%` |

### 2.2. Trên tập Train `5-fold OOF` (`1.454` mẫu)

| Mô hình | `MAE` (`tỷ`) | `Median AE` (`tỷ`) | Tỷ lệ `MAE / MedAE` | `Top 1` mẫu (`%` AE) | `Top 5` (`%` AE) | `Top 1%` (`14` mẫu) | `Top 5%` (`72` mẫu) | `Top 10%` (`145` mẫu) |
| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **`LightGBM (FS3_65)`** | `8.70` | **`1.99`** | `4.37x` | `7.0%` (`888.8t`) | `16.5%` | `28.1%` | `54.1%` | `67.7%` |
| **`Poly2_Core_Ridge (FS2_53)`** | `8.90` | `2.10` | `4.23x` | **`3.0%`** (`388.8t`) | `13.2%` | `25.9%` | `52.6%` | `66.7%` |
| `OLS (FS2_53)` | `8.58` | `2.48` | `3.46x` | `5.5%` (`686.5t`) | `15.1%` | `25.6%` | `51.6%` | `65.2%` |
| `OLS (FS1_32)` | `9.02` | `2.57` | `3.51x` | `5.2%` (`678.3t`) | `14.5%` | `24.8%` | `50.4%` | `64.2%` |

---

## 3. Phân rã sai số theo phân khúc giá thực tế (Test `364` mẫu)

| Phân khúc giá | Số mẫu (`n`) | Tỷ lệ mẫu | `LGBM MAE` (`tỷ`) | `LGBM MedAE` (`tỷ`) | `LGBM MedAPE` | Tỷ trọng tổng AE (`LGBM`) | `Poly2 MAE` (`tỷ`) | Tỷ trọng tổng AE (`Poly2`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`<= 10` tỷ** | `153` | `42.03%` | **`1.56`** | **`1.05`** | `15.86%` | `9.49%` | `1.59` | `8.32%` |
| **`(10, 20]` tỷ** | `89` | `24.45%` | `3.55` | `2.35` | `18.72%` | `12.58%` | `3.63` | `11.09%` |
| `(20, 50]` tỷ | `76` | `20.88%` | `7.19` | `5.93` | `19.06%` | `21.77%` | `9.49` | `24.72%` |
| `(50, 100]` tỷ | `31` | `8.52%` | `14.99` | `12.20` | `18.01%` | `18.52%` | `19.31` | `20.52%` |
| **`> 100` tỷ** | `15` | **`4.12%`** | **`62.95`** | `48.58` | `37.37%` | **`37.63%`** | **`68.78`** | **`35.36%`** |

![Tập trung sai số (ECDF & Top mẫu sai nhất) trên 5 mô hình chốt (kaggle_final)](../figures/04_error_concentration_5_models.png)

![MAE theo phân khúc giá và đuôi >100 tỷ cho 5 mô hình chốt (kaggle_final)](../figures/05_tail_and_segment_mae_5_models.png)

---

## 4. Top `10` mẫu sai lệch lớn nhất trên Hold-out Test (`LightGBM FS3_65`)

Tất cả `9 / 10` căn sai nặng nhất đều thuộc nhóm `> 100` tỷ (`Biệt thự liền kề` hoặc `Nhà mặt phố` vị trí đắc địa tại Thủ Đức / Quận 1 / Tân Bình / Phú Nhuận) và **đều bị dự đoán thấp hơn thực tế rất nhiều**:

| Mã tin | Quận / Huyện | Loại BĐS | Diện tích (`m²`) | Giá thực (`tỷ`) | Dự đoán `LGBM` (`tỷ`) | Sai lệch `LGBM` (`tỷ`) | Dự đoán `Poly2` (`tỷ`) | Sai lệch `Poly2` (`tỷ`) |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `46123895` | Thành phố Thủ Đức | Biệt thự liền kề | `321.6` | `220.0` | `94.12` | **`125.88`** | `115.13` | `104.87` |
| `43272540` | Thành phố Thủ Đức | Biệt thự liền kề | `321.6` | `230.0` | `112.17` | **`117.83`** | `177.90` | `52.10` |
| `45972779` | Quận 1 | Biệt thự liền kề | `225.0` | `230.0` | `124.36` | **`105.64`** | `142.57` | `87.43` |
| `42249789` | Quận 1 | Nhà mặt phố | `305.0` | `300.0` | `194.49` | **`105.51`** | `141.63` | `158.37` |
| `45132201` | Thành phố Thủ Đức | Nhà mặt phố | `289.0` | `145.0` | `63.14` | `81.86` | `73.52` | `71.48` |
| `45314026` | Quận Tân Bình | Nhà mặt phố | `328.0` | `150.0` | `73.25` | `76.75` | `102.67` | `47.33` |
| `37995564` | Thành phố Thủ Đức | Biệt thự liền kề | `448.0` | `175.0` | `107.29` | `67.71` | `124.77` | `50.23` |
| `45951303` | Quận Phú Nhuận | Nhà mặt phố | `276.1` | `130.0` | `81.42` | `48.58` | `69.78` | `60.22` |
| `46324839` | Thành phố Thủ Đức | Biệt thự liền kề | `560.0` | `150.0` | `103.78` | `46.22` | `43.72` | `106.28` |
| `43727121` | Quận Bình Thạnh | Nhà mặt phố | `619.0` | `70.0` | `113.35` | `43.35` | `96.67` | `26.67` |

### 4.1. Nguyên nhân kỹ thuật ở đuôi `> 100` tỷ VNĐ

Trong `Top 10` mẫu sai lớn nhất của `LightGBM (FS3_65)` trên Hold-out Test, `9 / 10` căn thuộc nhóm `130 – 300` tỷ và đều bị dự đoán thấp hơn thực tế (ví dụ cùng `321.6 m²` tại Thủ Đức, mã `46123895` giá thực `220.0` tỷ chỉ được dự đoán `94.12` tỷ; mã `42249789` tại Quận 1 giá thực `300.0` tỷ dự đoán `194.49` tỷ). Có 2 nguyên nhân chính:

1. **Hạn chế về đặc trưng phân tách siêu sang:** Các biến cấu trúc hiện tại chưa tách hết giá trị thương hiệu tuyến đường, khu compound cao cấp (như khu Thảo Điền so với dự án thường cùng diện tích tại Thủ Đức), hay giá trị hợp đồng thuê thương mại ở phân khúc siêu sang.
2. **Hiệu ứng tối ưu hàm mất mát trên thang log (`log1p(gia_ty)`):** Huấn luyện bằng `squared_error` trên `log1p(gia_ty)` tương ứng với ước lượng trung bình nhân (geometric mean) khi quy đổi ngược bằng `expm1`, làm co dự đoán ở phần đuôi phải nặng (`> 100` tỷ).
