# Tổng Kết Thực Nghiệm Khắc Phục Sai Số Đuôi `> 100` Tỷ VNĐ (`04_modeling`)

- **Module đặc trưng mới:** [tail_features.py](../tail_features.py) (bổ sung `13` biến cấu trúc trích từ text sạch rò rỉ giá và `10` biến cụm không gian theo quận / `Ward TE` / `Haversine KNN` tính chặt trong từng fold OOF).
- **Notebook thực nghiệm `[Lịch sử]`:** [tail_improvement.ipynb](../archive/v1_and_ablation/tail_improvement.ipynb) (`21` lượt đối chứng trên cùng bộ chia cố định [train_processed.csv](../../data/splits/train_processed.csv) `1.454` mẫu và [test_processed.csv](../../data/splits/test_processed.csv) `364` mẫu, `KFold(n_splits=5, shuffle=True, random_state=42)`).
- **Dữ liệu kết quả `[Lịch sử vòng tail]`:** [tail_improvement_metrics.csv](../archive/legacy_local/results/tail_improvement_metrics.csv), [tail_improvement_test_predictions.csv](../archive/legacy_local/results/tail_improvement_test_predictions.csv).
- **Dữ liệu & Biểu đồ chính thức hiện hành (`5` họ chốt `kaggle_final`):** [tail_test.csv](../kaggle_final/delivery/results/tail_test.csv), [errors_segment.csv](../kaggle_final/delivery/results/errors_segment.csv), và biểu đồ [05_tail_and_segment_mae_5_models.png](../figures/05_tail_and_segment_mae_5_models.png).

---

## 1. Kết luận tổng quan

1. **Nguyên nhân (1) đóng góp mức cải thiện lớn nhất và trực diện nhất:** Riêng nhóm `In-District Spatial KMeans + Ward TE + Haversine KNN` (`FS3+Spatial_75`) giúp `LightGBM` giảm `Test MAE` từ `6.94` xuống **`5.73` tỷ VNĐ** (`-17.4%`), giảm **`MAE(> 100 tỷ)` từ `62.11` xuống `44.81` tỷ (`-27.8%`)**, đẩy `Test R²(tỷ)` từ `0.8207` lên **`0.8880`**, và `Test R²(log1p)` từ `0.9045` lên **`0.9165`**, đồng thời vẫn kéo `MedAPE(<= 20 tỷ)` từ `17.90%` xuống `16.68%`.
2. **Hiệu quả trên tập `CV5` vs `Hold-out Test`:** Khi gộp cả `Text + In-District Spatial/KNN` (`FS4_88`), độ ổn định trên `5-fold CV` cao hơn rõ rệt (`CV R²(log) = 0.9037`, `CV MAE = 8.35`, `CV MAE(>100 tỷ) = 91.34` so với `0.8976 / 8.52 / 95.21` của `FS3+Spatial`), đồng thời kéo **`MedAPE(<= 20 tỷ)` trên Test xuống `15.03%`**.
3. **Ở Nguyên nhân (2) — Đánh giá `3` nhánh đối chứng:**
   - **Nhánh C (`Stack_LogRidge_FS4` & `RegimeBlend_Log_GammaPoly2`) và Nhánh B (`XGB_FS4_Tweedie15` / `LGBM_FS4_Gamma`) thắng thế rõ rệt về độ cân bằng đa mục tiêu:**
     - `Stack_LogRidge_FS4`: đạt `Test R²(log1p)` cao nhất (**`0.9257`**), `CV5 R²(log) = 0.9140`, `CV5 MAE = 7.49` tỷ, `CV5 MAE(> 100 tỷ) = 74.88` tỷ, `Test MedAPE(<= 20 tỷ) = 15.48%`, `Test MAE(<= 20 tỷ) = 1.94` tỷ, `Test MAE = 6.01` tỷ.
     - `XGB_FS4_Tweedie15` (mô hình đơn tốt nhất nhánh log-link trên giá gốc): `Test R²(log1p) = 0.9194`, `MedAPE(<= 20 tỷ) = 15.44%`, `Test MAE(> 100 tỷ) = 45.63` tỷ, `Test MAE = 5.83` tỷ, `Test RMSE = 13.30` tỷ, `Test R²(tỷ) = 0.8835`.
     - `RegimeBlend_Log_GammaPoly2`: đạt **`MedAPE(<= 20 tỷ)` tốt nhất toàn thực nghiệm (`14.69%`)**, đồng thời giữ `Test MAE(> 100 tỷ) = 45.45` tỷ và `Test MAE = 6.01` tỷ.
   - **Nhánh A (`TailBinSmear` / `IsoTailSmear` sau `FS4`) không hiệu quả khi chồng lên `FS4`:** Do `FS4` đã xử lý phần lớn lỗi thiếu hụt ở khu siêu sang (`Saroma Sala` tăng từ `109.44` lên `219.73` tỷ), việc nhân thêm hệ số Smearing `> 1.0` ở đuôi gây **dự đoán vống (`262.56 – 270.37` tỷ cho căn `220` tỷ)** và làm `Test MAE` tăng ngược từ `6.10` lên `6.48 – 6.57` tỷ.

---

## 2. Bảng đối chứng chi tiết các phương án (`21` thực nghiệm)

| Nhánh | Thử nghiệm | Tập biến | `CV5 R²(log)` | `CV5 MAE(tỷ)` | `CV5 MAE(>100)` | `Test R²(log)` | `MedAPE(<=20)` | `Test MAE(>100)` | `Test MAE(tỷ)` | `Test RMSE(tỷ)` | `Test R²(tỷ)` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `Poly2_Ridge_Base` | `FS2_53` | `0.8911` | `8.90` | `95.26` | `0.8854` | `19.84%` | `68.78` | `8.02` | `18.88` | `0.7651` |
| **Baseline** | `LightGBM_Base` | `FS3_65` | `0.8898` | `8.86` | `96.97` | `0.9045` | `17.90%` | `62.11` | `6.94` | `16.50` | `0.8207` |
| **Cause 1** | `LightGBM_Text` | `FS3+Text_78` | `0.8956` | `8.69` | `94.02` | `0.9043` | `16.02%` | `62.20` | `7.13` | `17.01` | `0.8094` |
| **Cause 1** | **`LightGBM_Spatial`** | `FS3+Spatial_75` | `0.8976` | `8.52` | `95.21` | `0.9165` | `16.68%` | **`44.81`** | **`5.73`** | **`13.04`** | **`0.8880`** |
| **Cause 1** | `LightGBM_FS4` | `FS4_88` | `0.9037` | `8.35` | `91.34` | `0.9158` | `15.03%` | `45.89` | `6.10` | `14.39` | `0.8635` |
| **Cause 1** | `XGBoost_FS4` | `FS4_88` | `0.9033` | `8.15` | `87.25` | `0.9196` | `16.58%` | `51.00` | `6.08` | `14.00` | `0.8708` |
| **Cause 1** | `Poly2_Ridge_FS4` | `FS4_88` | `0.9023` | `9.05` | `106.12` | `0.9131` | `17.76%` | `56.05` | `6.75` | `19.14` | `0.7587` |
| **Nhánh A** | `LightGBM_FS4_GlobalDuan` | `FS4_88` | `0.9010` | `8.44` | `88.60` | `0.9137` | `17.33%` | **`44.20`** | `6.15` | `13.94` | `0.8719` |
| **Nhánh A** | `LightGBM_FS4_TailBinSmear` | `FS4_88` | `0.8998` | `8.82` | `86.85` | `0.9146` | `15.03%` | `44.96` | `6.48` | `13.92` | `0.8723` |
| **Nhánh A** | `LightGBM_FS4_IsoTailSmear` | `FS4_88` | `0.9000` | `8.86` | `88.35` | `0.9141` | `15.03%` | `46.90` | `6.57` | `14.17` | `0.8676` |
| **Nhánh B** | `LGBM_FS4_Tweedie15` | `FS4_88` | `0.9056` | `8.34` | `92.01` | `0.9192` | `15.61%` | `47.93` | `6.10` | `14.23` | `0.8665` |
| **Nhánh B** | `LGBM_FS4_Gamma` | `FS4_88` | `0.9026` | `8.39` | `92.45` | `0.9169` | `17.02%` | `44.35` | `5.97` | `14.10` | `0.8690` |
| **Nhánh B** | **`XGB_FS4_Tweedie15`** | `FS4_88` | `0.9020` | `8.20` | `86.35` | `0.9194` | `15.44%` | `45.63` | **`5.83`** | **`13.30`** | **`0.8835`** |
| **Nhánh C** | `Stack_NNLS_FS4` | `FS4_88` | `0.9120` | `7.51` | **`72.61`** | `0.9225` | `17.16%` | `47.86` | `6.14` | `14.76` | `0.8565` |
| **Nhánh C** | **`Stack_LogRidge_FS4`** | `FS4_88` | **`0.9140`** | **`7.49`** | `74.88` | **`0.9257`** | `15.48%` | `46.65` | `6.01` | `14.08` | `0.8693` |
| **Nhánh C** | **`RegimeBlend_Log_GammaPoly2`** | `FS4_88` | `0.9090` | `7.76` | `79.86` | `0.9191` | **`14.69%`** | `45.45` | `6.01` | `13.94` | `0.8719` |

*(Ghi chú: 5 mô hình còn lại trong `tail_improvement_metrics.csv` gồm `LightGBM_FS4_Reg`, `HistGB_FS4`, `LGBM_FS4_Tweedie12`, `LGBM_FS4_Tweedie18`, `Stack_LogRidge_IsoTail` đạt kết quả trung gian nằm trong cùng xu hướng.)*

![Biểu đồ đối chứng MAE phân khúc và đuôi trên 100 tỷ cho 5 mô hình chốt (kaggle_final)](../figures/05_tail_and_segment_mae_5_models.png)

---

## 3. Tác động thực tế lên các mẫu ngoại lai `Top 10` tệ nhất

So sánh giữa `LightGBM_Base (FS3_65)` và `LightGBM_Spatial (FS3+Spatial_75)` trên Hold-out Test:

| Mã tin | Địa bàn / Tài sản | Diện tích (`m²`) | Giá thực (`tỷ`) | `Base_FS3` (`tỷ`) | `LightGBM_Spatial` (`tỷ`) | `AE Base` -> `AE Mới` (`tỷ`) |
| :---: | :--- | ---: | ---: | ---: | ---: | :---: |
| `43272540` | Thủ Đức (`Saroma Sala Thủ Thiêm`) | `321.6` | `230.0` | `118.68` | **`236.25`** | `111.32` -> **`6.25`** |
| `46123895` | Thủ Đức (`Saroma Sala Thủ Thiêm`) | `321.6` | `220.0` | `109.44` | **`212.56`** | `110.56` -> **`7.44`** |
| `37995564` | Thủ Đức (`Mystery Villas`) | `448.0` | `175.0` | `99.19` | **`176.09`** | `75.81` -> **`1.09`** |
| `42249789` | Quận 1 (`Bùi Thị Xuân` 2MT) | `305.0` | `300.0` | `193.57` | `218.70` | `106.43` -> `81.30` |
| `45972779` | Quận 1 (`Vinhomes Ba Son`) | `225.0` | `230.0` | `138.76` | `148.60` | `91.24` -> `81.40` |
| `45314026` | Tân Bình (`MT Bạch Đằng`) | `328.0` | `150.0` | `69.97` | `88.98` | `80.03` -> `61.02` |
| `45951303` | Phú Nhuận (`MT Nguyễn Văn Trỗi`) | `276.1` | `130.0` | `81.63` | `93.87` | `48.37` -> `36.13` |
| `46345705` | Thành phố Thủ Đức *(cảnh báo overpredict)* | `252.0` | `50.0` | `96.44` | `70.91` | `46.44` -> `20.91` |
| `45132201` | Thủ Đức (`Thạnh Mỹ Lợi`, Hầm 7T, HĐT) | `289.0` | `145.0` | `66.66` | `63.62` | `78.34` -> `81.38` |
| `46324839` | Thủ Đức (`The Rivus Long Bình`, `560 m²`) | `560.0` | `150.0` | `81.07` | `65.10` | `68.93` -> `84.90` |

### Giới hạn còn lại & Khuyến nghị lựa chọn
- **Tại sao `45132201` và `46324839` chưa cải thiện:** `The Rivus` (`46324839`) là dinh thự siêu sang nằm ở vùng Long Bình (`Thủ Đức__C1`, mặt bằng chung `147.7` tr/m²) nên không có láng giềng `> 150` tỷ xung quanh; tương tự `45132201` là tòa nhà thương mại quy mô lớn nằm xen vùng nhà phố trung bình Thạnh Mỹ Lợi (`163.7` tr/m²). Với các tài sản "lạc cụm" theo tọa độ, sai số còn lại phản ánh phần đặc thù không gian chưa có nguồn dữ liệu định giá dự án độc lập.
- **Lựa chọn khuyến nghị theo mục tiêu sử dụng:**
  - Nếu cần **1 mô hình đơn cân bằng tốt nhất trên cả `CV5` lẫn `Hold-out Test`:** Chọn **`XGB_FS4_Tweedie15`** (`Test R²(log) = 0.9194`, `MedAPE(<=20 tỷ) = 15.44%`, `Test MAE = 5.83` tỷ, `Test MAE(>100 tỷ) = 45.63` tỷ, `Test R²(tỷ) = 0.8835`).
  - Nếu cần **tối ưu ổn định nhất trên `5-fold CV` & `Test R²(log)`:** Chọn **`Stack_LogRidge_FS4`** (`CV5 R²(log) = 0.9140`, `Test R²(log) = 0.9257`, `MedAPE(<=20 tỷ) = 15.48%`, `CV5 MAE = 7.49` tỷ) hoặc **`RegimeBlend_Log_GammaPoly2`** (`MedAPE(<=20 tỷ) = 14.69%`, `Test MAE = 6.01` tỷ).
  - Nếu cần **giải pháp gọn nhất bằng cây thuần `log1p` trên `FS3`:** Dùng **`LightGBM_Spatial` (`FS3+Spatial_75`)** (`Test MAE = 5.73` tỷ, `Test MAE(>100 tỷ) = 44.81` tỷ, `Test R²(tỷ) = 0.8880`).
