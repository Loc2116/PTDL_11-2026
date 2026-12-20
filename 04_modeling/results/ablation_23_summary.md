# Báo Cáo Thực Nghiệm Ablation `23` Đặc Trưng Mới (`04_modeling`)

- **Môi trường thực thi:** Chạy trọn vẹn trên Kaggle Kernel `kienvo134/ptdl-11-2026-ablation-23-features` (`CPU`, Dataset `kienvo134/ptdl-11-2026-splits`), tránh tải nặng trên máy cục bộ.
- **Mã nguồn & dữ liệu `[Lịch sử v1]`:** [feature_ablation_23.ipynb](../archive/v1_and_ablation/feature_ablation_23.ipynb), [tail_features.py](../tail_features.py), bảng tiểu nhóm & đa mô hình [ablation_23_metrics.csv](../archive/legacy_local/results/ablation_23_metrics.csv), bảng `LOO + Permutation` cũ [ablation_23_loo_perm.csv](../archive/legacy_local/results/ablation_23_loo_perm.csv).
- **Dữ liệu & Biểu đồ chính thức hiện hành (`kaggle_final` — `5` họ chốt):** [ablation_23_loo_perm.csv](../kaggle_final/delivery/results/ablation_23_loo_perm.csv), [influencers.csv](../kaggle_final/delivery/results/influencers.csv), và biểu đồ [06_ablation_and_influencers.png](../figures/06_ablation_and_influencers.png).

---

## 1. Kết luận cốt lõi

1. **Nhóm đặc trưng không gian OOF (`G3_KNN` + `G2_WardTE`) là động lực chính kéo `Test R²(tỷ)` và giảm `MAE(> 100 tỷ)`:**
   - Trong `6` tiểu nhóm, **`G2_WardTE`** (`2` biến) cho độ cải thiện đồng nhất nhất trên `CV5` lẫn `Test` ở cả 3 họ mô hình (`LightGBM`, `XGB_Tweedie15`, `Poly2_Ridge`).
   - **`G3_KNN`** (`5` biến) đóng vai trò quyết định ở phân khúc đuôi `> 100` tỷ: thêm riêng `G3_KNN` kéo `Test MAE(>100 tỷ)` từ `62.11` xuống `45.88` tỷ (`LightGBM`), và rút riêng `G3_KNN` khỏi `FS4_88` khiến `Test MAE(>100)` bật ngược lên `59.79` tỷ.
2. **Xếp hạng từng biến trong `23` đặc trưng (Tầng 2 — `LOO + Permutation` trên `LightGBM`):**
   - **Biến giá trị cao nhất:** `oof_knn5_same_type_log_pm2` (xáo biến này làm `OOF MAE` tăng `+1.480` tỷ, `Test MAE` tăng `+2.286` tỷ, `OOF R²` sụt `0.0401`), đứng sau là `oof_ward_te_log_pm2` (`+0.455` tỷ `OOF MAE`), `oof_knn5_log_pm2` (`+0.342` tỷ), `has_basement` (`+0.308` tỷ), `oof_knn15_log_pm2` (`+0.166` tỷ), `log_dtsd_m2` (`+0.152` tỷ), và `oof_dist_wealth_cluster_km` (bỏ ra làm `CV MAE(>100)` tăng `+1.754` tỷ).
3. **Sàng lọc thuần `CV5` (`FS4_Pruned = 22/23` biến mới):**
   - Duy nhất **`oof_dcl_tier`** (`5` bậc rời rạc `1..5` của `In-District Cluster`) làm giảm chất lượng `CV5` (`LOO delta CV R² = -0.00156`, `Perm OOF MAE = -0.0033` tỷ) do trùng lặp thông tin nhưng thô hơn `oof_dcl_te_log_pm2` liên tục.
   - Loại bỏ `oof_dcl_tier` giúp **`LightGBM`** tăng `CV5 R²(log)` (`0.9019 -> 0.9035`), giảm `Test MAE(>100)` (`48.84 -> 46.85` tỷ), tăng `Test R²(tỷ)` (`0.8663 -> 0.8723`); và giúp **`XGB_Tweedie15`** đạt **`Test MAE = 5.71` tỷ**, **`Test MAE(>100) = 45.55` tỷ**, **`Test R²(log) = 0.9207`**, **`Test R²(tỷ) = 0.8764`**.

---

## 2. Kết quả Tầng 1: Ablation theo `6` tiểu nhóm (`LightGBM log1p`)

| Thử nghiệm | Số biến mới | `CV5 R²(log)` | `CV5 MAE(tỷ)` | `CV5 MAE(>100)` | `Test R²(log)` | `MedAPE(<=20)` | `Test MAE(>100)` | `Test MAE(tỷ)` | `Test R²(tỷ)` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Baseline_FS3_65` | `0` | `0.8898` | `8.86` | `96.97` | `0.9045` | `17.90%` | `62.11` | `6.94` | `0.8207` |
| `Full_FS4_88` | `23` | `0.9019` | `8.40` | `91.60` | `0.9174` | `15.44%` | `48.84` | `6.13` | `0.8663` |
| **`Pruned_FS4_CVOnly`** *(bỏ `oof_dcl_tier`)* | `22` | **`0.9035`** | **`8.38`** | `91.79` | `0.9166` | `16.19%` | `46.85` | `6.15` | `0.8723` |
| `Add_G1_Cluster` | `3` | `0.8927` | `8.75` | `93.73` | `0.9060` | `16.31%` | `62.19` | `6.86` | `0.8280` |
| `Drop_G1_Cluster` | `20` | `0.9016` | `8.48` | `93.48` | **`0.9212`** | `16.17%` | `43.64` | `5.82` | `0.8830` |
| `Add_G2_WardTE` | `2` | `0.9000` | `8.51` | `94.98` | `0.9114` | `17.57%` | `63.24` | `6.62` | `0.8211` |
| `Drop_G2_WardTE` | `21` | `0.8990` | `8.39` | `92.47` | `0.9153` | `15.84%` | `43.70` | `6.01` | `0.8816` |
| `Add_G3_KNN` | `5` | `0.8921` | `8.62` | `95.67` | `0.9068` | `16.92%` | `45.88` | `6.27` | `0.8751` |
| `Drop_G3_KNN` | `18` | `0.9054` | `8.35` | `90.22` | `0.9125` | `16.83%` | `59.79` | `6.76` | `0.8184` |
| `Add_G4_TextStruct` | `7` | `0.8944` | `8.49` | `88.87` | `0.9047` | `17.08%` | `65.82` | `7.11` | `0.8048` |
| `Drop_G4_TextStruct` | `16` | `0.9005` | `8.35` | `91.87` | `0.9187` | `16.75%` | **`41.63`** | **`5.72`** | **`0.8904`** |
| `Add_G5_TextDTSD` | `3` | `0.8937` | `8.78` | `95.85` | `0.9046` | `17.78%` | `56.87` | `6.80` | `0.8373` |
| `Drop_G5_TextDTSD` | `20` | `0.9015` | `8.50` | `93.14` | `0.9167` | `16.43%` | `50.05` | `6.02` | `0.8650` |
| `Add_G6_TextHDT` | `3` | `0.8914` | `8.76` | `94.61` | `0.9023` | `17.08%` | `64.99` | `7.01` | `0.8144` |
| `Drop_G6_TextHDT` | `20` | `0.9027` | `8.48` | `93.14` | `0.9176` | `16.66%` | `42.92` | `5.76` | `0.8884` |

- **Lưu ý phân biệt `CV5` và `Test` ở nhóm `Text`:** Trên `CV5` (`1.454` mẫu), cả `G4_TextStruct`, `G5_TextDTSD`, `G6_TextHDT` đều đóng góp dương (`Add_G4_TextStruct` giảm `CV MAE(>100)` mạnh nhất `96.97 -> 88.87`), và hợp nhất giúp `MedAPE(<=20)` hạ xuống `15.44%`. Tuy nhiên khi rút `G4_TextStruct` hoặc `G6_TextHDT` trên tập Test (`15` mẫu `> 100` tỷ), `LightGBM` đạt `Test MAE` thấp hơn (`5.72 – 5.76` tỷ) do giảm nhiễu phân nhánh của các cờ nhị phân thưa.

![Đóng góp đặc trưng FS4 và Permutation Importance của LGBM_Tweedie FS4 (kaggle_final)](../figures/06_ablation_and_influencers.png)

---

## 3. Kết quả Tầng 2: `LOO` & `Permutation Importance` (`23` biến lẻ)

*(Giá trị dương `+` nghĩa là biến đó **có ích**: bỏ hoặc xáo biến đó làm tăng MAE / giảm `R²`.)*

| Hạng | Đặc trưng | Nhóm | `LOO ΔCV R²(log)` | `LOO ΔCV MAE(tỷ)` | `LOO ΔCV MAE(>100)` | `OOF Perm ΔMAE(tỷ)` | `OOF Perm ΔR²(log)` | `Test Perm ΔMAE(tỷ)` |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `oof_knn5_same_type_log_pm2` | `G3_KNN` | `+0.00109` | **`+0.1666`** | `+1.551` | **`+1.4802`** | **`+0.04006`** | **`+2.2858`** |
| `2` | `oof_ward_te_log_pm2` | `G2_WardTE` | **`+0.00237`** | `+0.0884` | `+1.413` | `+0.4549` | `+0.01345` | `+0.5789` |
| `3` | `oof_knn5_log_pm2` | `G3_KNN` | `-0.00040` | `+0.0382` | `+0.693` | `+0.3423` | `+0.00383` | `+0.1930` |
| `4` | `has_basement` | `G4_TextStruct` | `+0.00056` | `+0.0130` | `+1.067` | `+0.3077` | `+0.00496` | `+0.1018` |
| `5` | `oof_knn15_log_pm2` | `G3_KNN` | `+0.00126` | `+0.0936` | `+0.189` | `+0.1656` | `+0.00264` | `+0.4756` |
| `6` | `log_dtsd_m2` | `G5_TextDTSD` | `+0.00088` | `-0.0377` | `+0.125` | `+0.1517` | `+0.00237` | `+0.1818` |
| `7` | `oof_dist_wealth_cluster_km` | `G1_Cluster` | `+0.00004` | `+0.0313` | **`+1.754`** | `+0.0794` | `+0.00168` | `+0.0501` |
| `8` | `oof_subdist_te_log_pm2` | `G2_WardTE` | `+0.00044` | `+0.0211` | `+0.189` | `+0.0455` | `+0.00116` | `+0.0229` |
| `9` | `is_corner_2mt` | `G4_TextStruct` | `+0.00013` | `+0.0159` | `+0.537` | `+0.0454` | `+0.00032` | `+0.0127` |
| `10` | `oof_dcl_te_log_pm2` | `G1_Cluster` | `-0.00053` | `+0.0516` | `+1.249` | `+0.0450` | `+0.00086` | `+0.0645` |
| `11` | `oof_knn1_dist_km` | `G3_KNN` | `+0.00191` | `+0.0720` | `+0.065` | `+0.0363` | `+0.00114` | `+0.0130` |
| `12` | `so_ham` | `G4_TextStruct` | `+0.00056` | `+0.0130` | `+1.067` | `+0.0360` | `+0.00032` | `-0.0429` |
| `13` | `log_hdt_trieu_thang` | `G6_TextHDT` | `+0.00082` | `-0.0344` | `+0.137` | `+0.0330` | `+0.00169` | `+0.0349` |
| `14` | `oof_knn5_log1p_price` | `G3_KNN` | `+0.00025` | `+0.0620` | `+0.820` | `+0.0205` | `-0.00020` | `+0.0874` |
| `15` | `has_elevator` | `G4_TextStruct` | `+0.00187` | `+0.0544` | `+0.645` | `+0.0192` | `+0.00116` | `+0.0343` |
| `16` | `log_floor_area_ratio` | `G5_TextDTSD` | `+0.00064` | `-0.0135` | `+0.074` | `+0.0157` | `+0.00013` | `-0.0191` |
| `17` | `has_compound_luxury` | `G4_TextStruct` | `+0.00082` | `+0.0387` | `+0.987` | `+0.0135` | `+0.00020` | `-0.0101` |
| `18` | `has_building_kw` | `G4_TextStruct` | `+0.00140` | `+0.0731` | `+1.708` | `+0.0054` | `+0.00097` | `+0.0171` |
| `19` | `has_hdt` | `G6_TextHDT` | `+0.00102` | `+0.0025` | `+0.344` | `+0.0007` | `+0.00008` | `-0.0060` |
| `20` | `dtsd_missing` | `G5_TextDTSD` | `+0.00057` | `+0.0270` | `+0.588` | `+0.0007` | `+0.00006` | `-0.0226` |
| `21` | `hdt_missing` | `G6_TextHDT` | `+0.00091` | `+0.0001` | `+0.341` | `+0.0004` | `+0.00003` | `+0.0043` |
| `22` | `has_partial_thocu` | `G4_TextStruct` | `+0.00091` | `+0.0416` | `+0.904` | `-0.0000` | `-0.00000` | `0.0000` |
| **`23`** | **`oof_dcl_tier`** *(bị loại)* | `G1_Cluster` | **`-0.00156`** | **`-0.0212`** | `+0.190` | **`-0.0033`** | **`-0.00012`** | `+0.0007` |

---

## 4. Kiểm chứng chéo đa mô hình (`LightGBM`, `XGB_Tweedie15`, `Poly2_Ridge`)

| Mô hình | Bộ biến | Số biến mới | `CV5 R²(log)` | `CV5 MAE(tỷ)` | `Test R²(log)` | `MedAPE(<=20)` | `Test MAE(>100)` | `Test MAE(tỷ)` | `Test R²(tỷ)` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LightGBM` | `Baseline_FS3_65` | `0` | `0.8898` | `8.86` | `0.9045` | `17.90%` | `62.11` | `6.94` | `0.8207` |
| `LightGBM` | `Full_FS4_88` | `23` | `0.9019` | `8.40` | `0.9174` | `15.44%` | `48.84` | `6.13` | `0.8663` |
| `LightGBM` | **`Pruned_FS4_CVOnly`** | `22` | **`0.9035`** | **`8.38`** | `0.9166` | `16.19%` | **`46.85`** | `6.15` | **`0.8723`** |
| `XGB_Tweedie15` | `Baseline_FS3_65` | `0` | `0.8915` | `8.47` | `0.8999` | `17.71%` | `57.20` | `6.74` | `0.8389` |
| `XGB_Tweedie15` | `Full_FS4_88` | `23` | `0.9030` | `8.30` | `0.9183` | `15.49%` | `48.60` | `5.87` | `0.8593` |
| `XGB_Tweedie15` | **`Pruned_FS4_CVOnly`** | `22` | `0.9015` | `8.48` | **`0.9207`** | `16.25%` | **`45.55`** | **`5.71`** | **`0.8764`** |
| `Poly2_Ridge` | `Baseline_FS3_65` | `0` | `0.8916` | `8.66` | `0.8847` | `19.10%` | `71.45` | `8.12` | `0.7478` |
| `Poly2_Ridge` | `Full_FS4_88` | `23` | `0.9015` | `9.09` | `0.9130` | `17.93%` | `56.76` | `6.79` | `0.7539` |
| `Poly2_Ridge` | `Pruned_FS4_CVOnly` | `22` | `0.9017` | `9.07` | `0.9132` | `17.87%` | `57.03` | `6.81` | `0.7529` |
