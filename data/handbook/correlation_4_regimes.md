# So Sánh Tương Quan 4 Dạng Biến Đổi Với Nhãn Giá (`gia_ty`)

Tài liệu này trình bày hệ số tương quan giữa các đặc trưng với biến mục tiêu `gia_ty` qua **4 tổ hợp biến đổi `np.log1p`** trên **`1.454` mẫu tập Train** ([train_processed.csv](../splits/train_processed.csv)) để chọn phép biến đổi phù hợp mà không gây rò rỉ dữ liệu Test:

1. **Chưa log - Chưa log:** `corr(X, gia_ty)`
2. **Chưa log - Log:** `corr(X, log1p(gia_ty))`
3. **Log - Chưa log:** `corr(log1p(X), gia_ty)`
4. **Log - Log:** `corr(log1p(X), log1p(gia_ty))`

*(Ghi chú toán học: Tương quan **Spearman** bất biến qua mọi phép biến đổi đơn điệu `np.log1p` nên chỉ có một giá trị duy nhất cho mỗi biến. Đối với các biến nhị phân `0/1` và One-Hot, `np.log1p(x)` chỉ nhân tuyến tính với `ln(2)` nên hệ số Pearson giữa `X` và `log1p(X)` giống nhau hoàn toàn.)*

---

## 1. Bảng tổng hợp `20` biến định lượng / thứ tự không âm (`nunique > 2`, `min >= 0`)

*(Sắp xếp giảm dần theo giá trị tuyệt đối tương quan Pearson mạnh nhất trong 4 dạng; riêng `dist_cbd_km` khi qua `log1p` chính là cột `log_dist_cbd` đã tạo trong `clean_listings_spatial.csv`.)*

| Biến đặc trưng (`X`) | Chưa log - Chưa log | Chưa log - Log | Log - Chưa log | Log - Log | Spearman (`rho`) | Dạng tốt nhất (`max |r|`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `dien_tich_m2` | `+0.5426` | `+0.5992` | `+0.5254` | **`+0.7924`** | `+0.7830` | **`log - log`** |
| `duong_vao_m` | `+0.2997` | `+0.5313` | `+0.3232` | **`+0.6095`** | `+0.6610` | **`log - log`** |
| `mat_tien_m` | `+0.3458` | `+0.4040` | `+0.3719` | **`+0.5190`** | `+0.5743` | **`log - log`** |
| `so_wc` | `+0.1602` | `+0.3160` | `+0.2008` | **`+0.4332`** | `+0.5278` | **`log - log`** |
| `so_tang` | `+0.3480` | **`+0.4274`** | `+0.2552` | `+0.3793` | `+0.3817` | **`chưa log - log`** |
| `dist_metro_km` | `-0.1565` | `-0.2424` | `-0.2625` | **`-0.3778`** | `-0.3765` | **`log - log`** |
| `so_phong_ngu` | `+0.1159` | `+0.2614` | `+0.1391` | **`+0.3503`** | `+0.4245` | **`log - log`** |
| `metro_proximity_2km` | `+0.2748` | `+0.3124` | `+0.2791` | **`+0.3155`** | `+0.2680` | **`log - log`** |
| `dist_cbd_km` *(`log_dist_cbd`)* | `-0.1486` | `-0.1915` | `-0.2375` | **`-0.2990`** | `-0.2905` | **`log - log`** |
| `dist_cbd_road_km` | `-0.1474` | `-0.1879` | `-0.2336` | **`-0.2927`** | `-0.2820` | **`log - log`** |
| `heritage_count_1km` | **`+0.2901`** | `+0.2745` | `+0.2236` | `+0.2178` | `+0.1261` | **`chưa log - chưa log`** |
| `duration_cbd_min` | `-0.1367` | `-0.1715` | `-0.2290` | **`-0.2897`** | `-0.2954` | **`log - log`** |
| `bus_stops_500m` | `+0.1720` | **`+0.2020`** | `+0.1327` | `+0.1562` | `+0.1506` | **`chưa log - log`** |
| `flood_score_1km` | `+0.1635` | **`+0.1857`** | `+0.1540` | `+0.1710` | `+0.1368` | **`chưa log - log`** |
| `dist_chronic_flood_m` | `-0.0483` | `-0.0546` | `-0.0972` | **`-0.1365`** | `-0.1314` | **`log - log`** |
| `dist_bus_m` | `-0.1017` | **`-0.1353`** | `-0.1047` | `-0.1276` | `-0.1368` | **`chưa log - log`** |
| `dist_heritage_km` | `-0.1069` | `-0.1185` | `-0.1256` | **`-0.1262`** | `-0.1024` | **`log - log`** |
| `dist_major_road_m` | `-0.0879` | `-0.0851` | `-0.0946` | **`-0.1187`** | `-0.1254` | **`log - log`** |
| `dist_water_m` | `-0.0458` | **`-0.0900`** | `-0.0387` | `-0.0885` | `-0.1414` | **`chưa log - log`** |
| `loai_tin_ord` | `+0.0331` | `+0.0621` | `+0.0424` | **`+0.0757`** | `+0.0881` | **`log - log`** |

### Tổng kết phân bố theo dạng tối ưu (`20` biến)
- **`log - log` (`14 / 20` biến):** Áp đảo ở các biến **kích thước tài sản** (`dien_tich_m2`, `duong_vao_m`, `mat_tien_m`, `so_wc`, `so_phong_ngu`) và **khoảng cách địa lý** (`dist_metro_km`, `dist_cbd_km`, `dist_cbd_road_km`, `duration_cbd_min`, `dist_chronic_flood_m`, `dist_heritage_km`, `dist_major_road_m`).
- **`chưa log - log` (`5 / 20` biến):** Phù hợp hơn với số tầng (`so_tang`: `+0.4274` vs `+0.3793`) và các biến đếm mật độ/khoảng cách gần (`bus_stops_500m`, `flood_score_1km`, `dist_bus_m`, `dist_water_m`).
- **`chưa log - chưa log` (`1 / 20` biến):** Chỉ có `heritage_count_1km` (`+0.2901` với giá gốc do hiệu ứng tập trung di tích ở phân khúc siêu cao trung tâm Quận 1).
- **`log - chưa log` (`0 / 20` biến):** Không có biến nào đạt đỉnh ở dạng này; việc log-hóa `X` mà giữ `gia_ty` chưa log luôn kém hơn `log - log` (ví dụ `dien_tich_m2` tụt xuống `+0.5254`).

---

## 2. Tọa độ địa lý & Cao độ địa hình (`Latitude`, `Longitude`, `elevation_m`)

| Biến đặc trưng | Chưa log - Chưa log | Chưa log - Log | Log - Chưa log | Log - Log | Spearman (`rho`) | Ghi chú |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Longitude` | `+0.0665` | `+0.1849` | `+0.0666` | **`+0.1850`** | `+0.2242` | Độ biến thiên hẹp nên log `X` hầu như không đổi |
| `Latitude` | `-0.0295` | **`-0.0662`** | `-0.0290` | `-0.0655` | `-0.0809` | Phù hợp giữ nguyên thang tọa độ |
| `elevation_m` | **`+0.0409`** | `+0.0022` | `N/A` | `N/A` | `-0.0028` | Có giá trị âm (`min = -18.0 m`), không áp `log1p` trực tiếp |

---

## 3. Biến nhị phân, cờ thiếu (`*_missing`) & One-Hot (`log1p(0/1)` bất biến)

Với các biến `0/1`, `chưa log - log` đồng nhất với `log - log`, và `chưa log - chưa log` đồng nhất với `log - chưa log`. Bảng dưới đây cho thấy việc log-hóa nhãn `gia_ty` làm tăng mạnh hệ số tương quan tuyến tính trên hầu hết các phân khúc:

| Biến nhị phân / One-Hot | `corr(X, gia_ty)` *(chưa log Y)* | `corr(X, log1p(gia_ty))` *(log Y)* | Spearman (`rho`) |
| :--- | ---: | ---: | ---: |
| `loai_bds_Nhà riêng` | `-0.3095` | **`-0.6018`** | `-0.6411` |
| `loai_bds_Nhà mặt phố` | `+0.2232` | **`+0.3747`** | `+0.3843` |
| `so_phong_ngu_missing` | `+0.2051` | **`+0.3391`** | `+0.3433` |
| `so_wc_missing` | `+0.1846` | **`+0.3211`** | `+0.3302` |
| `loai_bds_Biệt thự liền kề` | `+0.1327` | **`+0.3137`** | `+0.3464` |
| `near_metro_2km` | `+0.2657` | **`+0.3010`** | `+0.2607` |
| `hem_xe_hoi` | `-0.1710` | **`-0.2909`** | `-0.2911` |
| `duong_vao_m_missing` | `+0.1282` | **`+0.2095`** | `+0.1964` |
| `phap_ly_nhom_Sổ đỏ/Sổ hồng` | `-0.0695` | **`-0.1329`** | `-0.1393` |
| `phap_ly_missing` / `phap_ly_nhom_Chưa rõ` | `+0.0804` | **`+0.1279`** | `+0.1187` |
| `mat_tien_m_missing` | `+0.0909` | **`+0.1208`** | `+0.1050` |
| `noi_that_missing` / `noi_that_nhom_Chưa rõ` | `+0.0756` | **`+0.0995`** | `+0.0907` |
| `noi_that_nhom_Cơ bản` | `-0.0674` | **`-0.0916`** | `-0.0878` |
| `noi_that_nhom_Đầy đủ` | `-0.0341` | **`-0.0656`** | `-0.0696` |
| `osm_road_Khu dân cư (residential)` | **`-0.0626`** | `-0.0316` | `-0.0122` |
| `osm_road_Liên khu (secondary/tertiary)` | `+0.0230` | **`+0.0612`** | `+0.0646` |
| `noi_that_nhom_Không nội thất/Thô` | `+0.0102` | **`+0.0609`** | `+0.0826` |
| `phap_ly_nhom_Đang chờ sổ` | `+0.0068` | **`+0.0417`** | `+0.0513` |
| `loai_bds_Shophouse` | `+0.0003` | **`+0.0398`** | `+0.0574` |
| `osm_road_Hẻm/Nội bộ (service/unclassified)` | **`+0.0378`** | `-0.0348` | `-0.0582` |
| `co_via_he` | `+0.0049` | **`+0.0366`** | `+0.0494` |
| `phap_ly_nhom_Hợp đồng mua bán` | `-0.0017` | **`+0.0366`** | `+0.0586` |
| `phap_ly_nhom_Khác` | `-0.0099` | **`-0.0355`** | `-0.0253` |
| `osm_road_Chưa xác định (>100m)` | `-0.0065` | **`+0.0304`** | `+0.0440` |
| `osm_road_Trục chính (trunk/primary)` | `+0.0276` | **`+0.0296`** | `+0.0222` |
| `so_tang_missing` | **`-0.0065`** | `-0.0037` | `-0.0055` |

---

## 4. Thực nghiệm đối chứng 4 chế độ `log` / `không log` trên mô hình (`v2_no_wc`)

Để kiểm chứng kết luận từ bảng tương quan trên mô hình thực tế, nhóm biến tăng tương quan trong `feature_selector.py` (`log6_X`: `dien_tich_m2`, `duong_vao_m`, `mat_tien_m`, `so_phong_ngu`, `dist_chronic_flood_m`, `dist_major_road_m`; kèm đối chứng `Struct4_X`: `4` biến cấu trúc) được chạy qua `4` chế độ trên [train_processed.csv](../splits/train_processed.csv) (`1.454` mẫu, 5-fold OOF) và [test_processed.csv](../splits/test_processed.csv) (`364` mẫu) bằng `LinearRegression` và `Ridge(alpha=1.0)` (`StandardScaler` trong `Pipeline`).

### 4.1. Trường hợp `include_quan_huyen=False` (`32` biến, `Train Max VIF = 3.21`)

| Chế độ `(X -> Y)` | Mô hình | Train OOF `R2` (`tỷ`) | Train OOF `MAE` (`tỷ`) | Test `R2` (`tỷ`) | Test `RMSE` (`tỷ`) | Test `MAE` (`tỷ`) | Số căn Test `< 0` (`min` / `max` `tỷ`) | Test `R2` / `MAE` (`log1p`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`1. raw_X -> raw_Y`** | `LinearRegression` | `+0.4064` | `17.73` | `+0.4396` | `29.16` | `16.61` | **`67`** (`-41.61` / `357.76`) | `N/A` |
| | `Ridge(alpha=1.0)` | `+0.4065` | `17.72` | `+0.4399` | `29.16` | `16.61` | **`67`** (`-41.58` / `357.54`) | `N/A` |
| **`2. log6_X -> raw_Y`** | `LinearRegression` | `+0.3920` | `19.99` | `+0.5304` | `26.70` | `17.01` | **`74`** (`-35.68` / `177.09`) | `N/A` |
| | `Ridge(alpha=1.0)` | `+0.3921` | `19.98` | `+0.5306` | `26.69` | `17.00` | **`74`** (`-35.62` / `176.99`) | `N/A` |
| **`3. raw_X -> log_Y`** | `LinearRegression` | `-197.2908` | `36.31` | `-9.0837` | `123.70` | `18.19` | `0` (`2.08` / **`2487.34`**) | `0.7174` / `0.3507` |
| | `Ridge(alpha=1.0)` | `-195.3469` | `36.19` | `-9.0421` | `123.45` | `18.18` | `0` (`2.08` / **`2482.28`**) | `0.7173` / `0.3508` |
| **`4. log6_X -> log_Y`** | `LinearRegression` | `+0.6747` | `9.06` | `+0.6393` | `23.39` | `9.02` | `0` (`1.96` / `315.64`) | `0.8568` / `0.2594` |
| | `Ridge(alpha=1.0)` | `+0.6739` | `9.06` | `+0.6391` | `23.40` | `9.02` | `0` (`1.97` / `315.26`) | `0.8568` / `0.2594` |
| **`5. Struct4_X -> log_Y`** *(đối chứng)* | `LinearRegression` | **`+0.6752`** | **`9.02`** | **`+0.6490`** | **`23.08`** | **`8.92`** | `0` (`1.95` / `307.49`) | **`0.8588`** / **`0.2575`** |
| | `Ridge(alpha=1.0)` | `+0.6744` | **`9.02`** | `+0.6487` | `23.09` | **`8.92`** | `0` (`1.95` / `307.17`) | **`0.8588`** / **`0.2575`** |
| **`6. Struct4_X -> raw_Y`** *(đối chứng)* | `LinearRegression` | `+0.3935` | `19.94` | `+0.5341` | `26.59` | `17.03` | **`75`** (`-34.33` / `175.96`) | `N/A` |

### 4.2. Trường hợp `include_quan_huyen=True` (`53` biến, `Train Max VIF = 13.43 – 13.52`)

| Chế độ `(X -> Y)` | Mô hình | Train OOF `R2` (`tỷ`) | Train OOF `MAE` (`tỷ`) | Test `R2` (`tỷ`) | Test `RMSE` (`tỷ`) | Test `MAE` (`tỷ`) | Số căn Test `< 0` (`min` / `max` `tỷ`) | Test `R2` / `MAE` (`log1p`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`1. raw_X -> raw_Y`** | `LinearRegression` | `+0.4073` | `17.80` | `+0.4319` | `29.36` | `16.68` | **`63`** (`-43.73` / `359.36`) | `N/A` |
| | `Ridge(alpha=1.0)` | `+0.4075` | `17.79` | `+0.4321` | `29.36` | `16.67` | **`63`** (`-43.76` / `359.13`) | `N/A` |
| **`2. log6_X -> raw_Y`** | `LinearRegression` | `+0.3952` | `20.41` | `+0.5276` | `26.78` | `17.31` | **`79`** (`-42.17` / `180.68`) | `N/A` |
| | `Ridge(alpha=1.0)` | `+0.3953` | `20.39` | `+0.5278` | `26.77` | `17.30` | **`79`** (`-42.07` / `180.56`) | `N/A` |
| **`3. raw_X -> log_Y`** | `LinearRegression` | `-265.9493` | `39.79` | `-7.7923` | `115.51` | `17.47` | `0` (`1.41` / **`2325.27`**) | `0.7372` / `0.3388` |
| | `Ridge(alpha=1.0)` | `-262.9163` | `39.63` | `-7.7513` | `115.24` | `17.46` | `0` (`1.41` / **`2319.95`**) | `0.7369` / `0.3390` |
| **`4. log6_X -> log_Y`** | `LinearRegression` | **`+0.6921`** | `8.59` | `+0.6606` | `22.69` | `8.53` | `0` (`0.93` / `303.95`) | **`0.8782`** / **`0.2393`** |
| | `Ridge(alpha=1.0)` | `+0.6917` | `8.59` | `+0.6604` | `22.70` | `8.53` | `0` (`0.92` / `303.49`) | `0.8780` / `0.2395` |
| **`5. Struct4_X -> log_Y`** *(đối chứng)* | `LinearRegression` | `+0.6896` | **`8.58`** | **`+0.6660`** | **`22.51`** | **`8.51`** | `0` (`0.99` / `302.76`) | `0.8781` / `0.2397` |
| | `Ridge(alpha=1.0)` | `+0.6891` | **`8.58`** | `+0.6657` | `22.52` | **`8.51`** | `0` (`0.99` / `302.33`) | `0.8780` / `0.2400` |
| **`6. Struct4_X -> raw_Y`** *(đối chứng)* | `LinearRegression` | `+0.3944` | `20.41` | `+0.5272` | `26.79` | `17.38` | **`79`** (`-40.53` / `180.80`) | `N/A` |

### 4.3. Tổng kết đối chứng `log(giá)` vs `không log giá`
1. **Không log giá (`raw_Y`) gây dự đoán giá âm hàng loạt:** Dù dùng `raw_X` hay `log6_X`, mô hình tuyến tính trên giá gốc dự đoán sai lệch thành **giá âm cho `63 – 79 / 364` căn Test (`17% – 22%`)** (`min` tới `-43.76` tỷ) và `MAE` luôn cao (`16.61 – 17.38` tỷ trên Test; `17.72 – 20.41` tỷ trên Train OOF).
2. **Chỉ log một vế đều thất bại ở vế còn lại:**
   - `log6_X -> raw_Y` làm giảm `Train OOF R2` (`0.406 -> 0.392`), tăng `MAE` (`17.73 -> 19.99` tỷ) và tăng số căn âm (`67 -> 74`).
   - `raw_X -> log_Y` khử được giá âm nhưng gây nổ hàm mũ `expm1` ở các căn diện tích lớn (`Test R2(tỷ) = -9.08` / `-7.79`, đỉnh dự đoán vọt lên `2.325 – 2.487` tỷ).
3. **Chỉ đồng bộ `log(X) -> log(Y)` mới cho mô hình ổn định:** Giảm `Test MAE` gần **một nửa** (`16.61 -> 8.92` tỷ với `qh=False`; `16.68 -> 8.51` tỷ với `qh=True`), loại bỏ `100%` dự đoán âm và đưa `Test R2(tỷ)` lên `0.6393 – 0.6660`. Trong đó **`Struct4_X` nhỉnh hơn `log6_X` trên tập Test** ở cả `qh=False` (`R2(tỷ) = 0.6490` vs `0.6393`) lẫn `qh=True` (`0.6660` vs `0.6606`), xác nhận 2 biến khoảng cách `dist_chronic_flood_m` và `dist_major_road_m` không cần log-hóa trong mô hình tuyến tính.

