# Nhật Ký Thực Nghiệm Đặc Trưng Không Gian & Đa Cộng Tuyến (PTDL_11-2026)

Tài liệu này ghi nhận đầy đủ dữ liệu thực nghiệm, kiểm toán đa cộng tuyến (VIF) và kết quả đối chứng 5-fold Cross-Validation cho phần mở rộng đặc trưng không gian trong [spatial_features.py](../../02_preprocessing/model_data_prepare/spatial_features.py) và [feature_selector.py](../../04_modeling/feature_selector.py), phục vụ báo cáo và huấn luyện mô hình (`04_modeling/`).

---

## 1. Dữ liệu đầu vào & Tiền xử lý bổ sung (`spatial_features.py`)

- **Nguồn đầu vào:** `data/processed/clean_listings.csv` (`1.839` dòng x `54` cột), đối chiếu `data/raw/raw_listings.csv` (`2.000` dòng x `21` cột).
- **Lọc tọa độ lỗi Hà Nội:** Loại bỏ `21` dòng có `Latitude > 12` trong dữ liệu raw (`22` dòng raw nhưng `1` dòng đã bị loại ở bước lọc trùng/giá thỏa thuận trước đó) -> còn **`1.818` dòng** tọa độ thực tế tại TP.HCM.
- **Khôi phục kích thước từ văn bản (`Tiêu đề` + `Mô tả`):**
  - Khôi phục bằng regex có kiểm tra ràng buộc diện tích/ngưỡng: **`160`** dòng `mat_tien_m` (`mat_tien_source = "regex"`) và **`56`** dòng `duong_vao_m` (`duong_vao_source = "regex"`, đã lọc bẫy `"cách mặt tiền ...m"`).
  - Tạo 2 cờ văn bản: `co_via_he = 1` (**`83`** dòng), `hem_xe_hoi = 1` (**`529`** dòng).
- **Đầu ra đầy đủ (không xóa cột gốc):** `data/processed/clean_listings_spatial.csv` (**`1.818` dòng x `75` cột**, **`0` NaN** trên toàn bộ cột mới); toàn bộ lớp GIS/API đã cache trong `data/external/`.

---

## 2. Nguồn dữ liệu ngoài & Thống kê mô tả các biến mới

| Nhóm yếu tố | Nguồn & Xử lý kỹ thuật | Tên cột | Min | Trung vị | Trung bình | Max | Tương quan `log1p(gia_ty)` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **CBD Chợ Bến Thành**<br>*(10.7725, 106.6980)* | Haversine & OSRM `/table/v1/driving/` (`1818/1818 OK`, `fallback=0`) | `dist_cbd_km` | `0.183` | `7.444` | `7.872` | `61.861` | `-0.2027` |
| | | `dist_cbd_road_km` | `0.659` | `9.356` | `10.037` | `92.108` | `-0.1985` |
| | | `duration_cbd_min` | `1.02` | `11.61` | `12.25` | `86.22` | `-0.1821` |
| | | `log_dist_cbd` | `0.168` | `2.134` | - | `4.141` | **`-0.3048`** |
| **Metro số 1 & Bus** | Overpass API (`14` ga Tuyến 1 đang vận hành; `5.974` trạm bus) | `dist_metro_km` | `0.124` | `4.746` | `5.659` | `60.473` | `-0.2655` |
| | | `near_metro_2km` | `0` | `0` | `0.170` | `1` | - |
| | | `metro_proximity_2km` | `0.0` | `0.0` | `0.150` | `1.877` | `+0.3145` |
| | | `dist_bus_m` | `0.7` | `157.1` | `234.9` | `2442.7` | `-0.1337` |
| | | `bus_stops_500m` | `0` | `8` | `8.64` | `40` | `+0.1976` |
| **Di tích lịch sử** | Overpass API (`234` điểm đã khử trùng 30m) | `dist_heritage_km` | `0.006` | `1.101` | `1.340` | `7.117` | `-0.1227` |
| | | `heritage_count_1km` | `0` | `0` | `1.715` | `33` | `+0.2683` |
| **Ngập lụt & Địa hình** | DataSuds `doi:10.23708/8Y16HU` (đã chuyển đổi từ **VN-2000 `EPSG:9210`** sang WGS84: `425` điểm, `238` điểm thuộc nhóm lặp `>= 2` lần); `HCMC_water.gpkg` (`211.988` đỉnh); Open-Meteo DEM | `dist_chronic_flood_m` | `24.3` | `1067.1` | `1695.09` | `46069.5` | `-0.0624` |
| | | `flood_score_1km` | `0.0` | `2.0` | `4.64` | `52.07` | `+0.1858` |
| | | `dist_water_m` | `1.3` | `353.35` | `435.09` | `15745.6` | `-0.0918` |
| | | `elevation_m` | `-18.0` | `8.0` | `8.38` | `34.0` | `+0.0123` |
| **Cấp đường OSM** | Overpass API (`16.702` tâm trục chính, `157.708` tâm nội bộ trên `14` ô lưới `0.12°`) | `dist_major_road_m` | `1.0` | `116.65` | `160.44` | `1029.6` | `-0.0869` |

- **Phân bố `osm_road_tier` (`1.818` dòng):** `Khu dân cư (residential)` (`792`), `Hẻm/Nội bộ (service/unclassified)` (`644`), `Liên khu (secondary/tertiary)` (`252`), `Trục chính (trunk/primary)` (`90`), `Chưa xác định (>100m)` (`40`).
- **Tỷ lệ có điểm ngập trong 1 km (`flood_score_1km > 0`):** `1.231 / 1.818` (`67.7%`). Tương quan dương nhẹ `+0.1858` với giá nhà phản ánh hiệu ứng nhiễu không gian (vùng nội thành/Thảo Điền đắt giá đồng thời có mật độ điểm ngập ghi nhận cao hơn vùng ven).

---

## 3. Thực nghiệm lựa chọn biến CBD (`dist_cbd_road_km` vs `log_dist_cbd`)

| Biến CBD | Độ lệch (`Skewness`) | `corr(Log_gia_ty)` | OLS đơn biến $R^2$ | `corr` với `dist_chronic_flood_m` | VIF nhóm Ngập (`VerB`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `dist_cbd_road_km` | `+3.437` | `-0.1985` | `0.0394` | `+0.7800` | `1.16 – 3.33` (CBD: `3.56`) |
| `log_dist_cbd` (`log1p(dist_cbd_km)`) | **`-0.309`** | **`-0.3048`** | **`0.0929`** | **`+0.4870`** | **`1.21 – 1.88`** (CBD: **`1.91`**) |
| `log1p(dist_cbd_road_km)` *(đối chứng)* | `-0.335` | `-0.2970` | `0.0882` | - | - |

**Quyết định:** Chọn `log_dist_cbd` cho tập biến mô hình (phân phối gần đối xứng, giải thích phương sai giá gấp ~`2.4` lần ở hồi quy đơn biến và giảm mạnh đa cộng tuyến với khoảng cách điểm ngập); giữ `dist_cbd_road_km` trong `clean_listings_spatial.csv` phục vụ hiển thị Dashboard.

---

## 4. Kiểm toán đa cộng tuyến (VIF) & Hai phiên bản chọn lọc (`feature_selector.py`)

### 4.1. Các nguồn đa cộng tuyến phát hiện trên tập đầy đủ (`45` biến số/mã hóa)
1. **Trùng lặp tuyệt đối (`r = +1.0000`) & Bẫy biến giả:**
   - `phap_ly_missing` == `phap_ly_nhom_Chưa rõ` (`r = +1.0000`, đồng thời tương quan `r = -0.8350` với `phap_ly_nhom_Sổ đỏ/Sổ hồng`).
   - `noi_that_missing` == `noi_that_nhom_Chưa rõ` (`r = +1.0000`, tương quan `r = -0.6595` với `noi_that_nhom_Đầy đủ`).
   - Các nhóm One-Hot `loai_bds_*`, `phap_ly_nhom_*`, `noi_that_nhom_*` cần bỏ 1 cột tham chiếu khi đưa vào hồi quy tuyến tính.
2. **Cụm CBD (khi giữ đồng thời):** `dist_cbd_km` (`VIF = 105.49`), `dist_cbd_road_km` (`83.43`), `duration_cbd_min` (`55.28`), `log_dist_cbd` (`22.87`) với `|r| = 0.84 – 0.99`.
3. **Cụm cấu trúc sẵn có:** `so_phong_ngu` <-> `so_wc` (`r = +0.8991`), `so_phong_ngu_missing` <-> `so_wc_missing` (`r = +0.8901`).
4. **Cụm `osm_road_tier`:** Nếu drop mặc định theo chữ cái (`Chưa xác định (>100m)` chỉ `40` dòng), VIF các nhóm đường bị đẩy lên `8.25 – 14.57`. Khi đổi sang drop nhóm đông nhất là **`Khu dân cư (residential)`** (`792` dòng), toàn bộ biến đường đều đạt `VIF < 5`.

### 4.2. Quy tắc chọn lọc áp dụng trong `feature_selector.py`
- **Giữ nguyên file dữ liệu**, chỉ lọc bằng hàm `select_model_features(df, version, include_quan_huyen=False)`.
- **Loại khỏi `X`:** các biến khoảng cách di tích & Metro/Bus, `phap_ly_missing`, `noi_that_missing`, `dist_cbd_km`, `dist_cbd_road_km`, `duration_cbd_min`, và 1 nhóm tham chiếu mỗi cụm One-Hot (`loai_bds_Nhà riêng`, `phap_ly_nhom_Chưa rõ`, `noi_that_nhom_Chưa rõ`, `osm_road_Khu dân cư (residential)`).
- **Giữ lại trong `X`:** `log_dist_cbd`, nhóm ngập lụt (`dist_chronic_flood_m`, `flood_score_1km`, `dist_water_m`, `elevation_m`), nhóm đường (`dist_major_road_m`, `osm_road_*`), cờ văn bản (`co_via_he`, `hem_xe_hoi`) và các biến cấu trúc/One-Hot còn lại. Mặc định chưa đưa `22` cột `quan_huyen` vào `X`.

### 4.3. Kết quả kiểm chứng VIF & 5-fold CV trên `log1p(gia_ty)`

| Chỉ số | Phiên bản `v1_with_wc` *(giữ `so_wc`, `so_wc_missing`)* | Phiên bản `v2_no_wc` *(chỉ giữ `so_phong_ngu`, `so_phong_ngu_missing`)* |
| :--- | :--- | :--- |
| **Kích thước `X` / NaN** | `(1818, 34)` / `0` NaN | `(1818, 32)` / `0` NaN |
| **Max VIF** | `6.16` | **`2.41`** |
| **Biến có `VIF > 5`** | `4` biến (`so_wc`: `6.16`, `so_phong_ngu`: `6.06`, `so_phong_ngu_missing`: `5.60`, `so_wc_missing`: `5.56`) | **Không có (`0` biến)** |
| **Top VIF nhóm Ngập & CBD** | `log_dist_cbd = 1.91`, `dist_chronic_flood_m = 1.89`, `dist_water_m = 1.39`, `elevation_m = 1.35`, `flood_score_1km = 1.21` | `log_dist_cbd = 1.91`, `dist_chronic_flood_m = 1.88`, `dist_water_m = 1.39`, `elevation_m = 1.34`, `flood_score_1km = 1.21` |
| **5-fold CV `LinearRegression`** | `R2 = 0.7408 (±0.0252)`, `RMSE = 0.4649` | `R2 = 0.7404 (±0.0261)`, `RMSE = 0.4651` |
| **5-fold CV `Ridge(alpha=1.0)`** | `R2 = 0.7408 (±0.0251)`, `RMSE = 0.4648` | `R2 = 0.7404 (±0.0260)`, `RMSE = 0.4651` |

**Kết luận thực nghiệm:** `v2_no_wc` loại bỏ hoàn toàn đa cộng tuyến (`Max VIF = 2.41 < 5`), chỉ đánh đổi `0.0004` $R^2$ và `0.0002` RMSE trên hồi quy tuyến tính so với `v1_with_wc`.
