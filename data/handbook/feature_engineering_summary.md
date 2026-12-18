# Tổng Hợp Các Phương Pháp Tạo Đặc Trưng (`Tầng 2 – Tầng 4`)

Tài liệu này hệ thống hóa các phương pháp tạo, biến đổi và chọn lọc đặc trưng từ giai đoạn làm giàu không gian GIS đến bộ đặc trưng OOF xử lý phân khúc đuôi `> 100` tỷ VNĐ trong dự án `PTDL_11-2026`.

---

## Tầng 2: Khai phá văn bản & Làm giàu không gian GIS nguồn ngoài

*(Thực thi trong [spatial_features.py](../../02_preprocessing/model_data_prepare/spatial_features.py))*

5. **Khôi phục kích thước & cờ đường từ văn bản (`enrich_dimensions_from_text`):**
   - Dùng regex trên `Tiêu đề` + `Mô tả` khôi phục `mat_tien_m` (kiểm tra đối chiếu `A x B` với `dien_tich_m2`) và `duong_vao_m` (đã loại bẫy `"cách mặt tiền ...m"`), kèm cột dấu nguồn `mat_tien_source`, `duong_vao_source`.
   - Tạo `2` cờ tiện ích đường trước nhà: `co_via_he`, `hem_xe_hoi`.
6. **Khoảng cách tới trung tâm CBD (`add_cbd_features`):**
   - Từ Chợ Bến Thành `(10.7725, 106.6980)`: tạo `dist_cbd_km` (Haversine), `log_dist_cbd` (`np.log1p`), cùng khoảng cách/thời gian lái xe OSRM `dist_cbd_road_km`, `duration_cbd_min`.
7. **Hạ tầng giao thông & di tích OSM (`add_transit_and_heritage_features`):**
   - Metro số 1 (`14` ga): `dist_metro_km`, `near_metro_2km`, `metro_proximity_2km`.
   - Xe buýt (`cKDTree`): `dist_bus_m`, `bus_stops_500m`.
   - Di tích lịch sử/bảo tàng: `dist_heritage_km`, `heritage_count_1km`.
8. **Ngập lụt, sông/kênh & địa hình (`add_flood_and_elevation_features`):**
   - Dữ liệu ngập DataSuds (đổi từ hệ `VN-2000` sang WGS84): `dist_chronic_flood_m` (điểm ngập lặp $\ge 2$ lần), `flood_score_1km`.
   - Sông/kênh DataSuds: `dist_water_m`; Cao độ địa hình DEM Open-Meteo/OpenTopo: `elevation_m`.
9. **Cấp đường OpenStreetMap (`add_osm_road_features`):**
   - `dist_major_road_m` và phân loại `osm_road_tier` (`5` bậc đường).

---

## Tầng 3: Biến đổi phi tuyến, Chọn lọc đa cộng tuyến & Tương tác đa thức

*(Thực thi trong [correlation_4_regimes.md](./correlation_4_regimes.md), [feature_selector.py](../../04_modeling/feature_selector.py) và [modeling_benchmark.ipynb](../../04_modeling/archive/v1_and_ablation/modeling_benchmark.ipynb))*

10. **Biến đổi `np.log1p` cho cụm `Struct_4` & nhãn mục tiêu:**
    - Áp `np.log1p` lên `dien_tich_m2`, `mat_tien_m`, `duong_vao_m`, `so_phong_ngu` và `gia_ty`.
11. **Đóng gói `3` tập biến chuẩn (`prepare_train_test_features`):**
    - `FS1_32_CleanVIF` (`32` biến): bỏ `so_wc`, `so_wc_missing`, bỏ `quan_huyen`, bỏ `1` nhóm tham chiếu mỗi cụm One-Hot để giữ sạch đa cộng tuyến (`VIF < 5`).
    - `FS2_53_WithQH` (`53` biến): bật thêm `21` cột One-Hot `qh_*` (`drop_first=True`).
    - `FS3_65_SpatialExt` (`65` biến): dùng `v1_with_wc` + `qh_*` + `10` biến không gian mở rộng (`Latitude`, `Longitude`, Metro, OSRM CBD, Bus, Heritage) cho mô hình cây/Boosting.
12. **Tương tác đa thức bậc `2` chọn lọc (`make_poly2_ridge_pipe`):**
    - Tạo `PolynomialFeatures(degree=2, include_bias=False)` trên cụm `9` biến cốt lõi (`POLY_CORE_COLS`) kết hợp chuẩn hóa `StandardScaler` cho phần còn lại.

---

## Tầng 4: Đặc trưng siêu sang & Cụm không gian OOF xử lý đuôi `> 100` tỷ

*(Thực thi trong [tail_features.py](../../04_modeling/tail_features.py) và sàng lọc qua [feature_ablation_23.ipynb](../../04_modeling/archive/v1_and_ablation/feature_ablation_23.ipynb))*

13. **`13` đặc trưng văn bản cấu trúc & dòng tiền (`extract_luxury_text_features`, đã che cụm giá bán):**
    - `7` biến cấu trúc/loại hình: `has_basement`, `so_ham`, `has_elevator`, `is_corner_2mt`, `has_compound_luxury`, `has_building_kw`, `has_partial_thocu`.
    - `3` biến diện tích sàn xây dựng (`DTSD`): `dtsd_missing`, `log_dtsd_m2`, `log_floor_area_ratio`.
    - `3` biến hợp đồng thuê (`HĐT`): `has_hdt`, `hdt_missing`, `log_hdt_trieu_thang`.
14. **`10` đặc trưng không gian & thứ bậc tính OOF chống rò rỉ (`SpatialWardEncoder`):**
    - *In-District Spatial KMeans (tách khi $n \ge 60$):* `oof_dcl_te_log_pm2` (Bayesian smoothing), `oof_dist_wealth_cluster_km`, và `oof_dcl_tier` *(đã bị loại khi rút gọn thành `FS4_Pruned` giữ `22/23` biến mới)*.
    - *Target Encoding phân cấp theo địa giới:* `oof_subdist_te_log_pm2` (tách `Quận 2`, `Quận 9`, `Thủ Đức cũ`), `oof_ward_te_log_pm2` (khóa `Tiểu vùng | Phường`).
    - *Haversine `BallTree` KNN (trọng số IDW):* `oof_knn5_log_pm2`, `oof_knn15_log_pm2`, `oof_knn5_log1p_price`, `oof_knn5_same_type_log_pm2`, `oof_knn1_dist_km`.
