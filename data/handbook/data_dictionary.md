# Từ Điển Dữ Liệu Tổng Hợp — PTDL_11-2026 (Tự Sinh)

> Tệp này được sinh tự động bởi `data/handbook/build_data_dictionary.py` trực tiếp từ các tệp CSV và `model_registry.json` hiện hành. Không chỉnh sửa tay.

## 1. Tổng quan các tầng dữ liệu

| Tệp / Gói dữ liệu | Kích thước | Phạm vi quận | Vai trò |
| :--- | :--- | :--- | :--- |
| `data/raw/raw_listings.csv` | 2,000 × 21 | — | Dữ liệu thô thu thập từ batdongsan.com.vn |
| `data/processed/data_clean_notImpute.csv` | 1,839 × 54 | 24 quận/huyện | Bản sạch EDA & Dashboard Tab 1–2 (chưa điền ML) |
| `data/processed/data_clean_imputed.csv` | 1,839 × 56 | 24 quận/huyện | Bản sạch sau IterativeImputer (+2 cờ is_na_*) |
| `data/processed/clean_listings_spatial.csv` | 1,818 × 75 | 22 quận/huyện | Lớp đặc trưng GIS nguồn ngoài (bản v1 lịch sử) |
| `04_modeling/kaggle_final/delivery/` | 1,818 mẫu refit | 24 quận (OHE `qh_*`) | 5 mô hình chốt (FS1=1, FS3=67, FS4=86 đặc trưng) |

## 2. Tầng dữ liệu thô (`raw_listings.csv`, 21 cột)

| STT | Tên cột | Kiểu | Missing | Phạm vi | Vai trò | Mô tả |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `Link` | str | 0 | 2000 giá trị phân biệt | Định danh | URL gốc tin rao trên batdongsan.com.vn |
| 2 | `Mã tin` | float64 | 128 | 2.235e+07 – 4.652e+07 | Định danh (ID) | Mã định danh duy nhất của tin đăng |
| 3 | `Tiêu đề` | str | 128 | 1868 giá trị phân biệt | Văn bản | Tiêu đề tin rao bán bất động sản |
| 4 | `Địa chỉ` | str | 128 | 1198 giá trị phân biệt | Văn bản | Địa chỉ gốc dùng trích quận/phường |
| 5 | `Khoảng giá` | str | 128 | 517 giá trị phân biệt | Chuỗi gốc | Giá rao dạng chuỗi (tỷ/triệu/m²/Thỏa thuận) |
| 6 | `Diện tích` | str | 128 | 619 giá trị phân biệt | Chuỗi gốc | Diện tích đất dạng chuỗi kèm 'm²' |
| 7 | `Mặt tiền` | str | 802 | 124 giá trị phân biệt | Chuỗi gốc | Chiều rộng mặt tiền dạng chuỗi kèm 'm' |
| 8 | `Đường vào` | str | 949 | 41 giá trị phân biệt | Chuỗi gốc | Độ rộng đường/hẻm vào dạng chuỗi kèm 'm' |
| 9 | `Số phòng ngủ` | str | 656 | 33 giá trị phân biệt | Chuỗi gốc | Số phòng ngủ gốc dạng chuỗi |
| 10 | `Số phòng tắm, vệ sinh` | str | 730 | 32 giá trị phân biệt | Chuỗi gốc | Số phòng tắm/WC gốc dạng chuỗi |
| 11 | `Số tầng` | str | 424 | 11 giá trị phân biệt | Chuỗi gốc | Số tầng công trình gốc dạng chuỗi |
| 12 | `Hướng nhà` | str | 1582 | 8 giá trị phân biệt | Bỏ (>=79% trống) | Hướng nhà gốc (bỏ do thiếu quá cao) |
| 13 | `Hướng ban công` | str | 1763 | 8 giá trị phân biệt | Bỏ (>=88% trống) | Hướng ban công gốc (bỏ do thiếu quá cao) |
| 14 | `Pháp lý` | str | 359 | 44 giá trị phân biệt | Chuỗi gốc | Mô tả pháp lý gốc (chưa gom nhóm) |
| 15 | `Nội thất` | str | 1023 | 74 giá trị phân biệt | Chuỗi gốc | Mô tả nội thất gốc (chưa gom nhóm) |
| 16 | `Ngày đăng` | str | 128 | 33 giá trị phân biệt | Thời gian gốc | Ngày đăng dạng chuỗi dd/mm/YYYY |
| 17 | `Ngày hết hạn` | str | 128 | 35 giá trị phân biệt | Thời gian gốc | Ngày hết hạn dạng chuỗi dd/mm/YYYY |
| 18 | `Loại tin` | str | 128 | Tin VIP Bạc, Tin VIP Kim Cương, Tin VIP Vàng, Tin thường | Chuỗi gốc | Hạng tin (Thường / VIP Bạc / Vàng / KC) |
| 19 | `Latitude` | float64 | 128 | 10.39 – 21.03 | Tọa độ GPS | Vĩ độ WGS84 của bất động sản |
| 20 | `Longitude` | float64 | 128 | 105.9 – 107.1 | Tọa độ GPS | Kinh độ WGS84 của bất động sản |
| 21 | `Mô tả` | str | 128 | 1869 giá trị phân biệt | Văn bản | Nội dung mô tả chi tiết tin đăng |

## 3. Tầng dữ liệu sạch EDA & IterativeImputer (56 cột)

Đồng bộ 1-1 với [clean_data_dictionary.csv](./clean_data_dictionary.csv). Cột `quan_huyen` đã tách đủ **24 quận/huyện** (`Quận 2`, `Quận 9`, `Quận Thủ Đức` riêng biệt).

| STT | Tên cột | Kiểu | Miss (notImp) | Miss (imp) | Tệp áp dụng | Giải thích |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `Link` | str | 0 | 0 | notImpute & imputed | URL gốc trên batdongsan.com.vn (trích loai_bds) |
| 2 | `Mã tin` | int64 | 0 | 0 | notImpute & imputed | Mã tin duy nhất sau lọc lỗi & trùng |
| 3 | `Tiêu đề` | str | 0 | 0 | notImpute & imputed | Tiêu đề tin rao (dùng regex khôi phục) |
| 4 | `Địa chỉ` | str | 0 | 0 | notImpute & imputed | Địa chỉ gốc đối chiếu quận/phường |
| 5 | `Khoảng giá` | str | 0 | 0 | notImpute & imputed | Chuỗi giá gốc; đã đổi sang gia_ty |
| 6 | `Diện tích` | str | 0 | 0 | notImpute & imputed | Chuỗi DT gốc; tách sang dien_tich_m2 |
| 7 | `Mặt tiền` | str | 653 | 653 | notImpute & imputed | Chuỗi mặt tiền gốc; tách sang mat_tien_m |
| 8 | `Đường vào` | str | 798 | 798 | notImpute & imputed | Chuỗi đường vào gốc; tách sang duong_vao_m |
| 9 | `Số phòng ngủ` | str | 513 | 513 | notImpute & imputed | Chuỗi PN gốc; tách sang so_phong_ngu |
| 10 | `Số phòng tắm, vệ sinh` | str | 584 | 584 | notImpute & imputed | Chuỗi WC gốc; tách sang so_wc |
| 11 | `Số tầng` | str | 283 | 283 | notImpute & imputed | Chuỗi số tầng gốc; tách sang so_tang |
| 12 | `Pháp lý` | str | 218 | 218 | notImpute & imputed | Chuỗi pháp lý gốc; gom sang phap_ly_nhom |
| 13 | `Nội thất` | str | 875 | 875 | notImpute & imputed | Chuỗi nội thất gốc; gom sang noi_that_nhom |
| 14 | `Ngày đăng` | str | 0 | 0 | notImpute & imputed | Ngày đăng gốc; chuẩn sang ngay_dang |
| 15 | `Ngày hết hạn` | str | 0 | 0 | notImpute & imputed | Ngày hết hạn gốc; chuẩn sang ngay_het_han |
| 16 | `Loại tin` | str | 0 | 0 | notImpute & imputed | Cấp độ tin gốc (NFD); chuẩn NFC -> loai_tin_ord |
| 17 | `Latitude` | float64 | 0 | 0 | notImpute & imputed | Vĩ độ tại TP.HCM (EDA: giữ nguyên; ML: loại 21 dòng lệch tọa độ) |
| 18 | `Longitude` | float64 | 0 | 0 | notImpute & imputed | Kinh độ tại TP.HCM (EDA: giữ nguyên; ML: loại 21 dòng lệch tọa độ) |
| 19 | `Mô tả` | str | 0 | 0 | notImpute & imputed | Nội dung mô tả (dùng regex & đặc trưng FS4) |
| 20 | `dien_tich_m2` | float64 | 0 | 0 | notImpute & imputed | Diện tích đất số thực (m²) |
| 21 | `gia_ty` | float64 | 0 | 0 | notImpute & imputed | Giá rao bán quy đổi tỷ VNĐ |
| 22 | `quan_huyen` | str | 0 | 0 | notImpute & imputed | 24 quận/huyện TP.HCM (tách riêng Q.2, Q.9, Thủ Đức) |
| 23 | `mat_tien_m` | float64 | 175 | 0 | notImpute & imputed | Mặt tiền (m): khôi phục regex; bản imputed điền IterativeImputer |
| 24 | `duong_vao_m` | float64 | 716 | 0 | notImpute & imputed | Đường vào (m): khôi phục regex; bản imputed điền IterativeImputer |
| 25 | `so_phong_ngu` | float64 | 455 | 0 | notImpute & imputed | Số phòng ngủ: khôi phục regex; bản imputed điền IterativeImputer |
| 26 | `so_wc` | float64 | 549 | 0 | notImpute & imputed | Số WC: khôi phục regex; bản imputed điền IterativeImputer |
| 27 | `so_tang` | float64 | 89 | 0 | notImpute & imputed | Số tầng: khôi phục regex; bản imputed điền IterativeImputer |
| 28 | `loai_bds` | str | 0 | 0 | notImpute & imputed | 4 loại hình BĐS trích từ Link |
| 29 | `phap_ly_nhom` | str | 0 | 0 | notImpute & imputed | 5 nhóm pháp lý (giữ 'Chưa rõ' theo MNAR) |
| 30 | `noi_that_nhom` | str | 0 | 0 | notImpute & imputed | 4 nhóm nội thất (giữ 'Chưa rõ' theo MNAR) |
| 31 | `ngay_dang` | str | 0 | 0 | notImpute & imputed | Ngày đăng chuẩn hóa YYYY-MM-DD |
| 32 | `ngay_het_han` | str | 0 | 0 | notImpute & imputed | Ngày hết hạn chuẩn hóa YYYY-MM-DD |
| 33 | `mat_tien_m_missing` | int64 | 0 | 0 | notImpute & imputed | 1 nếu Mặt tiền gốc bị khuyết |
| 34 | `duong_vao_m_missing` | int64 | 0 | 0 | notImpute & imputed | 1 nếu Đường vào gốc bị khuyết |
| 35 | `so_phong_ngu_missing` | int64 | 0 | 0 | notImpute & imputed | 1 nếu Số PN gốc bị khuyết |
| 36 | `so_wc_missing` | int64 | 0 | 0 | notImpute & imputed | 1 nếu Số WC gốc bị khuyết |
| 37 | `so_tang_missing` | int64 | 0 | 0 | notImpute & imputed | 1 nếu Số tầng gốc bị khuyết |
| 38 | `phap_ly_missing` | int64 | 0 | 0 | notImpute & imputed | 1 nếu Pháp lý gốc bị khuyết |
| 39 | `noi_that_missing` | int64 | 0 | 0 | notImpute & imputed | 1 nếu Nội thất gốc bị khuyết |
| 40 | `loai_tin_chuan` | str | 0 | 0 | notImpute & imputed | Loại tin chuẩn hóa Unicode NFC |
| 41 | `loai_tin_ord` | int64 | 0 | 0 | notImpute & imputed | 0: Thường, 1: VIP Bạc, 2: VIP Vàng, 3: VIP Kim Cương |
| 42 | `loai_bds_Biệt thự liền kề` | float64 | 0 | 0 | notImpute & imputed | 1 nếu loai_bds = 'Biệt thự liền kề', ngược lại 0 |
| 43 | `loai_bds_Nhà mặt phố` | float64 | 0 | 0 | notImpute & imputed | 1 nếu loai_bds = 'Nhà mặt phố', ngược lại 0 |
| 44 | `loai_bds_Nhà riêng` | float64 | 0 | 0 | notImpute & imputed | 1 nếu loai_bds = 'Nhà riêng', ngược lại 0 |
| 45 | `loai_bds_Shophouse` | float64 | 0 | 0 | notImpute & imputed | 1 nếu loai_bds = 'Shophouse', ngược lại 0 |
| 46 | `phap_ly_nhom_Chưa rõ` | float64 | 0 | 0 | notImpute & imputed | 1 nếu phap_ly_nhom = 'Chưa rõ', ngược lại 0 |
| 47 | `phap_ly_nhom_Hợp đồng mua bán` | float64 | 0 | 0 | notImpute & imputed | 1 nếu phap_ly_nhom = 'Hợp đồng mua bán', ngược lại 0 |
| 48 | `phap_ly_nhom_Khác` | float64 | 0 | 0 | notImpute & imputed | 1 nếu phap_ly_nhom = 'Khác', ngược lại 0 |
| 49 | `phap_ly_nhom_Sổ đỏ/Sổ hồng` | float64 | 0 | 0 | notImpute & imputed | 1 nếu phap_ly_nhom = 'Sổ đỏ/Sổ hồng', ngược lại 0 |
| 50 | `phap_ly_nhom_Đang chờ sổ` | float64 | 0 | 0 | notImpute & imputed | 1 nếu phap_ly_nhom = 'Đang chờ sổ', ngược lại 0 |
| 51 | `noi_that_nhom_Chưa rõ` | float64 | 0 | 0 | notImpute & imputed | 1 nếu noi_that_nhom = 'Chưa rõ', ngược lại 0 |
| 52 | `noi_that_nhom_Cơ bản` | float64 | 0 | 0 | notImpute & imputed | 1 nếu noi_that_nhom = 'Cơ bản', ngược lại 0 |
| 53 | `noi_that_nhom_Không nội thất/Thô` | float64 | 0 | 0 | notImpute & imputed | 1 nếu noi_that_nhom = 'Không nội thất/Thô', ngược lại 0 |
| 54 | `noi_that_nhom_Đầy đủ` | float64 | 0 | 0 | notImpute & imputed | 1 nếu noi_that_nhom = 'Đầy đủ', ngược lại 0 |
| 55 | `is_na_duong_vao` | int64 | — | 0 | Chỉ imputed | 1 nếu Đường vào vẫn khuyết trước khi chạy IterativeImputer |
| 56 | `is_na_so_phong_ngu` | int64 | — | 0 | Chỉ imputed | 1 nếu Số PN vẫn khuyết trước khi chạy IterativeImputer |

## 4. Đặc trưng không gian nguồn ngoài (`clean_listings_spatial.csv`, 21 cột bổ sung)

| STT | Tên cột | Kiểu | Phạm vi | Giải thích |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `co_via_he` | int64 | 0 – 1 | Cờ văn bản: 1 nếu Tiêu đề/Mô tả nhắc tới vỉa hè |
| 2 | `hem_xe_hoi` | int64 | 0 – 1 | Cờ văn bản: 1 nếu nhắc hẻm xe hơi / HXH / ô tô / xe tải |
| 3 | `mat_tien_source` | str | median, original, regex | Nguồn giá trị mặt tiền (original / regex / median) |
| 4 | `duong_vao_source` | str | median, original, regex | Nguồn giá trị đường vào (original / regex / median) |
| 5 | `dist_cbd_km` | float64 | 0.1834 – 61.86 | Khoảng cách Haversine tới Chợ Bến Thành (km) |
| 6 | `log_dist_cbd` | float64 | 0.1684 – 4.141 | log1p(dist_cbd_km) giảm lệch và đa cộng tuyến |
| 7 | `dist_cbd_road_km` | float64 | 0.6594 – 92.11 | Khoảng cách đường bộ OSRM tới Chợ Bến Thành (km) |
| 8 | `duration_cbd_min` | float64 | 1.02 – 86.22 | Thời gian lái xe OSRM tới Chợ Bến Thành (phút) |
| 9 | `dist_metro_km` | float64 | 0.1235 – 60.47 | Khoảng cách tới ga Metro số 1 gần nhất (km) |
| 10 | `near_metro_2km` | int64 | 0 – 1 | Cờ 1 nếu nằm trong bán kính 2 km quanh ga Metro số 1 |
| 11 | `metro_proximity_2km` | float64 | 0 – 1.877 | Độ gần ga Metro: max(0, 2.0 - dist_metro_km) |
| 12 | `dist_bus_m` | float64 | 0.7 – 2443 | Khoảng cách tới trạm xe buýt OSM gần nhất (m) |
| 13 | `bus_stops_500m` | int64 | 0 – 40 | Số trạm xe buýt OSM trong bán kính 500 m |
| 14 | `dist_heritage_km` | float64 | 0.0061 – 7.117 | Khoảng cách tới di tích/bảo tàng OSM gần nhất (km) |
| 15 | `heritage_count_1km` | int64 | 0 – 33 | Số di tích/bảo tàng OSM trong bán kính 1 km |
| 16 | `dist_chronic_flood_m` | float64 | 24.3 – 4.607e+04 | Khoảng cách tới điểm ngập lặp >= 2 lần (m) |
| 17 | `flood_score_1km` | float64 | 0 – 52.07 | Điểm trọng số ngập trong bán kính 1 km |
| 18 | `dist_water_m` | float64 | 1.3 – 1.575e+04 | Khoảng cách tới sông/kênh gần nhất DataSuds (m) |
| 19 | `elevation_m` | float64 | -18 – 34 | Cao độ DEM Open-Meteo (m so với mực nước biển) |
| 20 | `dist_major_road_m` | float64 | 1 – 1030 | Khoảng cách tới trục đường lớn OSM gần nhất (m) |
| 21 | `osm_road_tier` | str | Chưa xác định (>100m), Hẻm/Nội bộ (service/unclassified), Khu dân cư (residential), Liên khu (secondary/tertiary), Trục chính (trunk/primary) | Phân bậc đường OSM gần nhất (trong 100 m) |

## 5. Đặc trưng mô hình chốt `kaggle_final` (`FS1`, `FS3`, `FS4`)

- **`FS1` (`Simple`):** `1` biến (`dien_tich_m2`).
- **`FS3` (`Poly`):** `67` biến (gồm `23` biến One-Hot `qh_*` trên 24 quận, nhóm tham chiếu `Huyện Bình Chánh`).
- **`FS4` (`LGBM_Tweedie`, `XGB`, `OLS`):** `86` biến (`FS3` + `19` biến văn bản siêu sang & `SpatialWardEncoder` OOF dưới đây).

| STT | Tên cột | Nhóm | Giải thích |
| :--- | :--- | :--- | :--- |
| 1 | `has_basement` | Văn bản siêu sang | Cờ văn bản: nhà có tầng hầm |
| 2 | `is_corner_2mt` | Văn bản siêu sang | Cờ văn bản: lô góc / 2 mặt tiền |
| 3 | `so_ham` | Văn bản siêu sang | Số lượng tầng hầm trích xuất từ văn bản |
| 4 | `has_elevator` | Văn bản siêu sang | Cờ văn bản: có thang máy |
| 5 | `has_compound_luxury` | Văn bản siêu sang | Cờ văn bản: khu compound / biệt lập cao cấp |
| 6 | `has_building_kw` | Văn bản siêu sang | Cờ văn bản: tòa nhà / building / căn hộ dịch vụ |
| 7 | `has_partial_thocu` | Văn bản siêu sang | Cờ văn bản: đất thổ cư một phần |
| 8 | `log_hdt_trieu_thang` | Văn bản siêu sang | log1p giá trị hợp đồng thuê (triệu VNĐ/tháng) |
| 9 | `has_hdt` | Văn bản siêu sang | Cờ văn bản: có sẵn hợp đồng thuê / dòng tiền |
| 10 | `oof_dcl_te_log_pm2` | OOF Spatial | Target encoding đơn giá log theo cụm KMeans quận |
| 11 | `oof_dcl_tier` | OOF Spatial | Hạng phân khúc của cụm KMeans nội quận |
| 12 | `oof_dist_wealth_cluster_km` | OOF Spatial | Khoảng cách tới cụm KMeans giá cao (km) |
| 13 | `oof_subdist_te_log_pm2` | OOF Spatial | Target encoding đơn giá log theo tiểu khu |
| 14 | `oof_ward_te_log_pm2` | OOF Spatial | Target encoding đơn giá log theo phường/xã |
| 15 | `oof_knn5_log_pm2` | OOF Spatial | Đơn giá log trung bình 5 láng giềng gần nhất |
| 16 | `oof_knn15_log_pm2` | OOF Spatial | Đơn giá log trung bình 15 láng giềng gần nhất |
| 17 | `oof_knn5_log1p_price` | OOF Spatial | Tổng giá log trung bình 5 láng giềng gần nhất |
| 18 | `oof_knn5_same_type_log_pm2` | OOF Spatial | Đơn giá log 5 láng giềng cùng loại BĐS |
| 19 | `oof_knn1_dist_km` | OOF Spatial | Khoảng cách tới láng giềng gần nhất (km) |
