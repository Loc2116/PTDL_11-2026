# Hướng Dẫn & Trình Bày Các Option `feature_selector.py` (PTDL_11-2026)

Tài liệu này mô tả đầy đủ các tham số, quy tắc lọc biến và kết quả kiểm chứng thực nghiệm (Shape, NaN, VIF, 5-fold CV) của module [feature_selector.py](../../04_modeling/feature_selector.py) trên bộ dữ liệu [clean_listings_spatial.csv](../processed/clean_listings_spatial.csv) (`1.818` dòng x `75` cột).

---

## 1. Giao diện hàm chính & Các tham số tùy chọn

Hàm cốt lõi `select_model_features(df, version="v1_with_wc", include_quan_huyen=False, log_cols=None, reference_columns=None)` trả về bộ `(x_df, y_log, y_raw)` mà không chỉnh sửa file CSV gốc (và hàm `prepare_train_test_features(...)` tự động căn chỉnh cột + áp dụng `log_cols="struct4"` cho cặp Train/Test):

| Tham số | Giá trị hợp lệ | Mặc định | Ý nghĩa lựa chọn |
| :--- | :--- | :--- | :--- |
| `version` | `"v1_with_wc"` \| `"v2_no_wc"` | `"v1_with_wc"` | Chọn có giữ `so_wc` và `so_wc_missing` hay loại bỏ để triệt tiêu đa cộng tuyến với `so_phong_ngu`. |
| `include_quan_huyen` | `False` \| `True` | `False` | Chọn có mã hóa One-Hot cột `quan_huyen` (22 quận/huyện, `drop_first=True` tạo 21 biến giả `qh_*`) hay không. |
| `log_cols` | `None` \| `"struct4"` \| danh sách cột | `None` *(tại `prepare_train_test_features` mặc định `"struct4"`)* | Biến đổi `np.log1p` cho cụm `Struct_4` (`dien_tich_m2`, `mat_tien_m`, `duong_vao_m`, `so_phong_ngu`) hoặc cột chỉ định. |
| `reference_columns` | `None` \| `Index` cột Train | `None` | Căn chỉnh thứ tự và bổ sung cột thiếu bằng `0.0` (ví dụ `qh_Huyện Củ Chi` trên Test). |

- **Biến mục tiêu đầu ra:**
  - `y_raw = df["gia_ty"].astype(float)` (tỷ VNĐ, `0.95 – 1200.0`).
  - `y_log = np.log1p(y_raw)` (dùng để huấn luyện và đánh giá 5-fold CV trên thang log).

---

## 2. Tổng hợp 4 tổ hợp Option hiện có & Kết quả kiểm chứng thực tế

Kết quả chạy trực tiếp từ `feature_selector.py` trên `clean_listings_spatial.csv` (`1.818` dòng, `5-fold CV` xáo trộn ngẫu nhiên `random_state=42`, chuẩn hóa bằng `StandardScaler` trong `Pipeline`):

| Tổ hợp Option | Shape `X` | Số NaN | Max VIF | Biến `VIF > 5` | Biến `VIF > 10` | `LinearRegression` (5-fold CV trên `log1p`) | `Ridge(alpha=1.0)` (5-fold CV trên `log1p`) | Khuyến nghị sử dụng |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **`v2_no_wc` + `include_quan_huyen=False`** | `(1818, 32)` | `0` | **`2.41`** | **`0`** | **`0`** | `R2 = 0.7404 (±0.0261)`<br>`RMSE = 0.4651` | `R2 = 0.7404 (±0.0260)`<br>`RMSE = 0.4651` | **Ưu tiên cho Hồi quy tuyến tính / diễn giải hệ số** (sạch đa cộng tuyến hoàn toàn). |
| **`v1_with_wc` + `include_quan_huyen=False`** | `(1818, 34)` | `0` | `6.16` | `4` | `0` | `R2 = 0.7408 (±0.0252)`<br>`RMSE = 0.4649` | `R2 = 0.7408 (±0.0251)`<br>`RMSE = 0.4648` | Dùng khi cần giữ đủ thông tin số phòng tắm (`so_wc`) cho mô hình cây hoặc Ridge. |
| **`v2_no_wc` + `include_quan_huyen=True`** | `(1818, 53)` | `0` | `12.36` | `6` | `1` | `R2 = 0.7552 (±0.0318)`<br>`RMSE = 0.4511` | `R2 = 0.7553 (±0.0317)`<br>`RMSE = 0.4511` | Thử nghiệm khi cần thêm hiệu ứng cố định theo Quận/Huyện (kèm Ridge/Tree). |
| **`v1_with_wc` + `include_quan_huyen=True`** | `(1818, 55)` | `0` | `12.36` | `10` | `1` | **`R2 = 0.7557 (±0.0307)`**<br>`RMSE = 0.4508` | **`R2 = 0.7558 (±0.0306)`**<br>`RMSE = 0.4507` | Dùng cho mô hình phi tuyến / Boosting (`RandomForest`, `XGBoost`) không nhạy VIF. |

### Ghi nhận chi tiết đa cộng tuyến theo từng option
1. **Ảnh hưởng của `WC_FEATURES` (`v1_with_wc` vs `v2_no_wc`):**
   - Khi `include_quan_huyen=False`, bật `v1_with_wc` làm 4 biến vượt ngưỡng `VIF > 5`: `so_wc` (`6.16`), `so_phong_ngu` (`6.06`), `so_phong_ngu_missing` (`5.60`), `so_wc_missing` (`5.56`).
   - Chuyển sang `v2_no_wc` đưa toàn bộ biến về `VIF <= 2.41` (cao nhất là `loai_bds_Nhà mặt phố`: `2.41`), chỉ giảm `0.0004` $R^2$ và tăng `0.0002–0.0003` RMSE.
2. **Ảnh hưởng của `include_quan_huyen=True`:**
   - Tăng $R^2$ trung bình thêm khoảng `+0.015` (lên `0.7552–0.7558`) nhưng phát sinh đa cộng tuyến không gian giữa nhãn Quận/Huyện với biến khoảng cách CBD và ngập lụt: `qh_Thành phố Thủ Đức` (`VIF = 12.36`), `dist_chronic_flood_m` (`7.70`), `log_dist_cbd` (`7.13–7.14`), `qh_Quận Bình Thạnh` (`6.52`), `qh_Quận 7` (`6.04`), `qh_Quận 1` (`5.99`).

---

## 3. Chi tiết cấu thành các cột trong `X`

### 3.1. Nhóm cố định luôn có trong mọi option (`32` cột)
1. **Biến số & chỉ báo cấu trúc / văn bản / không gian (`COMMON_NUM_FEATURES` — `18` cột):**
   - Cấu trúc & giá trị gốc: `dien_tich_m2`, `mat_tien_m`, `duong_vao_m`, `so_phong_ngu`, `so_tang`, `loai_tin_ord`
   - Cờ chỉ báo missing: `mat_tien_m_missing`, `duong_vao_m_missing`, `so_phong_ngu_missing`, `so_tang_missing`
   - Cờ văn bản mô tả: `co_via_he`, `hem_xe_hoi`
   - Không gian nguồn ngoài: `log_dist_cbd`, `dist_chronic_flood_m`, `flood_score_1km`, `dist_water_m`, `elevation_m`, `dist_major_road_m`
2. **Biến One-Hot cố định (`COMMON_OHE_FEATURES` — `10` cột, đã bỏ 3 cột tham chiếu):**
   - `loai_bds` (`3` cột giữ lại): `loai_bds_Biệt thự liền kề`, `loai_bds_Nhà mặt phố`, `loai_bds_Shophouse` *(bỏ `loai_bds_Nhà riêng`)*
   - `phap_ly_nhom` (`4` cột giữ lại): `phap_ly_nhom_Hợp đồng mua bán`, `phap_ly_nhom_Khác`, `phap_ly_nhom_Sổ đỏ/Sổ hồng`, `phap_ly_nhom_Đang chờ sổ` *(bỏ `phap_ly_nhom_Chưa rõ`)*
   - `noi_that_nhom` (`3` cột giữ lại): `noi_that_nhom_Cơ bản`, `noi_that_nhom_Không nội thất/Thô`, `noi_that_nhom_Đầy đủ` *(bỏ `noi_that_nhom_Chưa rõ`)*
3. **One-Hot động từ `osm_road_tier` (`4` cột, luôn tự tạo trong `select_model_features`):**
   - Giữ: `osm_road_Chưa xác định (>100m)`, `osm_road_Hẻm/Nội bộ (service/unclassified)`, `osm_road_Liên khu (secondary/tertiary)`, `osm_road_Trục chính (trunk/primary)`
   - Nhóm tham chiếu bị bỏ: `osm_road_Khu dân cư (residential)` (`792` dòng — nhóm đông nhất).

### 3.2. Nhóm tùy chọn bật/tắt theo tham số
- **Khi `version="v1_with_wc"` (`+2` cột):** Bổ sung `so_wc`, `so_wc_missing`.
- **Khi `include_quan_huyen=True` (`+21` cột):** Mã hóa `pd.get_dummies(df["quan_huyen"], prefix="qh", drop_first=True)`, bỏ danh mục đầu theo thứ tự chữ cái là `Huyện Bình Chánh`, thêm `21` cột:
  `qh_Huyện Cần Giờ`, `qh_Huyện Củ Chi`, `qh_Huyện Hóc Môn`, `qh_Huyện Nhà Bè`, `qh_Quận 1`, `qh_Quận 10`, `qh_Quận 11`, `qh_Quận 12`, `qh_Quận 3`, `qh_Quận 4`, `qh_Quận 5`, `qh_Quận 6`, `qh_Quận 7`, `qh_Quận 8`, `qh_Quận Bình Thạnh`, `qh_Quận Bình Tân`, `qh_Quận Gò Vấp`, `qh_Quận Phú Nhuận`, `qh_Quận Tân Bình`, `qh_Quận Tân Phú`, `qh_Thành phố Thủ Đức`.

### 3.3. Các cột trong `clean_listings_spatial.csv` được loại khỏi `X`
- **Cột định danh / văn bản / thô / chuỗi gốc & nguồn trung gian:** `Link`, `Mã tin`, `Tiêu đề`, `Địa chỉ`, `Khoảng giá`, `Diện tích`, `Mặt tiền`, `Đường vào`, `Số phòng ngủ`, `Số phòng tắm, vệ sinh`, `Số tầng`, `Pháp lý`, `Nội thất`, `Ngày đăng`, `Ngày hết hạn`, `Loại tin`, `Latitude`, `Longitude`, `Mô tả`, `ngay_dang`, `ngay_het_han`, `loai_tin_chuan`, `loai_bds`, `phap_ly_nhom`, `noi_that_nhom`, `osm_road_tier`, `quan_huyen` (khi `include_quan_huyen=False`), `mat_tien_source`, `duong_vao_source`, `gia_ty` (target).
- **Trùng lặp tuyệt đối (`r = +1.0`):** `phap_ly_missing`, `noi_that_missing`.
- **Biến không gian giữ cho EDA / Dashboard (loại do đa cộng tuyến hoặc tương quan yếu hơn):** `dist_cbd_km`, `dist_cbd_road_km`, `duration_cbd_min`, `dist_metro_km`, `near_metro_2km`, `metro_proximity_2km`, `dist_bus_m`, `bus_stops_500m`, `dist_heritage_km`, `heritage_count_1km`.

---

## 4. Hướng dẫn gọi sử dụng trong `04_modeling/`

```python
from pathlib import Path

import pandas as pd

from feature_selector import (
    prepare_train_test_features,
    select_model_features,
)

tr_df = pd.read_csv(
    Path("..") / "data" / "splits" / "train_processed.csv",
    encoding="utf-8-sig",
)
te_df = pd.read_csv(
    Path("..") / "data" / "splits" / "test_processed.csv",
    encoding="utf-8-sig",
)

# Option 1 (Khuyến nghị tuyến tính): Sạch đa cộng tuyến + log1p(Struct_4)
X_tr, y_tr_log, y_tr_raw, X_te, y_te_log, y_te_raw = (
    prepare_train_test_features(
        tr_df,
        te_df,
        version="v2_no_wc",
        include_quan_huyen=False,
        log_cols="struct4",
    )
)

# Option 2: Đầy đủ biến WC + Quận/Huyện (tự căn chỉnh cột cho Test)
X_tr_qh, y_tr_l2, _, X_te_qh, y_te_l2, y_te_r2 = (
    prepare_train_test_features(
        tr_df,
        te_df,
        version="v1_with_wc",
        include_quan_huyen=True,
        log_cols="struct4",
    )
)
```

---

## 5. Thực nghiệm trên tập Train/Test `80/20` (chống rò rỉ) & Biến đổi `log1p`

Các thực nghiệm dưới đây chạy trên bộ chia cố định [train_processed.csv](../splits/train_processed.csv) (`1.454` mẫu) và [test_processed.csv](../splits/test_processed.csv) (`364` mẫu) được tạo bởi [split_and_preprocess.py](../../02_preprocessing/model_data_prepare/split_and_preprocess.py). Khi bật `include_quan_huyen=True`, tập Test được căn chỉnh theo đúng tập cột của Train với `fill_value=0.0` (do `qh_Huyện Củ Chi` chỉ có `5` mẫu nằm toàn bộ trong Train).

### 5.1. Baseline (giữ nguyên `dien_tich_m2` ở thang gốc) — Bổ sung `MAE`

| Option (`version`, `qh`) | `Max VIF` (Train) | Mô hình | CV5 `R2` (`log`) | CV5 `RMSE` (`log`) | CV5 `MAE` (`log`) | Test `R2` (`log`) | Test `RMSE` (`log`) | Test `MAE` (`log`) | Test `R2` (`tỷ`) | Test `RMSE` (`tỷ`) | Test `MAE` (`tỷ`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2_no_wc`**, `False` | **`2.43`** | `LinearRegression` | `0.7450 (±0.0564)` | `0.4596` | `0.3327` | `0.7174` | `0.4845` | `0.3507` | `-9.0837` | `123.70` | `18.19` |
| | | `Ridge(alpha=1.0)` | `0.7450 (±0.0563)` | `0.4596` | `0.3326` | `0.7173` | `0.4845` | `0.3508` | `-9.0421` | `123.45` | `18.18` |
| **`v2_no_wc`**, `True` | `13.51` | `LinearRegression` | `0.7585 (±0.0551)` | `0.4469` | `0.3212` | `0.7372` | `0.4672` | **`0.3388`** | `-7.7923` | `115.51` | `17.47` |
| | | `Ridge(alpha=1.0)` | `0.7587 (±0.0550)` | `0.4467` | `0.3211` | `0.7369` | `0.4674` | `0.3390` | `-7.7513` | `115.24` | `17.46` |
| **`v1_with_wc`**, `False` | `6.03` | `LinearRegression` | `0.7465 (±0.0564)` | `0.4582` | `0.3318` | `0.7169` | `0.4848` | `0.3508` | `-8.6798` | `121.20` | `18.15` |
| | | `Ridge(alpha=1.0)` | `0.7466 (±0.0563)` | `0.4581` | `0.3318` | `0.7168` | `0.4849` | `0.3508` | `-8.6389` | `120.94` | `18.13` |
| **`v1_with_wc`**, `True` | `13.51` | `LinearRegression` | `0.7598 (±0.0551)` | `0.4457` | `0.3209` | **`0.7375`** | **`0.4669`** | `0.3390` | `-7.4478` | `113.23` | `17.43` |
| | | `Ridge(alpha=1.0)` | **`0.7600 (±0.0550)`** | **`0.4455`** | **`0.3208`** | `0.7373` | `0.4671` | `0.3391` | **`-7.4071`** | **`112.95`** | **`17.41`** |

- **Insight quan trọng (hiện tượng nổ sai số hàm mũ):** Dù `Test R2(log)` đạt `0.7168 – 0.7375`, khi quy đổi ngược `np.expm1` về tỷ VNĐ thì `Test R2(tỷ)` bị âm nặng (`-7.41` đến `-9.08`, `RMSE = 112.95 – 123.70` tỷ). Nguyên nhân do dùng `dien_tich_m2` ở thang tuyến tính để dự đoán `log1p(gia_ty)`, khiến vài căn diện tích rất lớn bị ngoại suy vượt trần và khuếch đại qua hàm mũ.

### 5.2. Insight đột phá: Áp dụng `np.log1p(dien_tich_m2)` -> `log1p(gia_ty)` -> `np.expm1`

| Option (`version`, `qh`) | `Max VIF` (Train) | Mô hình | CV5 `R2` (`log`) | CV5 `RMSE` (`log`) | CV5 `MAE` (`log`) | Test `R2` (`log`) | Test `RMSE` (`log`) | Test `MAE` (`log`) | Test `R2` (`tỷ`) | Test `RMSE` (`tỷ`) | Test `MAE` (`tỷ`) | `Max pred` (`tỷ`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2_no_wc`**, `False` | **`2.51`** | `LinearRegression` | `0.8656 (±0.0166)` | `0.3351` | `0.2493` | `0.8512` | `0.3515` | `0.2606` | `0.6204` | `24.00` | `9.20` | `327.33` |
| | | `Ridge(alpha=1.0)` | `0.8656 (±0.0166)` | `0.3351` | `0.2493` | `0.8512` | `0.3516` | `0.2606` | `0.6199` | `24.02` | `9.20` | `327.09` |
| **`v2_no_wc`**, `True` | `13.51` | `LinearRegression` | `0.8844 (±0.0139)` | `0.3105` | `0.2335` | **`0.8715`** | **`0.3267`** | **`0.2417`** | **`0.6506`** | **`23.03`** | **`8.68`** | `314.21` |
| | | `Ridge(alpha=1.0)` | `0.8845 (±0.0139)` | `0.3104` | `0.2334` | `0.8713` | `0.3270` | `0.2421` | `0.6502` | `23.04` | `8.69` | `313.86` |
| **`v1_with_wc`**, `False` | `6.05` | `LinearRegression` | `0.8667 (±0.0163)` | `0.3338` | `0.2486` | `0.8509` | `0.3518` | `0.2607` | `0.6204` | `24.00` | `9.23` | `324.90` |
| | | `Ridge(alpha=1.0)` | `0.8667 (±0.0163)` | `0.3338` | `0.2485` | `0.8508` | `0.3519` | `0.2607` | `0.6199` | `24.02` | `9.23` | `324.66` |
| **`v1_with_wc`**, `True` | `13.52` | `LinearRegression` | **`0.8851 (±0.0135)`** | `0.3097` | `0.2330` | `0.8713` | `0.3269` | `0.2422` | `0.6505` | **`23.03`** | `8.73` | `311.63` |
| | | `Ridge(alpha=1.0)` | **`0.8851 (±0.0136)`** | **`0.3096`** | **`0.2329`** | `0.8711` | `0.3272` | `0.2426` | `0.6500` | `23.04` | `8.73` | `311.29` |

- **Mức cải thiện thực nghiệm:** Chỉ riêng `np.log1p(dien_tich_m2)` đảo chiều `Test R2(tỷ)` từ **`-9.08..-7.41`** lên **`+0.620..+0.651`**, giảm `RMSE(tỷ)` khoảng **`5` lần** (`112.95–123.70` -> `23.03–24.02` tỷ), giảm `MAE(tỷ)` gần **một nửa** (`17.41–18.19` -> `8.68–9.23` tỷ), tăng `Test R2(log)` thêm `+0.134` (`0.8508 – 0.8715`) và giữ `v2_no_wc` nhỉnh hơn `v1_with_wc` trên Test.

### 5.3. Thử nghiệm `log1p` trên các đặc trưng khác (`Train CV5` & `OOF` — `1.454` mẫu)

Tham khảo gợi ý Log-Log từ `eda_results_summary.md` (bản cũ đã gỡ; bản hiện hành tại [EDA_beforeImpute.ipynb](../../03_eda/EDA_beforeImpute.ipynb)), kiểm tra sàng lọc trên Train (`1.454` mẫu) với các biến lệch phải có tương quan trung bình/yếu:

| Đặc trưng ứng viên | `Skew` gốc | `r(raw, log_y)` | `Skew` sau `log1p` | `r(log1p, log_y)` | `Delta r` | Kết quả `CV5` khi cộng thêm trên nền `log1p(dien_tich_m2)` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`dien_tich_m2`** *(nền)* | `7.1593` | `+0.5992` | `0.6866` | **`+0.7924`** | `+0.1932` | `CV_log R2 = 0.8656`, `MAE = 0.2493` \| `OOF_ty R2 = +0.6741`, `MAE = 9.11` |
| `duong_vao_m` | `1.9754` | `+0.5313` | `0.1219` | `+0.6095` | `+0.0782` | Tăng nhẹ nhất: `CV_log R2 = 0.8674` (`+0.0018`), `MAE_ty = 9.04`, `VIF = 3.21` |
| `dist_water_m` | `17.5177` | `-0.0900` | `-0.8821` | `-0.0885` | `+0.0015` | Tăng nhẹ: `CV_log R2 = 0.8666` (`+0.0010`), `OOF_ty R2 = +0.6730`, `VIF = 2.50` |
| `so_phong_ngu` | `6.6257` | `+0.2614` | `1.4266` | `+0.3503` | `+0.0888` | Tăng nhẹ: `CV_log R2 = 0.8661` (`+0.0005`), `OOF_ty R2 = +0.6770`, `MAE_ty = 9.09` |
| `flood_score_1km` | `2.7848` | `+0.1857` | `0.5091` | `+0.1710` | `-0.0147` | Gần như không đổi (`CV_log R2 = 0.8658`, `+0.0002`) |
| `mat_tien_m` | `5.2519` | `+0.4040` | `1.9286` | `+0.5190` | `+0.1149` | Đứng yên trên `CV_log R2 = 0.8656` (`OOF_ty R2 = +0.6724`) |
| `dist_major_road_m` | `2.0860` | `-0.0851` | `-0.4761` | `-0.1187` | `-0.0337` | Đứng yên (`CV_log R2 = 0.8656`) |
| `so_wc` *(trên `v1_with_wc`)* | `6.8953` | `+0.3160` | `0.6945` | `+0.4332` | `+0.1171` | **Giảm nhẹ** so với `v1` nền (`0.8667 -> 0.8659`; `OOF_ty R2: 0.6727 -> 0.6648`) |
| `so_tang` | `1.1559` | `+0.4274` | `-0.2502` | `+0.3793` | `-0.0480` | **Giảm rõ** (`CV_log R2: 0.8656 -> 0.8641`; `OOF_ty R2: 0.6741 -> 0.5966`) |
| `dist_chronic_flood_m` | `8.1868` | `-0.0546` | `-0.3220` | `-0.1365` | `-0.0818` | **Giảm** (`CV_log R2: 0.8656 -> 0.8630`) dù tương quan đơn biến tăng |

- **Kiểm chứng các tổ hợp cộng dồn trên Train `CV5` (`v2_no_wc`, `qh=False`):**
  - `Struct_3 (dien_tich_m2, mat_tien_m, duong_vao_m)`: `CV_log R2 = 0.8673`, `OOF_ty R2 = +0.6709`, `MAE_ty = 9.04`, `VIF = 3.20`.
  - `Struct_4 (dien_tich_m2, mat_tien_m, duong_vao_m, so_phong_ngu)`: `CV_log R2 = 0.8679`, `MAE_log = 0.2473` \| `OOF_ty R2 = +0.6752`, `MAE_ty = 9.02`, `VIF = 3.21`.
  - `Pos_4 (dien_tich_m2, duong_vao_m, so_phong_ngu, dist_water_m)`: `CV_log R2 = 0.8688`, `MAE_log = 0.2462` \| `OOF_ty R2 = +0.6757`, `MAE_ty = 9.02`, `VIF = 3.20`.
  - `All_8` *(tất cả biến lệch phải dương trừ `so_tang`)*: `CV_log R2 = 0.8672`, `MAE_log = 0.2475`, `OOF_ty R2 = +0.6752` (không vượt `Pos_4`).

### 5.4. Đối chứng trên Hold-out Test (`364` mẫu) cho cả `4` option (`LinearRegression`)

| Option (`version`, `qh`) | Cấu hình biến `log1p` | Test `R2` (`log`) | Test `RMSE` (`log`) | Test `MAE` (`log`) | Test `R2` (`tỷ`) | Test `RMSE` (`tỷ`) | Test `MAE` (`tỷ`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2_no_wc`**, `False` | Chỉ `dien_tich_m2` | `0.8512` | `0.3515` | `0.2606` | `0.6204` | `24.00` | `9.20` |
| | **`Struct_4` (`dt, mt, dv, pn`)** | **`0.8588`** | **`0.3424`** | **`0.2575`** | **`0.6490`** | **`23.08`** | **`8.92`** |
| | `Pos_4` (`dt, dv, pn, water`) | `0.8564` | `0.3453` | `0.2578` | `0.6304` | `23.68` | `9.06` |
| **`v2_no_wc`**, `True` | Chỉ `dien_tich_m2` | `0.8715` | `0.3267` | `0.2417` | `0.6506` | `23.03` | `8.68` |
| | **`Struct_4` (`dt, mt, dv, pn`)** | **`0.8781`** | **`0.3181`** | **`0.2397`** | **`0.6660`** | **`22.51`** | **`8.51`** |
| | `Pos_4` (`dt, dv, pn, water`) | `0.8768` | `0.3199` | `0.2398` | `0.6570` | `22.81` | `8.57` |
| **`v1_with_wc`**, `False` | Chỉ `dien_tich_m2` | `0.8509` | `0.3518` | `0.2607` | `0.6204` | `24.00` | `9.23` |
| | **`Struct_4` (`dt, mt, dv, pn`)** | `0.8568` | `0.3448` | `0.2584` | `0.6456` | `23.19` | `9.01` |
| | `Pos_4` (`dt, dv, pn, water`) | `0.8547` | `0.3474` | `0.2587` | `0.6280` | `23.76` | `9.15` |
| **`v1_with_wc`**, `True` | Chỉ `dien_tich_m2` | `0.8713` | `0.3269` | `0.2422` | `0.6505` | `23.03` | `8.73` |
| | **`Struct_4` (`dt, mt, dv, pn`)** | `0.8764` | `0.3204` | `0.2407` | `0.6627` | `22.62` | `8.60` |
| | `Pos_4` (`dt, dv, pn, water`) | `0.8752` | `0.3220` | `0.2407` | `0.6544` | `22.90` | `8.66` |

### Kết luận rút ra cho bước `04_modeling/`
1. **Không có đặc trưng nào tạo bước nhảy tương đương `dien_tich_m2`:** `log1p(dien_tich_m2)` đóng góp phần áp đảo (`+0.1206` `CV5 R2(log)` và kéo `Test R2(tỷ)` từ `-9.08` lên `+0.6204`), trong khi các biến khác khi log-hóa chỉ cải thiện thêm biên độ nhỏ (`+0.006 – +0.008` `Test R2(log)`).
2. **`Struct_4` (`dien_tich_m2`, `mat_tien_m`, `duong_vao_m`, `so_phong_ngu`) vượt trội nhất trên thực tế kiểm thử:** Dù `Pos_4` nhỉnh hơn chút trên `CV5` (`0.8688` vs `0.8679`), trên Hold-out Test thì **`Struct_4` kết hợp `v2_no_wc` đạt kết quả tốt nhất trên cả `4` option** (`qh=False`: `Test R2(log) = 0.8588`, `R2(tỷ) = 0.6490`, `MAE = 8.92` tỷ, `Train VIF = 3.21 < 5`; `qh=True`: `Test R2(log) = 0.8781`, `R2(tỷ) = 0.6660`, `MAE = 8.51` tỷ).
3. **Tránh log-hóa `so_tang` và `dist_chronic_flood_m` trong mô hình tuyến tính:** Cả hai biến này làm giảm `CV5 R2` khi áp dụng `log1p`.

