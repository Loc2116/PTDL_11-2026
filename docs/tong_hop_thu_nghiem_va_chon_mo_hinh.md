# Thực nghiệm đặc trưng không gian và lựa chọn mô hình - Võ Đình Kiên

> **Cập nhật chốt mô hình chính thức (`kaggle_final`, commit `d1801e9`):** Bản thực nghiệm chốt cuối của nhóm nằm tại [04_modeling/kaggle_final/](../04_modeling/kaggle_final/README.md) (**5 họ mô hình, loại bỏ `MLP`, 20 cấu hình trên `FS1–FS4`**). Quán quân toàn cục là **`LGBM_Tweedie` (`p=1,5`) trên `FS4`**: `OOF MAE = 7,8756 tỷ`, `Test MAE = 5,9448 tỷ`, `Test MedAE = 1,9159 tỷ`, `Test RMSE = 13,1675 tỷ`, `Test R² = 0,8857`, `Test R² log = 0,9189`. Toàn bộ nội dung bên dưới được giữ nguyên như **hồ sơ lịch sử** các chặng thử nghiệm `v1`, `v2`, ablation và đóng gói cục bộ trước đó.

Tài liệu này chỉ trình bày phần việc có bằng chứng gắn với Võ Đình Kiên (TV3): mã tạo đặc trưng không gian và dữ liệu ngoài, quy trình chia Train/Test chống rò rỉ, chọn và biến đổi đặc trưng, benchmark, phân tích sai số, thí nghiệm cải thiện đuôi giá, ablation và đóng gói mô hình. Phạm vi được đối chiếu với [phân công TV3](./team_assignment.md) và lịch sử Git: commit `58ffccf` chứa pipeline không gian, split, bộ chọn biến; commit `9241f6e` chứa kết quả benchmark, lỗi đuôi và ablation. Các tệp mã/kết quả được dẫn ngay trong từng mục. Phần thu thập, tiền xử lý cơ bản và notebook EDA của thành viên khác không nằm trong phạm vi. Các số liệu là kết quả đã lưu, chưa chạy lại khi viết tài liệu này. Đơn vị giá là tỷ VNĐ.

## Đầu vào của phần việc

Tôi nhận [dữ liệu sạch trung gian](../data/processed/clean_listings.csv) **1.839 dòng** và [dữ liệu thô](../data/raw/raw_listings.csv) để đối chiếu tọa độ, sau đó tạo [tập làm giàu không gian](../data/processed/clean_listings_spatial.csv) **1.818 dòng x 75 cột**. Việc đối chiếu dữ liệu thô ở đây chỉ phục vụ xác định **21 tọa độ Hà Nội sai còn sót**; mã loại các dòng này nằm trong [spatial_features.py](../02_preprocessing/model_data_prepare/spatial_features.py#L102), số liệu trong [nhật ký không gian](../data/handbook/spatial_feature_experiment_log.md). Tôi không nhận công thu thập hoặc làm sạch cơ bản của các tệp đầu vào.

## 1. Làm giàu bằng nguồn dữ liệu ngoài

Tôi xây dựng bước làm giàu không gian từ dữ liệu tin đăng đã qua tiền xử lý. Tất cả các lớp dữ liệu ngoài được ghép theo tọa độ tin đăng và cache trong `data/external/`. Tập đầu ra là **1.818 dòng, 75 cột**; bảng dữ liệu nguồn, đơn vị đo và khoảng giá trị của từng cột nằm trong [từ điển không gian](../data/handbook/spatial_features_dictionary.md) và [nhật ký thực nghiệm](../data/handbook/spatial_feature_experiment_log.md). Mã tải, chuyển hệ tọa độ và tính đặc trưng nằm trong [spatial_features.py](../02_preprocessing/model_data_prepare/spatial_features.py).


| Nguồn / phép ghép                                                  | Đặc trưng tạo ra                                                                                                 | Kết quả hoặc vai trò                                                                                                                                                                                                                              | Bằng chứng                                                                                                                                                  |
| ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Chợ Bến Thành làm mốc CBD; OSRM đường bộ                           | `dist_cbd_km`, `log_dist_cbd`, `dist_cbd_road_km`, `duration_cbd_min`                                            | OSRM có kết quả cho **1.818/1.818** tin, không cần fallback. `log_dist_cbd` tương quan **-0,3048** với `log1p(gia_ty)` và có VIF thấp hơn lựa chọn khoảng cách đường bộ trong tập biến tuyến tính.                                                | [Mã CBD/OSRM](../02_preprocessing/model_data_prepare/spatial_features.py#L252), [đối chứng CBD và VIF](../data/handbook/spatial_feature_experiment_log.md)                     |
| OpenStreetMap qua Overpass: Metro số 1, trạm bus, di tích/bảo tàng | Khoảng cách đến ga, độ gần ga trong 2 km, khoảng cách/số trạm bus trong 500 m, khoảng cách/số di tích trong 1 km | Nguồn cache ghi **14** ga Metro, **5.974** trạm bus và **234** điểm di tích đã khử trùng. `metro_proximity_2km` tương quan **+0,3145** với giá log; `heritage_count_1km` **+0,2683**. Đây là tương quan mô tả, không chứng minh quan hệ nhân quả. | [Mã truy vấn và ghép OSM](../02_preprocessing/model_data_prepare/spatial_features.py#L340), [thống kê nguồn và tương quan](../data/handbook/spatial_feature_experiment_log.md) |
| DataSuds IRD: điểm ngập và sông/kênh; DEM từ Open-Meteo/OpenTopo   | `dist_chronic_flood_m`, `flood_score_1km`, `dist_water_m`, `elevation_m`                                         | Chuyển điểm ngập từ VN-2000 sang WGS84; trong **425** quan sát có **238** điểm ngập lặp ít nhất hai lần. Nguồn này bổ sung bối cảnh ngập, thủy văn và cao độ.                                                                                     | [Mã chuyển hệ và tạo biến](../02_preprocessing/model_data_prepare/spatial_features.py#L482), [nhật ký và DOI nguồn](../data/handbook/spatial_feature_experiment_log.md)        |
| OpenStreetMap: mạng đường                                          | `dist_major_road_m`, `osm_road_tier` và các cột One-Hot cấp đường                                                | Phân cấp trục chính, đường liên khu, đường dân cư và hẻm/nội bộ; chọn nhóm đông nhất `Khu dân cư` làm tham chiếu để VIF nhóm đường dưới 5.                                                                                                        | [Mã OSM road](../02_preprocessing/model_data_prepare/spatial_features.py#L623), [thử nghiệm VIF](../data/handbook/spatial_feature_experiment_log.md)                           |

**Thử nghiệm chọn biến CBD.** So với `dist_cbd_road_km`, `log_dist_cbd` có skewness **-0,309** thay vì **+3,437**, tương quan với giá log mạnh hơn (**-0,3048** so với **-0,1985**) và VIF riêng khoảng **1,91** thay vì **3,56**. Vì vậy tập biến mô hình giữ `log_dist_cbd`; khoảng cách đường bộ vẫn có trong dữ liệu để tham khảo. [Bảng đối chứng](../data/handbook/spatial_feature_experiment_log.md), [mã chọn đặc trưng](../04_modeling/feature_selector.py).

Đoạn tạo biến CBD từ `Latitude` và `Longitude` trong [`add_cbd_features`](../02_preprocessing/model_data_prepare/spatial_features.py#L252):

```python
lat = df["Latitude"].to_numpy()
lon = df["Longitude"].to_numpy()
cbd_lat, cbd_lon = CBD_BEN_THANH
dist_km = haversine_km(lat, lon, cbd_lat, cbd_lon)
df["dist_cbd_km"] = np.round(dist_km, 4)
df["log_dist_cbd"] = np.round(np.log1p(dist_km), 4)
```

Đoạn tạo biến gần Metro và trạm bus từ tọa độ cùng điểm OSM trong [`add_transit_and_heritage_features`](../02_preprocessing/model_data_prepare/spatial_features.py#L340):

```python
d_metro = haversine_km(
    df["Latitude"].to_numpy()[:, None],
    df["Longitude"].to_numpy()[:, None],
    m_pts[None, :, 0],
    m_pts[None, :, 1],
).min(axis=1)
df["dist_metro_km"] = np.round(d_metro, 4)
df["near_metro_2km"] = (d_metro <= 2.0).astype(int)
df["metro_proximity_2km"] = np.round(
    np.maximum(0.0, 2.0 - d_metro), 4
)

b_tree = cKDTree(to_local_meters(b_pts[:, 0], b_pts[:, 1]))
d_bus, _ = b_tree.query(pts_df, k=1)
cnt_bus = b_tree.query_ball_point(pts_df, r=500.0)
df["dist_bus_m"] = np.round(d_bus, 1)
df["bus_stops_500m"] = [len(c) for c in cnt_bus]
```

Đoạn tính khoảng cách tới điểm ngập lặp và điểm ngập có trọng số trong bán kính 1 km, sau khi tọa độ điểm ngập được đổi sang WGS84 ([mã đầy đủ](../02_preprocessing/model_data_prepare/spatial_features.py#L482)):

```python
chronic_tree = cKDTree(
    to_local_meters(chronic_arr[:, 0], chronic_arr[:, 1])
)
d_chronic, _ = chronic_tree.query(pts_df, k=1)
df["dist_chronic_flood_m"] = np.round(d_chronic, 1)

all_tree = cKDTree(
    to_local_meters(all_pts_arr[:, 0], all_pts_arr[:, 1])
)
neighbors = all_tree.query_ball_point(pts_df, r=1000.0)
df["flood_score_1km"] = [
    round(float(w_arr[idxs].sum()), 2) if idxs else 0.0
    for idxs in neighbors
]
```

Đoạn phân cấp đường gần tài sản từ các tâm đường OSM ([mã đầy đủ](../02_preprocessing/model_data_prepare/spatial_features.py#L634)):

```python
d_loc, idx_loc = loc_tree.query(pts_df, k=1)
tiers_out = []
for i in range(len(df)):
    if d_maj[i] <= 100.0 and d_maj[i] <= d_loc[i]:
        tiers_out.append(maj_tiers[idx_maj[i]])
    elif d_loc[i] <= 100.0:
        tiers_out.append(loc_tiers[idx_loc[i]])
    else:
        tiers_out.append("Chưa xác định (>100m)")
df["osm_road_tier"] = tiers_out
```

### Cách ghép dữ liệu và giới hạn của đặc trưng nguồn ngoài

Tôi dùng tọa độ từng tin làm điểm truy vấn. Khoảng cách đường chim bay tính theo Haversine; khoảng cách điểm gần nhất và số điểm trong bán kính dùng cây không gian. OSRM cung cấp đường đi và thời gian ô tô đến mốc Chợ Bến Thành. Điểm ngập và đường thủy của DataSuds được tải về, chuyển từ VN-2000 sang WGS84 trước khi đo khoảng cách; cao độ được truy vấn DEM. OpenStreetMap/Overpass được dùng cho ga Metro, trạm bus, di tích và mạng đường. Các URL dịch vụ và hàm cache có trong [mã nguồn](../02_preprocessing/model_data_prepare/spatial_features.py#L25); các cache thực tế có trong [data/external](../data/external/); tên biến và đơn vị có trong [từ điển đặc trưng](../data/handbook/spatial_features_dictionary.md).

Tôi kiểm tra **0 NaN ở các cột mới** và OSRM thành công **1.818/1.818** dòng. Tương quan đơn biến không dùng làm bằng chứng giá tăng/giảm do chính hạ tầng hoặc ngập: các nguồn này đồng thời phản ánh vị trí nội thành và phân khúc. Vì vậy, các biến được giữ hoặc bỏ qua đối chứng VIF, CV và hold-out thay vì chỉ dựa vào hệ số tương quan. [Nhật ký kiểm tra dữ liệu và tương quan](../data/handbook/spatial_feature_experiment_log.md), [hàm kiểm tra VIF](../02_preprocessing/model_data_prepare/spatial_features.py#L740).

## 2. Đặc trưng từ văn bản, biến đổi log và thiết kế tập đánh giá

### Trích thêm thông tin từ văn bản tin đăng

Từ `Tiêu đề` và `Mô tả`, tôi khôi phục **160** mặt tiền và **56** đường vào bằng regex, có kiểm tra diện tích đối với mẫu kích thước `A x B` và loại cụm dễ bắt nhầm như “cách mặt tiền ... m”. Tôi lưu `mat_tien_source` và `duong_vao_source` để truy ngược nguồn giá trị, đồng thời tạo cờ `co_via_he` và `hem_xe_hoi` cho đặc điểm đường trước nhà. [Hàm trích xuất](../02_preprocessing/model_data_prepare/spatial_features.py#L120), [nhật ký số lượng](../data/handbook/spatial_feature_experiment_log.md).

Đoạn trích cờ mô tả, kiểm tra `A x B` và loại cụm gây nhầm đường vào (trích từ [`enrich_dimensions_from_text`](../02_preprocessing/model_data_prepare/spatial_features.py#L120); `text` là tiêu đề + mô tả đã chuyển chữ thường):

```python
text = (
    df["Tiêu đề"].fillna("") + " " + df["Mô tả"].fillna("")
).str.lower()
df["co_via_he"] = text.str.contains(
    r"vỉa hè|via he|lề đường", regex=True
).astype(int)
df["hem_xe_hoi"] = text.str.contains(
    r"hẻm xe hơi|xe tải|xe hơi tránh|hẻm nhựa|ô tô|oto|\bhxh\b",
    regex=True,
).astype(int)

pat_dim = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s*[xX×]\s*(\d+(?:[.,]\d+)?)\b"
)
for idx in df.index[df["mat_tien_m_missing"] == 1]:
    area = df.at[idx, "dien_tich_m2"]
    for match in pat_dim.finditer(text.at[idx]):
        a = _parse_vn_float(match.group(1))
        b = _parse_vn_float(match.group(2))
        ratio = (a * b) / max(area, 1.0)
        if 2.0 <= a <= 62.0 and 4.0 <= b <= 150.0:
            if 0.35 <= ratio <= 2.8:
                df.at[idx, "mat_tien_m"] = a
                df.at[idx, "mat_tien_source"] = "regex"
                break

pat_trap = re.compile(
    r"(?:cách|ra)\s+(?:mặt\s*tiền|đường\s*chính|hẻm)"
    r"\s+\d+(?:[.,]\d+)?\s*m"
)
for idx in df.index[df["duong_vao_m_missing"] == 1]:
    cleaned = pat_trap.sub(" ", text.at[idx])
    # Mã đầy đủ so khớp pat_dv và giới hạn 1-62 m.
```

Trong mã đầy đủ, mẫu mặt tiền tường minh được kiểm tra **trước** mẫu `A x B`; `cleaned` tiếp tục được so với mẫu độ rộng đường và giới hạn **1-62 m**. [Mã đầy đủ](../02_preprocessing/model_data_prepare/spatial_features.py#L150).

Sau khi [phân tích lỗi đuôi giá](../04_modeling/results/error_analysis.md), tôi tạo thêm **13 biến** từ văn bản nhằm nhận diện bất động sản siêu sang hoặc dòng tiền cho thuê. Nhóm cấu trúc gồm `has_basement`, `so_ham`, `has_elevator`, `is_corner_2mt`, `has_compound_luxury`, `has_building_kw`, `has_partial_thocu`. Nhóm diện tích sử dụng gồm `dtsd_missing`, `log_dtsd_m2`, `log_floor_area_ratio`. Nhóm hợp đồng thuê gồm `has_hdt`, `hdt_missing`, `log_hdt_trieu_thang`. Trước khi trích, mã che các cụm giá bán để không vô tình đưa nhãn mục tiêu từ mô tả vào đặc trưng. [Mã che giá và trích 13 biến](../04_modeling/tail_features.py#L75), [giải thích nhóm biến](../data/handbook/feature_engineering_summary.md).

Đoạn tính đại diện trong [`extract_luxury_text_features`](../04_modeling/tail_features.py#L133); các regex như `_DTSD_RE`, `_HDT_VAL_RE` và `_ELEVATOR_RE` được định nghĩa trong cùng module:

```python
raw_txt = (
    df["Tiêu đề"].fillna("").astype(str)
    + " " + df["Mô tả"].fillna("").astype(str)
).str.replace("\n", " ", regex=False)
clean_txt = raw_txt.map(_mask_sale_prices)
area = df["dien_tich_m2"].astype(float).clip(lower=1.0)

dtsd_vals = [
    _extract_first_num(_DTSD_RE, txt, 15.0, 15000.0)
    for txt in clean_txt
]
hdt_vals = [
    _extract_first_num(_HDT_VAL_RE, txt, 1.0, 2000.0)
    for txt in clean_txt
]
dtsd_s = pd.Series(dtsd_vals, index=df.index, dtype=float)
hdt_s = pd.Series(hdt_vals, index=df.index, dtype=float)
far = (dtsd_s / area).clip(lower=0.3, upper=15.0)

feats = pd.DataFrame({
    "has_elevator": clean_txt.str.contains(_ELEVATOR_RE).astype(float),
    "dtsd_missing": dtsd_s.isna().astype(float),
    "log_dtsd_m2": np.log1p(dtsd_s.fillna(0.0)),
    "log_floor_area_ratio": np.log1p(far.fillna(0.0)),
    "has_hdt": (
        clean_txt.str.contains(_HDT_ANY_RE) | hdt_s.notna()
    ).astype(float),
    "hdt_missing": hdt_s.isna().astype(float),
    "log_hdt_trieu_thang": np.log1p(hdt_s.fillna(0.0)),
}, index=df.index)
```

### Tạo split trước khi fit biến đổi

Tôi viết [split_and_preprocess.py](../02_preprocessing/model_data_prepare/split_and_preprocess.py) để chia 80/20 có phân tầng, `random_state=42`, tạo [1.454 train](../data/splits/train_processed.csv) và [364 test](../data/splits/test_processed.csv). Median điền khuyết và encoder được **fit trên Train**, sau đó mới transform cả Train và Test; cột Test được căn theo schema Train. Các đặc trưng không gian chỉ phụ thuộc tọa độ và cache ngoài được ghép theo từng dòng. Tập chia này được cố định xuyên suốt benchmark, tail improvement và ablation, còn vòng CV 5 fold chỉ thực hiện trong Train. [Mã split và fit-transform](../02_preprocessing/model_data_prepare/split_and_preprocess.py#L170), [notebook benchmark](../04_modeling/archive/v1_and_ablation/modeling_benchmark.ipynb).

### Đối chứng bốn chế độ log

Tôi tính Pearson trên **1.454 mẫu Train** ở bốn tổ hợp `X/Y`: gốc/gốc, gốc/log, log/gốc và log/log; Spearman dùng làm đối chứng thứ hạng vì không đổi dưới biến đổi đơn điệu. Với `dien_tich_m2`, Pearson tăng từ **0,5426** ở gốc/gốc lên **0,7924** ở log/log; `duong_vao_m` từ **0,2997** lên **0,6095**; `mat_tien_m` từ **0,3458** lên **0,5190**. Trong 20 biến số/thứ tự không âm, **14** đạt tương quan mạnh nhất ở log/log. [Bảng bốn chế độ](../data/handbook/correlation_4_regimes.md), [mã áp `log1p`](../04_modeling/feature_selector.py#L78).

Tôi không chốt phép biến đổi chỉ bằng tương quan. Trên `v2_no_wc`, LinearRegression và Ridge được thử với `raw_X/raw_Y`, `log6_X/raw_Y`, `raw_X/log_Y`, `log6_X/log_Y` và `Struct4_X/log_Y`, cả khi có và không có One-Hot quận/huyện. Huấn luyện trên giá gốc cho **63-79/364** dự đoán Test âm; chỉ log giá nhưng giữ `X` gốc gây dự đoán `expm1` tới **2.325-2.487** tỷ và Test R² giá gốc âm. `Struct4_X/log_Y` cho Test MAE **8,92** tỷ (không quận) hoặc **8,51** tỷ (có quận), nhỉnh hơn log thêm hai biến khoảng cách. Do đó tôi chọn log `dien_tich_m2`, `mat_tien_m`, `duong_vao_m`, `so_phong_ngu` và `gia_ty` cho benchmark ban đầu. [Bảng so sánh mô hình từng chế độ](../data/handbook/correlation_4_regimes.md), [mã định nghĩa `STRUCT4_LOG_COLS`](../04_modeling/feature_selector.py#L53).

Đoạn biến đổi đầu vào và nhãn trong [`select_model_features`](../04_modeling/feature_selector.py#L87):

```python
STRUCT4_LOG_COLS = (
    "dien_tich_m2",
    "mat_tien_m",
    "duong_vao_m",
    "so_phong_ngu",
)

for col in _resolve_log_cols(log_cols):
    if col in x_df.columns:
        if (x_df[col] < 0).any():
            raise ValueError(f"Cột {col} có giá trị âm, không log1p")
        x_df[col] = np.log1p(x_df[col])

y_raw = df["gia_ty"].astype(float)
y_log = np.log1p(y_raw)
```

## 3. Chọn đặc trưng và kiểm soát rò rỉ dữ liệu

Kiểm toán VIF phát hiện cặp phòng ngủ/WC tương quan khoảng **0,899**, hai cờ thiếu trùng với nhóm One-Hot `Chưa rõ`, cùng nhiều biến khoảng cách CBD gần tương đương. Biến thể `v2_no_wc` còn **32** biến, VIF lớn nhất **2,41**, trong khi `v1_with_wc` có **34** biến, VIF lớn nhất **6,16**; CV hồi quy tuyến tính chỉ giảm R² từ **0,7408** xuống **0,7404**. [Mã chọn biến/VIF](../04_modeling/feature_selector.py), [bảng đối chứng VIF và CV](../data/handbook/spatial_feature_experiment_log.md).

Tôi thử đủ bốn tổ hợp `v1/v2 × có/không có quận huyện`. Khi thêm 21 cột quận, CV R² của LinearRegression trên toàn tập tăng từ **0,7404** lên **0,7552** ở `v2`, nhưng Max VIF tăng từ **2,41** lên **12,36** do hiệu ứng vị trí chồng với khoảng cách CBD và ngập. Vì vậy `FS1_32` phục vụ đối chứng tuyến tính ít đa cộng tuyến, `FS2_53` kiểm tra lợi ích thêm quận, còn mô hình cây được thử với bộ giàu đặc trưng `FS3_65`. Tôi loại các cột ID, văn bản gốc, nhãn `gia_ty`, hai cờ thiếu trùng One-Hot và một nhóm tham chiếu mỗi cụm; việc loại cột được thực hiện khi dựng `X`, không thay đổi CSV gốc. [Bảng bốn option, danh sách cột và VIF](../data/handbook/feature_selector_options.md), [mã chọn cột](../04_modeling/feature_selector.py#L87).

Đoạn tạo biến giả đường và quận/huyện từ cột phân loại trong [`select_model_features`](../04_modeling/feature_selector.py#L87):

```python
road_dummies = pd.get_dummies(
    df["osm_road_tier"], prefix="osm_road", dtype=float
)
if ROAD_REF_CATEGORY in road_dummies.columns:
    road_dummies = road_dummies.drop(columns=[ROAD_REF_CATEGORY])
x_parts.append(road_dummies)

if include_quan_huyen:
    qh_dummies = pd.get_dummies(
        df["quan_huyen"], prefix="qh", drop_first=True, dtype=float
    )
    x_parts.append(qh_dummies)

x_df = pd.concat(x_parts, axis=1)
if reference_columns is not None:
    x_df = x_df.reindex(
        columns=list(reference_columns), fill_value=0.0
    )
```


| Bộ biến                     | Thành phần và mục đích                                                                                                   | Nguồn                                                                                                                                                                              |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `1_var_LogArea`             | Diện tích log làm mốc hồi quy đơn.                                                                                       | [Mã chọn biến](../04_modeling/feature_selector.py), [registry benchmark](../04_modeling/results/model_registry.json)                                                               |
| `FS1_32_CleanVIF`           | **32** biến cấu trúc, loại hình, pháp lý, nội thất, ngập/đường; bỏ WC và các cột gây đa cộng tuyến.                      | [Mã chọn biến](../04_modeling/feature_selector.py), [mô tả bộ biến](../data/handbook/feature_engineering_summary.md)                                                               |
| `FS2_53_WithQH`             | `FS1` cộng **21** cột One-Hot quận/huyện, bỏ một nhóm tham chiếu.                                                        | [Mã chọn biến](../04_modeling/feature_selector.py), [bảng benchmark](../04_modeling/results/benchmark_metrics.csv)                                                                 |
| `FS3_65_SpatialExt`         | **65** biến cho mô hình cây, thêm tọa độ và đặc trưng Metro, OSRM, bus, di tích; cho phép giữ một số biến tương quan.    | [Mã chọn biến](../04_modeling/feature_selector.py), [tổng hợp đặc trưng](../data/handbook/feature_engineering_summary.md)                                                          |
| `FS4_88` và `FS4_Pruned_87` | `FS3` cộng **13** biến văn bản và **10** biến cụm/láng giềng không gian. Bản rút gọn bỏ `oof_dcl_tier`, còn **87** biến. | [Mã tạo biến OOF](../04_modeling/tail_features.py), [notebook ablation](../04_modeling/archive/v1_and_ablation/feature_ablation_23.ipynb), [bảng ablation](../04_modeling/results/ablation_23_metrics.csv) |

Các biến giá khu vực và láng giềng có sử dụng nhãn (`target encoding`, KNN giá/m²) được tạo theo **out-of-fold**: mỗi fold chỉ dùng phần train tương ứng để tính đặc trưng cho phần validation; tập test dùng bộ mã hóa fit trên train. `SpatialWardEncoder` dùng cụm KMeans trong quận, mã hóa phân cấp tiểu vùng/phường và Haversine `BallTree` KNN; `build_fs4_cv_bundle` tạo bundle cho đánh giá. [Mã encoder và quy trình OOF](../04_modeling/tail_features.py#L193), [notebook thực nghiệm](../04_modeling/archive/v1_and_ablation/tail_improvement.ipynb). Pipeline chia **1.454 train / 364 test**, CV 5 fold với `random_state=42`. [Mã chia dữ liệu](../02_preprocessing/model_data_prepare/split_and_preprocess.py), [tệp split](../data/splits/train_processed.csv), [tệp test](../data/splits/test_processed.csv).

Chi tiết **10 biến không gian dựa trên nhãn**:


| Nhóm                     | Biến                                                                                                              | Ý tưởng và cơ chế tránh rò rỉ                                                                                                                            | Mã                                                                   |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| Cụm trong quận (3)       | `oof_dcl_te_log_pm2`, `oof_dist_wealth_cluster_km`, `oof_dcl_tier`                                                | KMeans riêng trong quận đủ mẫu; làm trơn trung bình log giá/m² theo cụm và tính khoảng cách tới cụm giá cao. Biến `tier` là mức rời rạc sau này bị loại. | [Hàm fit và transform cụm](../04_modeling/tail_features.py#L242)     |
| Địa giới phân cấp (2)    | `oof_subdist_te_log_pm2`, `oof_ward_te_log_pm2`                                                                   | Tách tiểu vùng Thủ Đức cũ và khóa phường theo tiểu vùng; target encoding có làm trơn và fallback lên cấp địa bàn rộng hơn.                               | [Hàm parse và mã hóa địa giới](../04_modeling/tail_features.py#L102) |
| Láng giềng Haversine (5) | `oof_knn5_log_pm2`, `oof_knn15_log_pm2`, `oof_knn5_log1p_price`, `oof_knn5_same_type_log_pm2`, `oof_knn1_dist_km` | BallTree tìm láng giềng theo tọa độ, có biến chỉ lấy cùng loại BĐS; giá láng giềng không bao gồm nhãn của hàng đang được dự đoán.                        | [Hàm KNN và bundle OOF](../04_modeling/tail_features.py#L256)        |

Đoạn tạo tiểu vùng và khóa phường từ cột `Địa chỉ` để các phường trùng tên ở quận khác nhau không bị gộp nhầm (trích từ [`parse_sub_district` và `parse_ward_keys`](../04_modeling/tail_features.py#L102)):

```python
addrs = df["Địa chỉ"].fillna("").astype(str).str.lower()
qhs = df["quan_huyen"].fillna("Khac").astype(str)
out = qhs.copy()
is_td = qhs == "Thành phố Thủ Đức"
for tag, kw in [
    ("ThuDuc_Quan2", "quận 2"),
    ("ThuDuc_Quan9", "quận 9"),
    ("ThuDuc_Cu", "thủ đức"),
]:
    mask = is_td & addrs.str.contains(kw, regex=False)
    out = np.where(mask, tag, out)

sub_dist = pd.Series(out, index=df.index, name="sub_district")
ward_key = pd.Series(
    [f"{sd} | {w}" for sd, w in zip(sub_dist, wards)],
    index=df.index,
    name="ward_key",
)
```

Trong mã đầy đủ, `wards` được trích bằng `_WARD_RE`; khi không tìm thấy phường, khóa dùng nhãn `Khac`. [Mã đầy đủ](../04_modeling/tail_features.py#L118).

Ở từng fold ngoài, tôi tạo biến cho phần validation bằng bộ mã hóa fit trên phần train của fold; phần train cần dự đoán OOF nội bộ để tránh tự nhìn thấy nhãn của chính dòng đó. Test hold-out chỉ được transform từ bộ mã hóa fit trên toàn bộ Train. Quy trình cụ thể nằm trong [`_compute_inner_oof` và `build_fs4_cv_bundle`](../04_modeling/tail_features.py#L404). Các biến `oof_*` do đó là **đặc trưng học từ train**, khác với lớp OSM/DEM vốn không dùng giá bán.

Đoạn lõi của [`SpatialWardEncoder`](../04_modeling/tail_features.py#L232) cho thấy cách tính giá/m² log, làm trơn target encoding theo nhóm cha và trung bình K láng giềng có trọng số nghịch khoảng cách:

```python
area = np.clip(
    df_train["dien_tich_m2"].astype(float).to_numpy(), 1.0, None
)
log_pm2 = np.log(np.clip(y_arr * 1000.0 / area, 1.0, None))

grp = tmp.groupby("k").agg(
    n=("v", "count"), s=("v", "sum"), p=("p", "mean")
)
smoothed = (
    (grp["s"] + m * grp["p"]) / (grp["n"] + m)
).to_dict()

dist_rad, idxs = tree.query(coords_rad, k=k_eff)
dist_km = dist_rad * EARTH_RADIUS_KM
w = 1.0 / (dist_km + self.min_dist_km)
w = w / np.sum(w, axis=1, keepdims=True)
vals = np.sum(w * ref_vals[idxs], axis=1)
```

Đoạn chia fold tránh rò rỉ trong [`tail_features.py`](../04_modeling/tail_features.py#L404):

```python
for in_tr, in_val in inner_cv.split(tr_sub_df):
    enc = SpatialWardEncoder(random_state=random_state)
    enc.fit(tr_sub_df.iloc[in_tr], y_sub_raw.iloc[in_tr])
    parts.append(enc.transform(tr_sub_df.iloc[in_val]))

for fold_id, (tr_idx, val_idx) in enumerate(cv.split(tr_df)):
    tr_sub = tr_df.iloc[tr_idx]
    val_sub = tr_df.iloc[val_idx]
    y_sub_raw = y_tr_raw.iloc[tr_idx]
    sp_tr = _compute_inner_oof(
        tr_sub, y_sub_raw,
        n_inner=4, random_state=random_state + fold_id
    )
    enc = SpatialWardEncoder(random_state=random_state)
    enc.fit(tr_sub, y_sub_raw)
    sp_val = enc.transform(val_sub)
```

## 4. Benchmark mô hình cơ sở

Benchmark gồm **23 cấu hình** hồi quy truyền thống và mô hình cây/boosting. Mọi cấu hình trong vòng này huấn luyện trên `log1p(gia_ty)`, dùng CV 5 fold trên train rồi đánh giá hold-out trên cả thang log và giá gốc. Mã đầy đủ, tham số và mọi dòng kết quả: [notebook benchmark](../04_modeling/archive/v1_and_ablation/modeling_benchmark.ipynb), [benchmark_metrics.csv](../04_modeling/results/benchmark_metrics.csv), [registry mô hình](../04_modeling/results/model_registry.json), [báo cáo benchmark](../04_modeling/results/experiment_summary.md).

Nhóm truyền thống gồm hồi quy đơn, OLS đa biến, Ridge, ElasticNet, HuberRegressor và `Poly2_Core_Ridge`; nhóm hộp đen gồm RandomForest, HistGradientBoosting, XGBoost, LightGBM. Với từng bộ biến phù hợp, tôi lưu tham số tốt nhất, dự đoán OOF/Test và biểu đồ phân phối `y` so với `ŷ`. Điểm so sánh chính là CV R² log, Test R² log, Test MSE/RMSE/MAE log và các chỉ số sau `expm1` về tỷ VNĐ. [CSV đủ 23 cấu hình và tham số](../04_modeling/results/benchmark_metrics.csv), [dự đoán OOF](../04_modeling/results/train_oof_predictions.csv), [dự đoán Test](../04_modeling/results/test_predictions.csv), [distribution plot truyền thống](../04_modeling/figures/01_dist_plot_traditional_log.png), [distribution plot hộp đen](../04_modeling/figures/02_dist_plot_blackbox_log.png).


| Cấu hình đại diện                 | CV5 R² log | Test R² log | Test R² giá gốc | Test MAE giá gốc | Vai trò                                         |
| --------------------------------- | ---------: | ----------: | --------------: | ---------------: | ----------------------------------------------- |
| `SimpleLinear_LogArea`            |     0,6269 |      0,6206 |          0,2867 |            13,65 | Mốc một biến                                    |
| `OLS_LinearRegression` + `FS1_32` |     0,8682 |      0,8588 |          0,6490 |             8,92 | Mốc tuyến tính đa biến                          |
| `OLS_LinearRegression` + `FS2_53` |     0,8867 |      0,8781 |          0,6660 |             8,51 | Đối chứng tác động quận/huyện                   |
| `Poly2_Core_Ridge` + `FS2_53`     |     0,8911 |      0,8854 |          0,7651 |             8,02 | Tốt nhất nhóm truyền thống trong vòng benchmark |
| `LightGBM` + `FS3_65`             |     0,8907 |  **0,9027** |          0,8167 |         **6,89** | Tốt nhất vòng benchmark theo Test R² log và MAE |

`Poly2_Core_Ridge` chỉ tạo tương tác bậc 2 trên **9** biến cốt lõi, dùng `include_bias=False` và Ridge; cải thiện Test R² giá gốc so với OLS `FS2_53` từ **0,6660** lên **0,7651**. Việc thêm quận/huyện từ `FS1` sang `FS2` cải thiện đa số mô hình; `FS3` tiếp tục có lợi cho nhóm boosting. Tuy vậy, CV trên thang giá gốc chịu ảnh hưởng mạnh từ bất động sản ngoại lệ đến **1.200** tỷ, nhất là khi mô hình cây không ngoại suy vượt giá trong lá. [Mã pipeline](../04_modeling/archive/v1_and_ablation/modeling_benchmark.ipynb), [bảng đầy đủ và diễn giải](../04_modeling/results/experiment_summary.md).

Đoạn tạo tương tác đa thức từ 9 biến cốt lõi, giữ các biến còn lại ở nhánh tuyến tính (trích logic từ [notebook benchmark](../04_modeling/archive/v1_and_ablation/modeling_benchmark.ipynb) và [mã deploy](../04_modeling/model_registry.py#L111)):

```python
core = [c for c in POLY_CORE_COLS if c in all_cols]
rest = [c for c in all_cols if c not in core]
poly_branch = Pipeline([
    ("scaler", StandardScaler()),
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
])
prep = ColumnTransformer([
    ("core_poly", poly_branch, core),
    ("rest_lin", StandardScaler(), rest),
])
model = Pipeline([("prep", prep), ("reg", Ridge(alpha=alpha))])
```

## 5. Phân tích lỗi và thử nghiệm giá trị cao

Ở `LightGBM FS3_65` trong benchmark, **9/10** tin sai số lớn nhất thuộc nhóm **130–300** tỷ và thường bị dự đoán thấp; phân khúc **>100 tỷ** có MAE **62,95** tỷ. Đây là cơ sở mở rộng đặc trưng văn bản/cụm vị trí và thử các hàm mục tiêu khác. [Phân tích lỗi](../04_modeling/results/error_analysis.md), [dự đoán test từng tin](../04_modeling/results/test_predictions.csv), [biểu đồ tập trung sai số](../04_modeling/figures/05_mae_error_concentration.png).

Sai số tập trung rõ ở phân khúc hiếm: **15/364** tin trên 100 tỷ (**4,12%** số mẫu) chiếm **37,63%** tổng sai số tuyệt đối của LightGBM. Test MAE chung **6,89** tỷ nhưng Median AE chỉ **2,20** tỷ; **18** mẫu sai nhất đã chiếm **44,3%** tổng AE. Tôi tính thêm MAE theo dải giá, MedAE, MedAPE và tỷ trọng Top-K để tránh kết luận chỉ từ một trung bình. [Bảng phân rã đầy đủ](../04_modeling/results/error_analysis.md), [biểu đồ](../04_modeling/figures/05_mae_error_concentration.png).

Vòng [tail_improvement.ipynb](../04_modeling/archive/v1_and_ablation/tail_improvement.ipynb) đánh giá **21 cấu hình** trên cùng train/test và CV 5 fold: bổ sung riêng text, bổ sung riêng đặc trưng không gian OOF, ghép toàn bộ `FS4_88`; sau đó thử hiệu chỉnh đuôi (`smearing`), mục tiêu Tweedie/Gamma, stacking và regime blend. [Bảng 21 dòng](../04_modeling/results/tail_improvement_metrics.csv), [dự đoán từng tin](../04_modeling/results/tail_improvement_test_predictions.csv), [tóm tắt](../04_modeling/results/tail_improvement_summary.md).


| Thử nghiệm trong vòng này            | CV5 R² log | Test R² log | Test MAE | Test MAE >100 tỷ | Kết luận                                          |
| ------------------------------------ | ---------: | ----------: | -------: | ---------------: | ------------------------------------------------- |
| `LightGBM_Base`, `FS3_65`            |     0,8898 |      0,9045 |     6,94 |            62,11 | Baseline chạy lại trong cùng vòng                 |
| `LightGBM_Text`, `FS3+Text_78`       |     0,8956 |      0,9043 |     7,13 |            62,20 | Text đơn lẻ chưa cải thiện Test MAE               |
| `LightGBM_Spatial`, `FS3+Spatial_75` |     0,8976 |      0,9165 | **5,73** |        **44,81** | Cụm/TE/KNN không gian tạo lợi ích lớn nhất ở đuôi |
| `LightGBM_FS4`, `FS4_88`             |     0,9037 |      0,9158 |     6,10 |            45,89 | CV tốt hơn, MedAPE nhóm ≤20 tỷ còn 15,03%         |
| `XGB_FS4_Tweedie15`                  |     0,9020 |      0,9194 | **5,83** |            45,63 | Mô hình đơn tốt trong vòng này                    |
| `Stack_LogRidge_FS4`                 | **0,9140** |  **0,9257** |     6,01 |            46,65 | Cao nhất theo CV/Test R² log                      |
| `RegimeBlend_Log_GammaPoly2`         |     0,9090 |      0,9191 |     6,01 |            45,45 | MedAPE nhóm ≤20 tỷ thấp nhất: 14,69%              |

Hiệu chỉnh `TailBinSmear` và `IsoTailSmear` làm Test MAE tăng từ **6,10** lên **6,48–6,57** tỷ so với `LightGBM_FS4`, nên không được chọn. Một số mẫu giá cao cải thiện mạnh sau đặc trưng không gian: tin `46123895` giá **220** tỷ tăng dự đoán từ **109,44** lên **212,56** tỷ; các tài sản biệt lập không có láng giềng tương đồng vẫn là giới hạn. [Bảng từng phương án và từng tin](../04_modeling/results/tail_improvement_summary.md), [CSV dự đoán](../04_modeling/results/tail_improvement_test_predictions.csv).

## 6. Ablation 23 đặc trưng mới và quyết định rút gọn

Thử **6 nhóm** đặc trưng bằng thêm riêng/bỏ riêng, sau đó dùng leave-one-out và permutation importance cho từng biến, kiểm chứng trên `LightGBM`, `XGB_Tweedie15` và `Poly2_Ridge`. [Notebook ablation](../04_modeling/archive/v1_and_ablation/feature_ablation_23.ipynb), [bảng theo cấu hình](../04_modeling/results/ablation_23_metrics.csv), [bảng LOO/permutation](../04_modeling/results/ablation_23_loo_perm.csv), [báo cáo chi tiết](../04_modeling/results/ablation_23_summary.md).


| Kết quả nổi bật                 | Số liệu và cách hiểu                                                                                                                                                                                         | Nguồn                                                                                                                                |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| KNN không gian giúp đuôi giá    | Trên `LightGBM`, thêm riêng `G3_KNN` làm Test MAE >100 tỷ giảm **62,11 → 45,88**; bỏ nhóm này khỏi bộ đầy đủ làm chỉ số tăng lên **59,79**.                                                                  | [Bảng ablation](../04_modeling/results/ablation_23_metrics.csv)                                                                      |
| Ward TE hữu ích trên CV         | `G2_WardTE` có cải thiện tương đối đồng đều giữa các họ mô hình; riêng `oof_ward_te_log_pm2` khi bị bỏ làm CV R² log giảm **0,00237**.                                                                       | [Bảng LOO/permutation](../04_modeling/results/ablation_23_loo_perm.csv), [diễn giải](../04_modeling/results/ablation_23_summary.md)  |
| Biến cá thể nổi bật             | Xáo `oof_knn5_same_type_log_pm2` làm OOF MAE tăng **1,480** tỷ, Test MAE tăng **2,286** tỷ. Đây là thứ hạng theo thử nghiệm permutation, không phải hệ số nhân quả.                                          | [Bảng LOO/permutation](../04_modeling/results/ablation_23_loo_perm.csv)                                                              |
| Rút gọn theo CV                 | `oof_dcl_tier` là biến duy nhất trong 23 biến mới làm xấu CV theo tiêu chí sàng lọc (`LOO ΔCV R² log = -0,00156`); loại biến này tạo `FS4_Pruned_87` gồm **22/23** biến mới.                                 | [Bảng LOO/permutation](../04_modeling/results/ablation_23_loo_perm.csv), [mã dựng bộ biến](../04_modeling/archive/v1_and_ablation/feature_ablation_23.ipynb) |
| Mô hình đơn được chọn để deploy | `XGB_Tweedie15` + `FS4_Pruned_87`: **Test R² log = 0,9207**, **R² giá gốc = 0,8764**, **MAE = 5,71** tỷ, **MAE >100 tỷ = 45,55** tỷ. `LightGBM` bản rút gọn có CV R² log **0,9035** và Test MAE **6,15** tỷ. | [Bảng ablation](../04_modeling/results/ablation_23_metrics.csv), [báo cáo ablation](../04_modeling/results/ablation_23_summary.md)   |

**Giới hạn diễn giải:** Một số cấu hình bỏ nhóm text đạt Test tốt hơn bộ đầy đủ ở một vài chỉ số, trong khi CV và các phân khúc khác đi hướng khác. Nhóm Test >100 tỷ chỉ có **15** mẫu, nên quyết định giữ/bỏ cuối cùng dựa vào CV và nhiều chỉ số, tránh chọn cấu hình chỉ vì thắng một nhóm Test nhỏ. [Bảng ablation và ghi chú CV/Test](../04_modeling/results/ablation_23_summary.md).

## 7. Lựa chọn mô hình và đóng gói dự đoán

> **Cập nhật tuyến chính thức:** [kaggle_final/DS111_6_phases.ipynb](../04_modeling/kaggle_final/DS111_6_phases.ipynb) đã chuẩn hóa lại thí nghiệm còn **5 họ mô hình (`Simple`, `OLS`, `Poly`, `XGBoost`, `LightGBM` — kèm biến thể `log1p` & `Tweedie p=1,5`, loại bỏ hoàn toàn `MLP`)** và **đã chạy hoàn tất trên Kaggle** ([báo cáo chính thức](../04_modeling/kaggle_final/README.md), [report.md](../04_modeling/kaggle_final/delivery/results/report.md)): `LGBM_Tweedie FS4` dẫn đầu cả OOF lẫn Test (`OOF MAE = 7,8756` tỷ, `Test MAE = 5,9448` tỷ, `Test MedAE = 1,9159` tỷ, `Test R² = 0,8857`, `Test R² log = 0,9189`), theo sau về OOF MAE là `OLS FS4` (`8,0001` tỷ), `XGB FS4` (`8,0338` tỷ; `Test MAE = 6,2785` tỷ), `Poly FS3` (`8,3980` tỷ; `Test MAE = 8,1886` tỷ) và `Simple FS1` (`14,3343` tỷ; `Test MAE = 13,6472` tỷ). Mục `7.1` và `7.2` dưới đây lưu giữ **`[Lịch sử]`** các chặng thực nghiệm trước đó.

### 7.1. `[Lịch sử]` Thử nghiệm v2 (67 đặc trưng FS3) & đối chứng MLP (đã loại bỏ)

Trong chặng v2/v3 trước khi bỏ Deep Learning khỏi tuyến chính, nhóm đã thử đối chứng `MLP Huber` và `MLP MSE` với `XGBoost FS3` trên bộ dữ liệu 24 quận/huyện.

| Mô hình | MSE log | R² log | R² giá thực | MAE (tỷ đồng) |
|---|---:|---:|---:|---:|
| XGBoost FS3 | 0,0842 | 0,8986 | 0,8285 | 7,08 |
| MLP Huber *(đã loại ở bản mới)* | 0,0945 | 0,8862 | 0,7336 | 7,52 |
| MLP MSE *(đã loại ở bản mới)* | 0,1053 | 0,8732 | 0,7168 | 8,12 |

Hai mạng MLP cùng dự đoán `log1p(gia_ty)`, có ba lớp ẩn 64, 32 và 16 nút, cùng khởi tạo với seed 42. Trong 1.454 mẫu huấn luyện, 219 mẫu được dành để chọn epoch và 1.235 mẫu để cập nhật trọng số. Huber (δ = 0,3) đạt kết quả validation tốt nhất ở epoch 74, MSE ở epoch 58.

Trên 364 mẫu kiểm tra, Huber giảm MAE khoảng **596 triệu đồng** so với MSE. Tuy vậy, trong 37 tin có giá thực từ 68 tỷ đồng trở lên, MLP Huber dự đoán thấp hơn giá thực trung bình 34,12 tỷ đồng và vẫn kém XGBoost cả về MAE lẫn R² giá thực.

Nguồn số liệu lịch sử gồm [benchmark v2](../04_modeling/archive/v2_24q_iterative/results/benchmark_metrics.csv), [kết quả MLP](../04_modeling/archive/v3_mlp_regression/results/metrics.csv), [dự đoán từng mẫu](../04_modeling/archive/v3_mlp_regression/results/test_predictions.csv) và [mã huấn luyện](../04_modeling/archive/v3_mlp_regression/mlp_regression.py) (tệp trọng số `.pt` đã được dọn để nhẹ repo).

### 7.2. `[Lịch sử]` Các thử nghiệm FS4 và cấu hình deploy cục bộ

Trong chặng v2/ablation, ứng viên [benchmark v2 FS3](../04_modeling/archive/v2_24q_iterative/results/benchmark_metrics.csv) dùng 67 biến, còn bộ deploy cục bộ hiện hữu dùng `FS4_Pruned` (87 biến).

Không có một mô hình thắng mọi mục tiêu: `Stack_LogRidge_FS4` dẫn đầu **R² log** trong vòng tail (**0,9257** trên Test; CV **0,9140**); `XGB_Tweedie15 FS4_Pruned` là **mô hình đơn** tốt nhất theo MAE giá gốc trong vòng ablation cũ (**5,71** tỷ). Bộ deploy cục bộ cũ từng giữ 7 mô hình tham chiếu (lịch sử) (`SimpleLinear_LogArea`, `OLS_FS1_32`, `Poly2_FS2_53`, `Poly2_FS4_Pruned`, `LightGBM_FS3_65`, `LightGBM_FS4_Pruned`, `XGB_Tweedie15_FS4_Pruned`) fit trên 1.818 mẫu ([model_registry.py](../04_modeling/model_registry.py), [manifest deploy](../04_modeling/results/deploy_registry.json), [hướng dẫn deploy](../04_modeling/results/deploy_handoff.md), [thư mục tệp model](../04_modeling/models/deploy/)). Chỉ số Test trong tài liệu này thuộc các mô hình **trước khi fit lại trên toàn bộ dữ liệu**, và sẽ được đối chiếu lại sau khi chạy bản 5 họ mới trên Kaggle.

## 8. Distribution plot cho từng cấu hình đã lưu dự đoán

Tôi kiểm tra lại các hình đã có: [01 - truyền thống](../04_modeling/figures/01_dist_plot_traditional_log.png), [02 - hộp đen](../04_modeling/figures/02_dist_plot_blackbox_log.png), [03 - giá gốc](../04_modeling/figures/03_dist_plot_best_ty_vnd.png) chỉ là hình chồng nhiều mô hình đại diện từ benchmark, chưa phải hình riêng cho từng cấu hình. [Biểu đồ tail 06](../04_modeling/figures/06_tail_improvement_comparison.png) và [biểu đồ ablation 07](../04_modeling/figures/07_ablation_23_features.png) là hình so sánh chỉ số/độ quan trọng, không phải distribution plot.

Từ [CSV dự đoán benchmark](../04_modeling/results/test_predictions.csv) và [CSV dự đoán tail](../04_modeling/results/tail_improvement_test_predictions.csv), tôi tạo lại **43 hình riêng** bằng [mã vẽ](../04_modeling/archive/v1_and_ablation/plot_saved_distributions.js). Mỗi hình chồng phân phối giá thực và giá dự đoán của **364** mẫu Test ở thang log1p; panel thứ hai phóng to vùng **0-80 tỷ** ở thang giá gốc. Đường KDE dùng cùng bandwidth cho thực và dự đoán trong mỗi panel. Panel 0-80 tỷ lọc từng dãy theo khoảng giá này, nhằm so sánh hình dạng trong vùng thường gặp; các chỉ số chính vẫn lấy từ toàn bộ Test.

![Distribution plot LightGBM FS3 65](../04_modeling/figures/distributions/benchmark_lightgbm_fs3_65_spatialext.svg)

![Distribution plot LightGBM thêm đặc trưng không gian OOF](../04_modeling/figures/distributions/tail_lightgbm_spatial.svg)

![Distribution plot XGB Tweedie FS4](../04_modeling/figures/distributions/tail_xgb_fs4_tweedie15.svg)

### Benchmark: 23/23 cấu hình


| Cấu hình                                 | Distribution plot                                                                                     |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `lightgbm_fs3_65_spatialext`             | [Xem hình](../04_modeling/figures/distributions/benchmark_lightgbm_fs3_65_spatialext.svg)             |
| `histgradientboosting_fs3_65_spatialext` | [Xem hình](../04_modeling/figures/distributions/benchmark_histgradientboosting_fs3_65_spatialext.svg) |
| `xgboost_fs3_65_spatialext`              | [Xem hình](../04_modeling/figures/distributions/benchmark_xgboost_fs3_65_spatialext.svg)              |
| `xgboost_fs2_53_withqh`                  | [Xem hình](../04_modeling/figures/distributions/benchmark_xgboost_fs2_53_withqh.svg)                  |
| `lightgbm_fs2_53_withqh`                 | [Xem hình](../04_modeling/figures/distributions/benchmark_lightgbm_fs2_53_withqh.svg)                 |
| `xgboost_fs1_32_cleanvif`                | [Xem hình](../04_modeling/figures/distributions/benchmark_xgboost_fs1_32_cleanvif.svg)                |
| `histgradientboosting_fs2_53_withqh`     | [Xem hình](../04_modeling/figures/distributions/benchmark_histgradientboosting_fs2_53_withqh.svg)     |
| `poly2_core_ridge_fs2_53_withqh`         | [Xem hình](../04_modeling/figures/distributions/benchmark_poly2_core_ridge_fs2_53_withqh.svg)         |
| `lightgbm_fs1_32_cleanvif`               | [Xem hình](../04_modeling/figures/distributions/benchmark_lightgbm_fs1_32_cleanvif.svg)               |
| `randomforest_fs3_65_spatialext`         | [Xem hình](../04_modeling/figures/distributions/benchmark_randomforest_fs3_65_spatialext.svg)         |
| `randomforest_fs2_53_withqh`             | [Xem hình](../04_modeling/figures/distributions/benchmark_randomforest_fs2_53_withqh.svg)             |
| `histgradientboosting_fs1_32_cleanvif`   | [Xem hình](../04_modeling/figures/distributions/benchmark_histgradientboosting_fs1_32_cleanvif.svg)   |
| `ols_linearregression_fs2_53_withqh`     | [Xem hình](../04_modeling/figures/distributions/benchmark_ols_linearregression_fs2_53_withqh.svg)     |
| `ridge_fs2_53_withqh`                    | [Xem hình](../04_modeling/figures/distributions/benchmark_ridge_fs2_53_withqh.svg)                    |
| `elasticnet_fs2_53_withqh`               | [Xem hình](../04_modeling/figures/distributions/benchmark_elasticnet_fs2_53_withqh.svg)               |
| `huberregressor_fs2_53_withqh`           | [Xem hình](../04_modeling/figures/distributions/benchmark_huberregressor_fs2_53_withqh.svg)           |
| `randomforest_fs1_32_cleanvif`           | [Xem hình](../04_modeling/figures/distributions/benchmark_randomforest_fs1_32_cleanvif.svg)           |
| `poly2_core_ridge_fs1_32_cleanvif`       | [Xem hình](../04_modeling/figures/distributions/benchmark_poly2_core_ridge_fs1_32_cleanvif.svg)       |
| `ols_linearregression_fs1_32_cleanvif`   | [Xem hình](../04_modeling/figures/distributions/benchmark_ols_linearregression_fs1_32_cleanvif.svg)   |
| `ridge_fs1_32_cleanvif`                  | [Xem hình](../04_modeling/figures/distributions/benchmark_ridge_fs1_32_cleanvif.svg)                  |
| `elasticnet_fs1_32_cleanvif`             | [Xem hình](../04_modeling/figures/distributions/benchmark_elasticnet_fs1_32_cleanvif.svg)             |
| `huberregressor_fs1_32_cleanvif`         | [Xem hình](../04_modeling/figures/distributions/benchmark_huberregressor_fs1_32_cleanvif.svg)         |
| `simplelinear_logarea_1_var_logarea`     | [Xem hình](../04_modeling/figures/distributions/benchmark_simplelinear_logarea_1_var_logarea.svg)     |

### Tail improvement: 20/21 cấu hình


| Cấu hình                     | Distribution plot                                                                    |
| ---------------------------- | ------------------------------------------------------------------------------------ |
| `Poly2_Ridge_Base`           | [Xem hình](../04_modeling/figures/distributions/tail_poly2_ridge_base.svg)           |
| `LightGBM_Base`              | [Xem hình](../04_modeling/figures/distributions/tail_lightgbm_base.svg)              |
| `LightGBM_Text`              | [Xem hình](../04_modeling/figures/distributions/tail_lightgbm_text.svg)              |
| `LightGBM_Spatial`           | [Xem hình](../04_modeling/figures/distributions/tail_lightgbm_spatial.svg)           |
| `LightGBM_FS4`               | [Xem hình](../04_modeling/figures/distributions/tail_lightgbm_fs4.svg)               |
| `LightGBM_FS4_Reg`           | [Xem hình](../04_modeling/figures/distributions/tail_lightgbm_fs4_reg.svg)           |
| `XGBoost_FS4`                | [Xem hình](../04_modeling/figures/distributions/tail_xgboost_fs4.svg)                |
| `HistGB_FS4`                 | [Xem hình](../04_modeling/figures/distributions/tail_histgb_fs4.svg)                 |
| `Poly2_Ridge_FS4`            | [Xem hình](../04_modeling/figures/distributions/tail_poly2_ridge_fs4.svg)            |
| `LightGBM_FS4_GlobalDuan`    | [Xem hình](../04_modeling/figures/distributions/tail_lightgbm_fs4_globalduan.svg)    |
| `LightGBM_FS4_TailBinSmear`  | [Xem hình](../04_modeling/figures/distributions/tail_lightgbm_fs4_tailbinsmear.svg)  |
| `LightGBM_FS4_IsoTailSmear`  | [Xem hình](../04_modeling/figures/distributions/tail_lightgbm_fs4_isotailsmear.svg)  |
| `LGBM_FS4_Tweedie12`         | [Xem hình](../04_modeling/figures/distributions/tail_lgbm_fs4_tweedie12.svg)         |
| `LGBM_FS4_Tweedie15`         | [Xem hình](../04_modeling/figures/distributions/tail_lgbm_fs4_tweedie15.svg)         |
| `LGBM_FS4_Tweedie18`         | [Xem hình](../04_modeling/figures/distributions/tail_lgbm_fs4_tweedie18.svg)         |
| `LGBM_FS4_Gamma`             | [Xem hình](../04_modeling/figures/distributions/tail_lgbm_fs4_gamma.svg)             |
| `XGB_FS4_Tweedie15`          | [Xem hình](../04_modeling/figures/distributions/tail_xgb_fs4_tweedie15.svg)          |
| `Stack_NNLS_FS4`             | [Xem hình](../04_modeling/figures/distributions/tail_stack_nnls_fs4.svg)             |
| `Stack_LogRidge_IsoTail`     | [Xem hình](../04_modeling/figures/distributions/tail_stack_logridge_isotail.svg)     |
| `RegimeBlend_Log_GammaPoly2` | [Xem hình](../04_modeling/figures/distributions/tail_regimeblend_log_gammapoly2.svg) |

**Chưa có hình cho `Stack_LogRidge_FS4`:** [bảng metric](../04_modeling/results/tail_improvement_metrics.csv) có cấu hình này nhưng [CSV dự đoán Test](../04_modeling/results/tail_improvement_test_predictions.csv) không có cột `pred_Stack_LogRidge_FS4`. Không thể suy ra phân phối dự đoán từ R²/MAE. Cần chạy lại [notebook tail](../04_modeling/archive/v1_and_ablation/tail_improvement.ipynb) và lưu dự đoán 364 dòng để vẽ đúng.

**Vòng ablation chưa có distribution plot theo cấu hình:** [ablation_23_metrics.csv](../04_modeling/results/ablation_23_metrics.csv) chỉ lưu chỉ số tổng hợp, còn [ablation_23_loo_perm.csv](../04_modeling/results/ablation_23_loo_perm.csv) chỉ lưu mức thay đổi chỉ số; không có tệp dự đoán từng tin. Vì vậy không thể vẽ phân phối đáng tin cậy cho từng cấu hình ablation từ các kết quả hiện có. Cần chạy lại [notebook ablation](../04_modeling/archive/v1_and_ablation/feature_ablation_23.ipynb) và xuất dự đoán Test của từng cấu hình. Môi trường hiện tại không có Python; quyền đọc output Kaggle trả về `Permission kernels.get was denied`, nên chưa thực hiện được bước này.

## 9. Lưu ý về phạm vi bằng chứng

- Số liệu `LightGBM FS3_65` của benchmark (**Test MAE 6,89**) và baseline trong vòng tail/ablation (**6,94**) đến từ các lần chạy/cấu hình được lưu riêng; chỉ so sánh chênh lệch **trong cùng một bảng thí nghiệm**. [Benchmark](../04_modeling/results/benchmark_metrics.csv), [tail](../04_modeling/results/tail_improvement_metrics.csv), [ablation](../04_modeling/results/ablation_23_metrics.csv).
- Các số về nguồn ngoài là số đã được pipeline ghi lại, không phải chứng nhận dữ liệu nguồn hiện còn cập nhật tại thời điểm đọc tài liệu. [Mã và URL nguồn](../02_preprocessing/model_data_prepare/spatial_features.py), [nhật ký nguồn](../data/handbook/spatial_feature_experiment_log.md).
- Notebook EDA trung gian có **1.839** dòng, còn pipeline mô hình cuối dùng **1.818** dòng sau khi loại tọa độ lỗi; không dùng lẫn hai mẫu số. [Tóm tắt EDA](../03_eda/eda_results_summary.md), [nhật ký không gian](../data/handbook/spatial_feature_experiment_log.md).
