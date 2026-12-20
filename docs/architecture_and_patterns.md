# Kiến Trúc Hệ Thống & 4 Code Pattern Của Nhóm — Đồ Án DS111

Tài liệu này ghi lại kiến trúc thư mục và **4 Code Pattern (Mẫu thiết kế)** thực tế của nhóm, phục vụ trực tiếp cho mục **PHƯƠNG PHÁP PHÂN TÍCH** trong báo cáo ([Template_DS111.docx](./templates/Template_DS111.docx)), slide thuyết trình ([Slides.pptx](./templates/Slides.pptx)) và phần trả lời vấn đáp.

> **Nguyên tắc trình bày vào báo cáo:** Không dán code thô vào phần nội dung chính (chỉ đưa sơ đồ khối và phần diễn giải kỹ thuật ở Mục 2). Nếu cần minh họa code mẫu, chỉ đặt ở **Phụ lục** cuối báo cáo (Mục 4).

---

## 1. Kiến trúc tổng thể & luồng dữ liệu

Toàn bộ dự án tổ chức theo **5 giai đoạn độc lập** (`01_` → `05_`) kết hợp kho dữ liệu trung tâm `data/`:

```mermaid
flowchart LR
    S1["01_crawling/<br/>scrapling_crawler.py"] --> D1["data/raw/<br/>raw_listings.csv"]
    D1 --> S2["02_preprocessing/<br/>preprocessing.py + Impute_Iterative.py<br/>+ model_data_prepare/"]
    S2 --> D2["data/processed/ & data/splits/<br/>notImpute, imputed, train/test"]
    D2 --> S3["03_eda/<br/>EDA_beforeImpute & EDA_imputeQuality"]
    D2 --> S4["04_modeling/<br/>kaggle_final/ + feature_selector.py<br/>+ tail_features.py"]
    S3 -->|"Đặc trưng chọn lọc"| S4
    S4 --> D3["kaggle_final/delivery/<br/>5 file .joblib + model_registry.json"]
    D2 --> S5["05_dashboard/<br/>data_service.py -> Nangcao_dashboard/ -> app.py"]
    D3 --> S5
```

### Các chỉnh sửa chuẩn hóa cấu trúc đã thực hiện
1. **Dọn thư mục dư thừa ở gốc repo:** Loại bỏ thư mục trống `EDA/` và bản nháp cũ `Data Crawling and Preprocessing/` (trùng vai trò với `02_preprocessing/`).
2. **Chuẩn hóa gói Python (`__init__.py`):** Bổ sung `__init__.py` cho [02_preprocessing](file:///c:/Users/ADMIN/Downloads/PTDL/02_preprocessing/__init__.py), [model_data_prepare](file:///c:/Users/ADMIN/Downloads/PTDL/02_preprocessing/model_data_prepare/__init__.py), [04_modeling](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/__init__.py) và [05_dashboard](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/__init__.py). (Các thử nghiệm cũ như `v2_24q_iterative` và `v3_mlp_regression` đã được lưu trữ trong `04_modeling/archive/`.)
3. **Tách 3 tầng rõ ràng trong `05_dashboard/`:**
   - **Data Layer:** [data_service.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/data_service.py) đọc `data_clean_notImpute.csv` và tổng hợp chỉ số theo phân khúc/quận.
   - **Analytics / Decision Layer (`Nangcao_dashboard/`):** [smart_narrative.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/smart_narrative.py) sinh nhận xét động & cảnh báo cỡ mẫu nhỏ; [action_rules.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/action_rules.py) lưu quy tắc khuyến nghị hành động (*Key Result*); [decision_engine.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/decision_engine.py) lọc và chấm điểm đa tiêu chí gợi ý khu vực theo ngân sách; [overprice_engine.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/overprice_engine.py) gọi mô hình `.joblib` từ `model_registry.json` để định giá căn nhà và phát hiện *Overprice*.
   - **Presentation / UI Layer:** [app.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/app.py) chỉ xử lý giao diện Streamlit & biểu đồ Plotly (kèm launcher [mo_dashboard.bat](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/mo_dashboard.bat)).

---

## 2. Chi tiết 4 Code Pattern của nhóm

| STT | Tên Code Pattern | Vị trí thật trong repo | Vấn đề cốt lõi giải quyết |
| :---: | :--- | :--- | :--- |
| **1** | **Modular Architecture** *(Separation of Concerns)* | `02_preprocessing/`, `04_modeling/`, `05_dashboard/` | Tránh dồn toàn bộ code vào một notebook; tách biệt tầng dữ liệu, tầng xử lý/NLG/ML và tầng giao diện để dễ bảo trì, tái sử dụng. |
| **2** | **Pipeline Pattern** (`sklearn.pipeline.Pipeline` & `ColumnTransformer`) | [engine.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/kaggle_final/delivery/engine.py), [feature_selector.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/feature_selector.py) | Ngăn rò rỉ dữ liệu (*Data Leakage*) khi chuẩn hóa (`StandardScaler`) và sinh đặc trưng đa thức bậc 3 (`PolynomialFeatures`) trong `5-fold CV`. |
| **3** | **Custom Transformer Pattern** (`BaseEstimator`, `TransformerMixin`) | Class `SpatialWardEncoder` tại [tail_features.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/tail_features.py#L193) | Tự cài đặt phép mã hóa không gian đặc thù BĐS đúng chuẩn `fit()` / `transform()` để ngăn rò rỉ nhãn giá (*Target Leakage*) theo từng fold OOF. |
| **4** | **Model Registry Pattern & Input Routing** | [model_registry.json](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/kaggle_final/delivery/model_registry.json), [predictor.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/kaggle_final/delivery/predictor.py) & [overprice_engine.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/overprice_engine.py) | Quản lý tập trung `5` mô hình đại diện (`Simple`, `OLS`, `Poly`, `XGB`, `LGBM_Tweedie`) đã refit trên `1.818` mẫu kèm định tuyến động theo mức độ đầy đủ dữ liệu đầu vào. |

---

### 2.1. Modular Architecture (Separation of Concerns — Tách module theo trách nhiệm)

* **Vấn đề giải quyết:** Nếu viết toàn bộ quy trình làm sạch, kiểm định, huấn luyện và vẽ biểu đồ trong một file notebook dài sẽ khó kiểm soát lỗi, trùng lặp logic và không thể nhúng trực tiếp vào Dashboard.
* **Cách nhóm cài đặt:**
  * Tách riêng module làm sạch ([preprocessing.py](file:///c:/Users/ADMIN/Downloads/PTDL/02_preprocessing/preprocessing.py)), điền khuyết đa biến ([Impute_Iterative.py](file:///c:/Users/ADMIN/Downloads/PTDL/02_preprocessing/Impute_Iterative.py)), xử lý đặc trưng không gian ([spatial_features.py](file:///c:/Users/ADMIN/Downloads/PTDL/02_preprocessing/model_data_prepare/spatial_features.py)), chọn đặc trưng ([feature_selector.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/feature_selector.py)), và gói huấn luyện – suy luận chốt ([engine.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/kaggle_final/delivery/engine.py), [predictor.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/kaggle_final/delivery/predictor.py)).
  * Riêng phần Dashboard (`05_dashboard/`) tách theo **kiến trúc 3 tầng**: Data Layer (`data_service.py`) → Analytics/Decision/NLG Layer (`Nangcao_dashboard/`) → Presentation Layer (`app.py`).
* **Đoạn văn gợi ý đưa vào Báo cáo:**
  > *Nhóm áp dụng kiến trúc tách module theo trách nhiệm (Modular Architecture / Separation of Concerns), tách rời mã nguồn xử lý khỏi các notebook phân tích. Cụ thể, các bước làm sạch dữ liệu, điền khuyết `IterativeImputer`, chọn lọc đặc trưng và trích xuất đặc trưng không gian được đóng gói thành các gói Python độc lập; tầng trình diễn Dashboard cũng được phân tách thành ba lớp (lớp dữ liệu `data_service`, lớp suy luận `Nangcao_dashboard` gồm Smart Narrative, Decision Scoring, Overprice Engine và lớp giao diện `app`). Cách tổ chức này giúp tái sử dụng nhất quán giữa quá trình thực nghiệm và ứng dụng demo, đồng thời dễ bảo trì từng thành phần mà không ảnh hưởng toàn hệ thống.*

---

### 2.2. Pipeline Pattern (`sklearn.pipeline.Pipeline` & `ColumnTransformer`)

```mermaid
flowchart LR
    X["Ma trận X<br/>(Train fold)"] --> CT["ColumnTransformer"]
    CT -->|"Nhóm cốt lõi (6 biến)"| B1["StandardScaler<br/>-> PolynomialFeatures(deg=3, include_bias=False)"]
    CT -->|"Các biến còn lại"| B2["StandardScaler"]
    B1 --> M["Ridge / Estimator"]
    B2 --> M
    M --> Y["Dự đoán log1p(gia_ty)"]
```

* **Vấn đề giải quyết:** Nếu chuẩn hóa (`StandardScaler`) hoặc sinh bậc 3 (`PolynomialFeatures`) trên toàn bộ tập dữ liệu trước khi chia `KFold` / `GridSearchCV`, thông tin trung bình và phương sai của tập kiểm định sẽ lọt vào bước huấn luyện (*Data Leakage*).
* **Cách nhóm cài đặt:**
  * Mô hình `Polynomial Ridge` bậc `3` (`Poly`, `FS3`) được bọc trong `make_pipeline(ColumnTransformer([("core", make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False)), CORE)], remainder="passthrough"), StandardScaler(), Ridge(alpha=50))` tại [engine.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/kaggle_final/delivery/engine.py).
  * Hai họ `XGBoost` (`XGB`) và `LightGBM` (`LGBM_Tweedie`, `p=1,5`) huấn luyện trên ma trận `FS4` (`86` đặc trưng) sau khi `prepare(d)` fit riêng `IterativeImputer`, mã hóa One-Hot và `SpatialWardEncoder` trên từng fold huấn luyện.
* **Đoạn văn gợi ý đưa vào Báo cáo:**
  > *Để bảo đảm tính khép kín và chống rò rỉ dữ liệu trong suốt quá trình Cross-Validation và tinh chỉnh siêu tham số (`GridSearchCV`), nhóm áp dụng Pipeline Pattern thông qua `sklearn.pipeline.Pipeline` kết hợp `ColumnTransformer`. Mọi phép chuẩn hóa thang đo (`StandardScaler`) và mở rộng đặc trưng phi tuyến (`PolynomialFeatures` với `include_bias=False`) chỉ được `fit` trên 4 phần huấn luyện của từng fold và chỉ `transform` trên phần kiểm định tương ứng, giúp đánh giá mô hình khách quan và tái lập đồng nhất trên tập Hold-out Test.*

---

### 2.3. Custom Transformer Pattern (`BaseEstimator`, `TransformerMixin`)

```mermaid
flowchart LR
    TR["Tập Train trong Fold"] -->|"fit(X_train, y_train)"| SWE["SpatialWardEncoder<br/>(KMeans theo quận + Ward TE + BallTree KNN)"]
    SWE -->|"transform(X_train)"| OOF["Đặc trưng không gian sạch rò rỉ"]
    TE["Tập Val / Test"] -->|"transform(X_test) — chỉ dùng tham số đã học"| OOF
```

* **Vấn đề giải quyết:** Thư viện `scikit-learn` không có sẵn các phép biến đổi đặc thù bất động sản như phân cụm tọa độ theo từng quận hay trung bình đơn giá láng giềng theo khoảng cách địa lý. Nếu tính các thống kê gắn với giá nhà `y` trên toàn tập trước khi chia fold sẽ gây **Target Leakage** nghiêm trọng.
* **Cách nhóm cài đặt:**
  * Xây dựng class `SpatialWardEncoder` kế thừa `(BaseEstimator, TransformerMixin)` trong [tail_features.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/tail_features.py#L193).
  * Trong `fit(df_train, y_raw)`, bộ biến đổi chỉ học tâm cụm *In-District Spatial KMeans*, bảng *Ward Target Encoding* (có Bayesian smoothing) và *Haversine BallTree* từ tập Train của từng fold; hàm `transform()` áp dụng ánh xạ đã học sang tập Validation/Test (tính Out-of-Fold).
* **Đoạn văn gợi ý đưa vào Báo cáo:**
  > *Đối với nhóm đặc trưng không gian vi mô phụ thuộc biến mục tiêu (như phân cụm tọa độ theo quận `In-District KMeans`, mã hóa mục tiêu theo phường `Ward Target Encoding` có làm mượt Bayesian và trung bình đơn giá `K` láng giềng gần nhất theo khoảng cách Haversine), nhóm áp dụng Custom Transformer Pattern bằng cách xây dựng lớp `SpatialWardEncoder` kế thừa `BaseEstimator` và `TransformerMixin`. Việc chuẩn hóa giao diện `fit()` / `transform()` ép buộc toàn bộ thống kê giá chỉ được học trên tập Train trong từng fold Out-of-Fold, ngăn chặn triệt để hiện tượng rò rỉ biến mục tiêu.*

---

### 2.4. Model Registry Pattern (Lưu trữ & Quản lý mô hình tập trung)

```mermaid
flowchart LR
    TRAIN["kaggle_final/DS111_6_phases.ipynb"] -->|"Lưu trọng số"| JOB["delivery/*.joblib<br/>(5 mô hình refit 1.818 mẫu)"]
    TRAIN -->|"Ghi hồ sơ schema"| REG["delivery/model_registry.json<br/>(routes, limits, columns, path)"]
    JOB --> APP["05_dashboard/overprice_engine.py<br/>Nạp mô hình kiểm tra Overprice"]
    REG --> APP
```

* **Vấn đề giải quyết:** Khi thực nghiệm nhiều mô hình trên các tập biến khác nhau (`FS1–FS4`), việc gọi lại mô hình để kiểm chứng hoặc triển khai lên Dashboard rất dễ bị sai lệch thứ tự cột hoặc nhầm phiên bản nếu không có cơ chế quản lý tập trung.
* **Cách nhóm cài đặt:**
  * Năm mô hình thắng cuộc đại diện `5` họ (`Simple.joblib`, `OLS.joblib`, `Poly.joblib`, `XGB.joblib`, `LGBM_Tweedie.joblib`) sau khi refit trên `1.818` mẫu được lưu kèm [model_registry.json](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/kaggle_final/delivery/model_registry.json) chứa khóa `routes`, `limits` (sai số khoảng 90% ngoài fold), danh sách cột đầu vào `columns` và `preprocessing.joblib` (tách biệt với bảng điểm [final_metrics.csv](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/kaggle_final/delivery/results/final_metrics.csv)).
  * Trên Dashboard, [overprice_engine.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/overprice_engine.py) gọi trực tiếp gói `04_modeling/kaggle_final/delivery/` để nạp `LGBM_Tweedie` làm mô hình chính (hoặc định tuyến động `area → Simple`, `basic/five/extended/gps → Poly`, `full → LGBM_Tweedie`) và đối chiếu chéo với `XGB`, `OLS`, `Poly`.
* **Đoạn văn gợi ý đưa vào Báo cáo:**
  > *Để đáp ứng yêu cầu lưu trữ và tái sử dụng mô hình trong ứng dụng thực tế, nhóm áp dụng Model Registry Pattern thông qua tệp đăng ký chuẩn hóa `model_registry.json` kết hợp kho tệp nhị phân `.joblib`. Mỗi bản ghi trong registry lưu trữ đầy đủ tên mô hình, định danh tập đặc trưng, đường dẫn tệp mô hình, khoảng tham chiếu và khóa định tuyến động theo mức thông tin nhập, tách biệt với bảng chỉ số đánh giá `final_metrics.csv`. Nhờ đó, module định giá trên Dashboard (`overprice_engine`) có thể nạp đồng thời năm mô hình đại diện gồm `LGBM_Tweedie` (FS4) cùng `XGB`, `OLS`, `Poly` và `Simple` mà không xảy ra sai lệch schema.*

---

## 3. Lưu ý chống hớ khi viết Báo cáo & Bảo vệ

* **Đúng tên class Custom Transformer:** Ghi là **`SpatialWardEncoder`** (tại `04_modeling/tail_features.py`), không dùng tên `SpatialFeatureTransformer`.
* **Phạm vi Model Registry & Định tuyến động:** Nhóm sử dụng **Model Registry Pattern** kết hợp **định tuyến động theo mức đầy đủ thông tin nhập** (`routes` trong `04_modeling/kaggle_final/delivery/model_registry.json`): `area → Simple`, `basic / five / extended / gps → Poly`, và `full → LGBM_Tweedie`.
* **Tách rõ 2 loại file đầu ra của modeling:**
  * `delivery/results/final_metrics.csv` và `comparison_20.csv` → lưu kết quả thí nghiệm (`MAE`, `MedAE`, `RMSE`, `R²`, `R² log` trên OOF CV5 và Hold-out Test).
  * `delivery/model_registry.json` + `delivery/*.joblib` → lưu hồ sơ định tuyến, khoảng tham chiếu và trọng số `5` mô hình đã refit trên `1.818` mẫu.

---

## 4. Phụ lục mẫu code trích dẫn (Chỉ đặt ở Phụ lục Báo cáo, không đưa vào nội dung chính)

**Minh họa Pipeline Pattern (`04_modeling/kaggle_final/delivery/engine.py`):**

```python
poly = make_pipeline(
    StandardScaler(), PolynomialFeatures(degree, include_bias=False)
)
model = make_pipeline(
    ColumnTransformer([("core", poly, CORE)], remainder="passthrough"),
    StandardScaler(),
    Ridge(alpha=50),
)
```

**Minh họa Custom Transformer Pattern (`04_modeling/tail_features.py`):**

```python
class SpatialWardEncoder(BaseEstimator, TransformerMixin):
    """Mã hóa In-District Spatial KMeans, Ward TE và Haversine KNN."""

    def fit(self, df_train, y_raw):
        # Học tâm cụm KMeans theo quận, Ward TE smoothing và BallTree trên Train
        ...
        return self

    def transform(self, df):
        # Áp dụng ánh xạ đã học để sinh 10 đặc trưng không gian OOF
        ...
```

**Minh họa Model Registry Pattern (`04_modeling/kaggle_final/delivery/model_registry.json`):**

```json
{
  "primary": "LGBM_Tweedie",
  "routes": { "area": "Simple", "basic": "Poly", "gps": "Poly", "full": "LGBM_Tweedie" },
  "models": {
    "LGBM_Tweedie": { "family": "LightGBM", "fs": "FS4", "path": "LGBM_Tweedie.joblib" }
  }
}
```
