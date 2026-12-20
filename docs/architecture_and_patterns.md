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
    D2 --> S4["04_modeling/<br/>feature_selector.py + tail_features.py<br/>+ v2_24q_iterative/"]
    S3 -->|"Đặc trưng chọn lọc"| S4
    S4 --> D3["models/*.joblib<br/>+ results/model_registry.json"]
    D2 --> S5["05_dashboard/<br/>data_service.py -> Nangcao_dashboard/ -> app.py"]
    D3 --> S5
```

### Các chỉnh sửa chuẩn hóa cấu trúc đã thực hiện
1. **Dọn thư mục dư thừa ở gốc repo:** Loại bỏ thư mục trống `EDA/` và bản nháp cũ `Data Crawling and Preprocessing/` (trùng vai trò với `02_preprocessing/`).
2. **Chuẩn hóa gói Python (`__init__.py`):** Bổ sung `__init__.py` cho [02_preprocessing](file:///c:/Users/ADMIN/Downloads/PTDL/02_preprocessing/__init__.py), [model_data_prepare](file:///c:/Users/ADMIN/Downloads/PTDL/02_preprocessing/model_data_prepare/__init__.py), [04_modeling](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/__init__.py), [v2_24q_iterative](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/v2_24q_iterative/__init__.py) và [05_dashboard](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/__init__.py).
3. **Tách 3 tầng rõ ràng trong `05_dashboard/`:**
   - **Data Layer:** [data_service.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/data_service.py) đọc `data_clean_notImpute.csv` và tổng hợp chỉ số theo phân khúc/quận.
   - **Analytics / Decision Layer (`Nangcao_dashboard/`):** [smart_narrative.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/smart_narrative.py) sinh nhận xét động & cảnh báo cỡ mẫu nhỏ; [action_rules.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/action_rules.py) lưu quy tắc khuyến nghị hành động (*Key Result*); [decision_engine.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/decision_engine.py) lọc và chấm điểm đa tiêu chí gợi ý khu vực theo ngân sách; [overprice_engine.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/overprice_engine.py) gọi mô hình `.joblib` từ `model_registry.json` để định giá căn nhà và phát hiện *Overprice*.
   - **Presentation / UI Layer:** [app.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/app.py) chỉ xử lý giao diện Streamlit & biểu đồ Plotly (kèm launcher [mo_dashboard.bat](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/mo_dashboard.bat)).

---

## 2. Chi tiết 4 Code Pattern của nhóm

| STT | Tên Code Pattern | Vị trí thật trong repo | Vấn đề cốt lõi giải quyết |
| :---: | :--- | :--- | :--- |
| **1** | **Modular Architecture** *(Separation of Concerns)* | `02_preprocessing/`, `04_modeling/`, `05_dashboard/` | Tránh dồn toàn bộ code vào một notebook; tách biệt tầng dữ liệu, tầng xử lý/NLG/ML và tầng giao diện để dễ bảo trì, tái sử dụng. |
| **2** | **Pipeline Pattern** (`sklearn.pipeline.Pipeline` & `ColumnTransformer`) | [run_benchmark_v2.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/v2_24q_iterative/run_benchmark_v2.py#L136-L152), [feature_selector.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/feature_selector.py), [modeling_benchmark.ipynb](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/modeling_benchmark.ipynb) | Ngăn rò rỉ dữ liệu (*Data Leakage*) khi chuẩn hóa (`StandardScaler`) và sinh đặc trưng đa thức (`PolynomialFeatures`) trong `5-fold CV` và `GridSearchCV`. |
| **3** | **Custom Transformer Pattern** (`BaseEstimator`, `TransformerMixin`) | Class `SpatialWardEncoder` tại [tail_features.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/tail_features.py#L193) | Tự cài đặt phép mã hóa không gian đặc thù BĐS đúng chuẩn `fit()` / `transform()` để ngăn rò rỉ nhãn giá (*Target Leakage*) theo từng fold OOF. |
| **4** | **Model Registry Pattern** | [model_registry.json](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/v2_24q_iterative/results/model_registry.json), `models/*.joblib` & [overprice_engine.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/overprice_engine.py) | Quản lý tập trung toàn bộ mô hình đã huấn luyện kèm schema danh sách cột đầu vào chính xác, tách biệt với bảng điểm thí nghiệm (`benchmark_metrics.csv`). |

---

### 2.1. Modular Architecture (Separation of Concerns — Tách module theo trách nhiệm)

* **Vấn đề giải quyết:** Nếu viết toàn bộ quy trình làm sạch, kiểm định, huấn luyện và vẽ biểu đồ trong một file notebook dài sẽ khó kiểm soát lỗi, trùng lặp logic và không thể nhúng trực tiếp vào Dashboard.
* **Cách nhóm cài đặt:**
  * Tách riêng module làm sạch ([preprocessing.py](file:///c:/Users/ADMIN/Downloads/PTDL/02_preprocessing/preprocessing.py)), điền khuyết đa biến ([Impute_Iterative.py](file:///c:/Users/ADMIN/Downloads/PTDL/02_preprocessing/Impute_Iterative.py)), xử lý đặc trưng không gian ([spatial_features.py](file:///c:/Users/ADMIN/Downloads/PTDL/02_preprocessing/model_data_prepare/spatial_features.py)), chọn đặc trưng ([feature_selector.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/feature_selector.py)), và đánh giá mô hình ([run_benchmark_v2.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/v2_24q_iterative/run_benchmark_v2.py)).
  * Riêng phần Dashboard (`05_dashboard/`) tách theo **kiến trúc 3 tầng**: Data Layer (`data_service.py`) → Analytics/Decision/NLG Layer (`Nangcao_dashboard/`) → Presentation Layer (`app.py`).
* **Đoạn văn gợi ý đưa vào Báo cáo:**
  > *Nhóm áp dụng kiến trúc tách module theo trách nhiệm (Modular Architecture / Separation of Concerns), tách rời mã nguồn xử lý khỏi các notebook phân tích. Cụ thể, các bước làm sạch dữ liệu, điền khuyết `IterativeImputer`, chọn lọc đặc trưng và trích xuất đặc trưng không gian được đóng gói thành các gói Python độc lập; tầng trình diễn Dashboard cũng được phân tách thành ba lớp (lớp dữ liệu `data_service`, lớp suy luận `Nangcao_dashboard` gồm Smart Narrative, Decision Scoring, Overprice Engine và lớp giao diện `app`). Cách tổ chức này giúp tái sử dụng nhất quán giữa quá trình thực nghiệm và ứng dụng demo, đồng thời dễ bảo trì từng thành phần mà không ảnh hưởng toàn hệ thống.*

---

### 2.2. Pipeline Pattern (`sklearn.pipeline.Pipeline` & `ColumnTransformer`)

```mermaid
flowchart LR
    X["Ma trận X<br/>(Train fold)"] --> CT["ColumnTransformer"]
    CT -->|"Nhóm cốt lõi (9 biến)"| B1["StandardScaler<br/>-> PolynomialFeatures(deg=2, include_bias=False)"]
    CT -->|"Các biến còn lại"| B2["StandardScaler"]
    B1 --> M["Ridge / Estimator"]
    B2 --> M
    M --> Y["Dự đoán log1p(gia_ty)"]
```

* **Vấn đề giải quyết:** Nếu chuẩn hóa (`StandardScaler`) hoặc sinh bậc 2 (`PolynomialFeatures`) trên toàn bộ tập dữ liệu trước khi chia `KFold` / `GridSearchCV`, thông tin trung bình và phương sai của tập kiểm định sẽ lọt vào bước huấn luyện (*Data Leakage*).
* **Cách nhóm cài đặt:**
  * Toàn bộ mô hình truyền thống (`OLS`, `Ridge`, `ElasticNet`, `HuberRegressor`) và hộp đen (`RandomForest`, `HistGradientBoosting`, `XGBoost`, `LightGBM`) đều được bọc trong `Pipeline([("scaler", StandardScaler()), ("reg", estimator)])` tại [run_benchmark_v2.py](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/v2_24q_iterative/run_benchmark_v2.py).
  * Riêng mô hình truyền thống tốt nhất `Poly2_Core_Ridge` sử dụng hàm `make_poly2_ridge_pipe` kết hợp `ColumnTransformer` tách 2 nhánh: nhánh `core_poly` chạy `StandardScaler` → `PolynomialFeatures(degree=2, include_bias=False)` trên 9 biến cốt lõi, nhánh `rest_lin` chuẩn hóa phần còn lại, sau đó nối vào `Ridge()`.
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
    TRAIN["run_benchmark_v2.py"] -->|"Lưu trọng số"| JOB["models/*.joblib<br/>(23 Pipeline đã train)"]
    TRAIN -->|"Ghi hồ sơ schema"| REG["results/model_registry.json<br/>(model, feature_set, columns, model_path)"]
    JOB --> APP["05_dashboard/overprice_engine.py<br/>Nạp mô hình kiểm tra Overprice"]
    REG --> APP
```

* **Vấn đề giải quyết:** Khi thực nghiệm hàng chục mô hình trên nhiều tập biến khác nhau (`1_var_LogArea`, `FS1_32`, `FS2_55`, `FS3_67`), việc gọi lại mô hình để kiểm chứng hoặc triển khai lên Dashboard rất dễ bị sai lệch thứ tự cột hoặc nhầm phiên bản nếu không có cơ chế quản lý tập trung.
* **Cách nhóm cài đặt:**
  * Toàn bộ `23` Pipeline sau huấn luyện được lưu thành từng file `.joblib` trong `models/`, đồng thời sinh tệp chỉ mục [model_registry.json](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/v2_24q_iterative/results/model_registry.json) chứa `{model, feature_set, columns, model_path}` (tách biệt hoàn toàn với file điểm số thí nghiệm [benchmark_metrics.csv](file:///c:/Users/ADMIN/Downloads/PTDL/04_modeling/v2_24q_iterative/results/benchmark_metrics.csv)).
  * Trên Dashboard, [overprice_engine.py](file:///c:/Users/ADMIN/Downloads/PTDL/05_dashboard/Nangcao_dashboard/overprice_engine.py) đọc `model_registry.json` để nạp nhóm mô hình `FS2_55_WithQH` (`LightGBM`, `HistGradientBoosting`, `XGBoost`, `Poly2_Core_Ridge`) và căn chỉnh chính xác `55` cột đầu vào trước khi dự đoán.
* **Đoạn văn gợi ý đưa vào Báo cáo:**
  > *Để đáp ứng yêu cầu lưu trữ và tái sử dụng mô hình trong ứng dụng thực tế, nhóm áp dụng Model Registry Pattern thông qua tệp đăng ký chuẩn hóa `model_registry.json` kết hợp kho tệp nhị phân `.joblib`. Mỗi bản ghi trong registry lưu trữ đầy đủ tên mô hình, định danh tập đặc trưng, đường dẫn tệp mô hình và danh sách cột đầu vào chính xác theo thứ tự huấn luyện, tách biệt với bảng chỉ số đánh giá `benchmark_metrics.csv`. Nhờ đó, module định giá trên Dashboard (`overprice_engine`) có thể nạp đồng thời cả mô hình hộp đen tốt nhất (`LightGBM`) và mô hình truyền thống (`Poly2_Core_Ridge`) để đối chiếu dự đoán mà không xảy ra sai lệch schema.*

---

## 3. Lưu ý chống hớ khi viết Báo cáo & Bảo vệ

* **Đúng tên class Custom Transformer:** Ghi là **`SpatialWardEncoder`** (tại `04_modeling/tail_features.py`), không dùng tên `SpatialFeatureTransformer`.
* **Phạm vi Model Registry:** Nhóm sử dụng **Model Registry Pattern** để lưu trữ và nạp mô hình theo schema cố định (`FS2_55_WithQH` trên web demo); **không** ghi nhận cơ chế định tuyến input động (*Strategy Pattern*) vì form trên web dùng bộ cột chuẩn `FS2_55_WithQH` kết hợp tự điền trung vị phân tầng cho các trường bỏ trống.
* **Tách rõ 2 loại file đầu ra của modeling:**
  * `results/benchmark_metrics.csv` → lưu kết quả thí nghiệm (`MSE`, `RMSE`, `MAE`, `R²` trên CV và Test).
  * `results/model_registry.json` + `models/*.joblib` → lưu hồ sơ gọi lại mô hình và trọng số đã huấn luyện.

---

## 4. Phụ lục mẫu code trích dẫn (Chỉ đặt ở Phụ lục Báo cáo, không đưa vào nội dung chính)

**Minh họa Pipeline Pattern (`04_modeling/v2_24q_iterative/run_benchmark_v2.py`):**

```python
poly_branch = Pipeline([
    ("scaler", StandardScaler()),
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
])
prep = ColumnTransformer([
    ("core_poly", poly_branch, core),
    ("rest_lin", StandardScaler(), rest),
])
pipe = Pipeline([("prep", prep), ("reg", Ridge())])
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

**Minh họa Model Registry Pattern (`04_modeling/v2_24q_iterative/results/model_registry.json`):**

```json
{
  "model": "Poly2_Core_Ridge",
  "feature_set": "FS2_55_WithQH",
  "columns": ["dien_tich_m2", "mat_tien_m", "..."],
  "model_path": "models/poly2_core_ridge_fs2_55_withqh.joblib"
}
```
