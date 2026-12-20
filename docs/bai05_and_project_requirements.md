# Tổng Hợp Quy Trình `Bai05_Predictive_Analysis.pdf` & Yêu Cầu Đồ Án `Note_PTDL.docx`

Tài liệu tham chiếu tổng hợp toàn bộ quy trình học máy dự đoán từ [Bai05_Predictive_Analysis.pdf](../slides/Bai05_Predictive_Analysis.pdf) (`43` trang / `86` slide) và các yêu cầu thực chiến của đồ án từ [Note_PTDL.docx](./Note_PTDL.docx), kèm bảng ánh xạ hiện trạng thực thi trong dự án `PTDL_11-2026`.

---

## Phần 1: Các quy trình trong `Bai05_Predictive_Analysis.pdf`

### 1.1. Quy trình tư duy & tổng quan (`Data -> Insight -> Decision`)
- **Bản chất:** Phân tích dự đoán dùng thuật toán **học máy có giám sát** học quy luật (*pattern*) từ dữ liệu lịch sử (`Historical Data`) để suy luận giá trị biến chưa biết (`Patterns ML`) và hỗ trợ ra quyết định (`Actions, Strategy`: định giá, cảnh báo rủi ro, phân loại, dự báo).
- **5 nhóm thuật toán chính trong slide:**
  1. **Information-Based Learning:** `ID3`, `C4.5 / C5.0`, Ensemble (`Random Forest`, `Gradient Boosting Trees`).
  2. **Similarity-Based Learning:** `k-Nearest Neighbors (k-NN)`, `weighted k-NN`, hồi quy dựa trên khoảng cách.
  3. **Probability-Based Learning:** `Naive Bayes`, `Bayesian Networks` (định lý Bayes).
  4. **Error-Based Learning:** `Linear Regression`, `Logistic Regression`, `Gradient Descent`, chính quy hóa `Ridge`, `Lasso` (tối ưu tổng bình phương sai số `SSE`).
  5. **Deep Learning:** `ANN`, `CNN`, `RNN`, `LSTM`, `GRU`.

### 1.2. Quy trình xây dựng `3` cấp độ mô hình hồi quy & `Pipeline`
1. **Cấp 1 — `Simple Linear Regression`:** $M(d) = w_0 + w_1 d$ (`LinearRegression().fit(X_train, y_train)`, xem `model.intercept_` và `model.coef_`).
2. **Cấp 2 — `Multivariable Linear Regression`:** $M(d) = w_0 + w_1 d_1 + w_2 d_2 + \dots + w_m d_m$.
3. **Cấp 3 — `Polynomial Regression` (bậc `2, 3, ...`) theo quy trình `3` bước khuyến nghị:**
   - **Bước 1:** Chuẩn hóa dữ liệu đầu vào (`StandardScaler`).
   - **Bước 2:** Biến đổi đa thức (`PolynomialFeatures(degree=..., include_bias=False)`) — **bắt buộc `include_bias=False`** để không sinh cột bias thừa vì `LinearRegression` đã tự ước lượng `intercept_`. Có thể kiểm tra số và tên biến qua `X_poly.shape[1]` và `poly.get_feature_names_out(...)`.
   - **Bước 3:** Huấn luyện hồi quy tuyến tính (`LinearRegression`) trên không gian biến đã biến đổi.
4. **Tự động hóa bằng `sklearn.pipeline.Pipeline`:** Gom chuỗi `[("scaler", StandardScaler()), ("poly", PolynomialFeatures(...)), ("reg", LinearRegression())]` thành một đối tượng thống nhất, truy xuất tham số qua `model.named_steps["reg"]`.

### 1.3. Quy trình đánh giá mô hình & chọn mô hình `Good Fitting`
1. **Đánh giá trực quan bằng `Distribution Plot` (`sns.kdeplot` Actual `y` vs Predicted `y_pred`):**
   - `2` đường gần trùng nhau -> **mô hình rất tốt**.
   - `y_pred` lệch phải -> **mô hình dự đoán quá cao**.
   - `y_pred` lệch trái -> **mô hình dự đoán quá thấp**.
   - `y_pred` co / thu hẹp lại so với thực tế -> **mô hình bị underfit**.
2. **Thang đo định lượng chính (`MSE` và `R²`):**
   - **`MSE` (`mean_squared_error`):** Trung bình bình phương sai số $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ — **lấy đường hồi quy làm chuẩn**.
   - **`R²` (`r2_score` / `model.score`):** Hệ số xác định $R^2 = 1 - \frac{\text{MSE của đường hồi quy}}{\text{MSE của đường trung bình }\bar{y}}$ — **lấy đường trung bình $\bar{y}$ làm chuẩn**, tiến gần `1` là tốt.
3. **Đánh giá ngoài mẫu & Đánh giá chéo (`Out-of-sample` & `k-Fold Cross-Validation`):**
   - Tách `train_test_split(..., test_size=0.3 / 0.2, random_state=...)` để phát triển trên Train và kiểm thử trên Test.
   - Dùng **`k-Fold Cross-Validation`** để tận dụng hiệu quả toàn bộ tập Train cho việc so sánh, tìm bậc đa thức / siêu tham số tối ưu.
   - Kiểm soát cân bằng **`Good Fitting`** nằm giữa **`Overfitting`** (tốt trên Train nhưng kém trên Test do dữ liệu nhiễu/outlier "bẻ gãy" đường hồi quy) và **`Underfitting`** (kém trên cả Test do dữ liệu chưa đạt chuẩn, thiếu dữ liệu hoặc thuật toán quá đơn giản).
4. **Bước hoàn thiện triển khai cuối (Slide 56–57, tr. 28–29):**
   - *"Khi hoàn thành đánh giá mô hình nên sử dụng lại tất cả dữ liệu (`100%`) để phát triển lại mô hình để có hiệu suất tốt nhất."*

---

## Phần 2: Các yêu cầu đồ án trong `Note_PTDL.docx`

### 2.1. Triết lý Dashboard & Trực quan hóa dữ liệu (`10/10` & `23/10`)
- **Khung tư duy Dashboard:** **`GOAL + METRIC + KEY RESULT`** (`Goal` = đích đến, `Key` = hành động cần làm, `Metric` = đo tiến độ), bắt buộc kèm **động cơ** và **đề xuất hành động cụ thể** thì Dashboard mới có ý nghĩa.
- **Trình bày Demo (`10–15` phút):** Nêu rõ **triết lý xây dựng** + **kỹ thuật xây dựng**, trình bày cách làm và phương pháp áp dụng ngay trên Dashboard.
- **Quy chuẩn code trực quan:** Code phải xuất phát từ cấu trúc dữ liệu (**tạo `DataFrame` con từ dataset gốc -> vẽ qua `df.plot()` / `pyplot`**); phân loại chính xác biến (**định lượng rời rạc**, **định lượng liên tục**, **định tính**, **định tính thứ tự**) để chọn đúng loại biểu đồ.

### 2.2. Tương quan, ANOVA & Chuẩn dữ liệu đồ án (`30/10`)
- **Biểu diễn tương quan:** Dùng tường minh `Series.corr(other, method='...')` (tránh gọi mặc định `df.corr()` thiếu chuẩn phân tích theo loại biến):
  - `pearson`: `2` biến số tuyến tính liên tục (lưu ý bị ảnh hưởng bởi ngoại lệ).
  - `spearman`: biến có thứ bậc (`ordinal`) hoặc quan hệ phi tuyến dựa trên thứ hạng.
  - `kendall`: bổ sung theo slide.
- **Kiểm định ANOVA:** Dùng `one-way` / `two-way ANOVA` ($F = \frac{\text{MeanSquareBetween}}{\text{MeanSquareWithin}}$, `p-value`) để xác định nhóm/kết quả thăm dò nào có giá trị giải thích cao nhất.
- **Tiêu chuẩn dữ liệu đồ án:**
  - Khuyến khích **tự cào dữ liệu** (`Chợ Tốt`, ...) kết hợp kỹ thuật nâng cao bám chuẩn đầu ra để đạt khung điểm **Case Study (`8.5 – 10`)** (nếu dùng dữ liệu sẵn như UCI/Kaggle phải làm thêm hoàn thiện đáng kể).
  - Quy mô tối thiểu: **`>= 15` cột** và **`>= 200` mẫu**.

### 2.3. Mô hình, Kiến trúc Code Pattern & Kiểm định (`13/11` & `20/11`)
- **Thuật toán bắt buộc & Double-check:**
  - Bắt buộc dùng **các thuật toán ML truyền thống** (`Simple / Multivariable / Polynomial Regression`) làm nền tảng giải thích; có thể dùng thêm **thuật toán hộp đen** (`XGBoost`, `Random Forest`...) để **double-check** (không dùng Deep Learning).
  - Bám sát kỹ thuật trong slide bài giảng và giải thích được phần nâng cao áp dụng thêm bên ngoài.
- **Kiến trúc Code & Module hóa:**
  - **Không dồn code lên notebook, phải tách ra module** (`.py`).
  - Xây dựng **Code Pattern / mẫu code** rõ ràng (OOP / `Pipeline` / `Registry`) để đưa vào báo cáo.
  - Khi nói tới **Encoding**, phải trả lời được **dùng phương pháp nào** (`One-Hot`, `Ordinal`, ...) **và áp dụng ở đâu**.
- **Đánh giá & Kiểm định bắt buộc:**
  - Thiết kế thực nghiệm hợp lý, dùng **Cross-Validation**, so sánh trên bảng metric chính (**`MSE`, `R²`** cho hồi quy); hiểu và giải thích được cách tính, ví dụ minh họa, **chuẩn so sánh của từng thang đo** (`MSE` lấy đường hồi quy làm chuẩn, `R²` lấy đường trung bình làm chuẩn) và lý do chọn.
  - Dùng **Distribution Plot** (`p` vs `p^`) để đánh giá mức độ chồng khít (*overlap*) và nhận diện lỗi lệch của mô hình (dự đoán cao hơn hay thấp hơn thực tế).
- **Yêu cầu lưu trữ & Input động (dòng cuối `Note_PTDL.docx`):**
  - *"Xây dựng được một cấu trúc lưu trữ các mô hình đã xây dựng được."*
  - *"Mô hình có thể đáp ứng được số lượng biến do người dùng input."*
- **Sản phẩm, Phân công & Bảo vệ:**
  - Đủ `3` sản phẩm: **Báo cáo + File code + Slide**; trình bày kỹ **phân công công việc** trong đồ án; nắm vững bài khi giảng viên hỏi sâu về kỹ thuật.

---

## Phần 3: Ánh xạ vào hiện trạng dự án `PTDL_11-2026`

| Hạng mục từ `Bai05` & `Note_PTDL` | Hiện trạng triển khai trong workspace |
| :--- | :--- |
| **Dữ liệu tự cào `>= 15` cột, `>= 200` mẫu** | Đạt dư: `2.000` tin cào gốc (`21` cột) -> `1.818` dòng sạch x `75` cột ([clean_listings_spatial.csv](../data/processed/clean_listings_spatial.csv)), chia `Train/Test` `80/20` (`1.454 / 364`). |
| **Tách module & Encoding giải thích rõ** | [preprocessing.py](../02_preprocessing/preprocessing.py), [split_and_preprocess.py](../02_preprocessing/model_data_prepare/split_and_preprocess.py), [spatial_features.py](../02_preprocessing/model_data_prepare/spatial_features.py), [03_interior_encoding_experiment.ipynb](../02_preprocessing/03_interior_encoding_experiment.ipynb). |
| **EDA tạo `df` con, `Series.corr`, `ANOVA`** | [EDA_beforeImpute.ipynb](../03_eda/EDA_beforeImpute.ipynb) (kèm [eda_stats.py](../03_eda/eda_stats.py), [eda_plots.py](../03_eda/eda_plots.py)) và [EDA_imputeQuality.ipynb](../03_eda/EDA_imputeQuality.ipynb). |
| **Truyền thống -> Hộp đen, `Pipeline(include_bias=False)`, `CV`, `MSE/R²`, `Distribution Plot`** | [DS111_6_phases.ipynb](../04_modeling/kaggle_final/DS111_6_phases.ipynb) (`5` họ mới không `MLP`), [feature_selector.py](../04_modeling/feature_selector.py), [experiment_summary.md](../04_modeling/results/experiment_summary.md) & biểu đồ `01–07` tại [04_modeling/figures/](../04_modeling/figures/). |
| **Phân tích lỗi đuôi, `FS4`, `Tweedie/Hybrid`** | [tail_features.py](../04_modeling/tail_features.py), [tail_improvement.ipynb](../04_modeling/archive/v1_and_ablation/tail_improvement.ipynb), [feature_ablation_23.ipynb](../04_modeling/archive/v1_and_ablation/feature_ablation_23.ipynb), [error_analysis.md](../04_modeling/results/error_analysis.md). |
| **Lưu trữ model, refit `100%`, nhận input động** | [predictor.py](../04_modeling/kaggle_final/delivery/predictor.py), [model_registry.json](../04_modeling/kaggle_final/delivery/model_registry.json), [deploy_handoff.md](../04_modeling/results/deploy_handoff.md) (`5` model `.joblib` chốt trên `1.818` mẫu; bản tham chiếu cũ ở [legacy_local](../04_modeling/archive/legacy_local/)). |
| **Dashboard (`Goal-Metric-Key Result`) & Báo cáo `Template_DS111`** | Đã có [05_dashboard/app.py](../05_dashboard/app.py) (`931` dòng Streamlit demo), tiếp tục đồng bộ dự đoán `5` họ từ Kaggle và ghép báo cáo [Template_DS111.docx](./templates/Template_DS111.docx). |
