---
trigger: model_decision
description: Quy chuẩn EDA, tiền xử lý, mô hình hồi quy và đặt tên biến/cột chuyên biệt cho đồ án PTDL_11-2026 (bổ sung cho python-style.md và data-visualization.md).
---

# Code Style & Quy Chuẩn Phân Tích Dữ Liệu (PTDL)

Tài liệu này tổng hợp quy ước đặt tên, cấu trúc pipeline và ràng buộc chuyên biệt cho đồ án **PTDL_11-2026**, rút trích từ bộ slide bài giảng trong `slides/` (`Bai01_Intro_DA.pdf` -> `Bai05_Predictive_Analysis.pdf`).

- Quy chuẩn PEP 8 và viết code ngắn gọn áp dụng theo [python-style.md](./python-style.md).
- Quy chuẩn ưu tiên hàm vẽ tích hợp sẵn của Pandas áp dụng theo [data-visualization.md](./data-visualization.md).

---

## 1. Quy ước Import thư viện

Luôn đặt các lệnh `import` ở đầu file hoặc cell đầu tiên, phân nhóm theo PEP 8 (thư viện chuẩn -> bên thứ ba -> nội bộ) và theo đúng alias chuẩn của môn học (`pandas`, `numpy`, `matplotlib.pyplot`, `seaborn`, `scikit-learn`, `scipy.stats`, `statsmodels` khi cần kiểm định):

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

Khi dùng `scikit-learn` và `scipy.stats`, import tường minh từng class/hàm cần thiết (giữ độ dài dòng <= 79 ký tự):

```python
from sklearn.preprocessing import (
    MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler,
    FunctionTransformer, LabelEncoder, OrdinalEncoder, OneHotEncoder,
    PolynomialFeatures,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from scipy import stats
from scipy.stats import pearsonr, spearmanr, kendalltau
```

---

## 2. Quy ước đặt tên (Naming Conventions)

| Đối tượng | Quy ước đặt tên | Ví dụ trong Slides |
| :--- | :--- | :--- |
| DataFrame chính | `df` (hoặc `dataset` trong Power BI) | `df = pd.DataFrame(data)` |
| Series đơn lẻ | `s` hoặc tên mang nghĩa | `s = pd.Series([...])`, `sales = pd.Series(...)` |
| Dictionary dữ liệu mẫu | `data` (hoặc `d` cho dict ánh xạ) | `data = {'a': [...], 'b': [...]}` |
| Scaler / Transformer / Encoder | Viết tắt snake_case theo tên class | `mms`, `ss`, `mas`, `rs`, `log_ft`, `sqrt_ft`, `ohe`, `ct`, `ord_enc`, `poly`, `scaler` |
| Cột mới sau biến đổi | `<tên_cột_gốc>_<hậu_tố>` | `a_missing`, `width_m`, `a_mms`, `a_ss`, `a_mas`, `a_rs`, `a_log_ft`, `b_sqrt`, `dia_chi_le` |
| Tập đặc trưng & biến mục tiêu | `X`, `y` (hoặc `x_data`, `y_data`) | `X = df[["SIZE", "FLOOR"]]`, `y = df["RENTAL PRICE"]` |
| Tập train / test | `x_train`, `x_test`, `y_train`, `y_test` | `x_train, x_test, y_train, y_test = train_test_split(...)` |
| Dữ liệu sau biến đổi | `X_scaled`, `X_poly`, `x_one_hot`, `df_one_hot` | `X_poly = poly.fit_transform(X_scaled)` |
| Mô hình & dự đoán | `model` (hoặc `lr`), `y_pred` | `model = LinearRegression()`, `y_pred = model.predict(X)` |
| Chỉ số thống kê / đánh giá | `f_stat`, `p_value`, `r`, `sp`, `tau`, `p`, `mse` | `f_stat, p_value = stats.f_oneway(A, B, C)` |

---

## 3. Phong cách xử lý & Thăm dò dữ liệu (EDA & Preprocessing)

### 3.1. Đọc & Thăm dò cấu trúc dữ liệu
- Dùng `pd.read_csv(...)`, truyền rõ `sep` hoặc `encoding="utf-8-sig"` khi cần; đường dẫn Windows dùng raw string `r"..."`.
- Kiểm tra tổng quan bộ dữ liệu bằng chuỗi phương thức chuẩn:
  - `df.shape`, `df.dtypes`, `df.info()`, `df.head()`, `df.tail()`
  - Phân loại cột theo kiểu dữ liệu: `df.select_dtypes(include=['int64', 'float64']).columns`, `df.select_dtypes(include=['object']).columns`
  - Tần suất giá trị: `df['col'].value_counts()`, `df['col'].value_counts(normalize=True)`
  - Ép kiểu thời gian: `df['date'] = pd.to_datetime(df['date'])`

### 3.2. Xử lý dữ liệu khuyết & Chuẩn hóa định dạng
- Chuẩn hóa các ký hiệu khuyết tự nhiên về `np.nan`:
  ```python
  df = df.replace(["?", ".", "-"], np.nan)
  ```
- Dùng **named arguments** (`value=...`, `axis=...`, `subset=...`, `inplace=True`) và ưu tiên truyền `dict` vào `df.fillna(..., inplace=True)` khi điền nhiều cột:
  ```python
  df.fillna(
      {
          'a': df['a'].mean(),
          'b': df['b'].median(),
          'c': df['c'].mode()[0],
      },
      inplace=True,
  )
  ```
- Hoặc điền giá trị cố định (`-1`, `'Missing'`):
  ```python
  df.fillna(
      {
          'a': -1,
          'b': -1,
          'c': 'Missing',
      },
      inplace=True,
  )
  ```
- Tạo nhãn dữ liệu bị thiếu (Missingness Indicator):
  ```python
  df['a_missing'] = df['a'].isna().astype(int)
  ```
- Xóa dòng/cột khuyết bằng `axis='index'` hoặc `axis='columns'` (tường minh thay vì chỉ dùng `0`/`1`):
  ```python
  df.dropna(axis='index', subset=['a', 'b'], inplace=True)
  col_nan = [col for col in ['a', 'b'] if df[col].isna().any()]
  df.drop(columns=col_nan, inplace=True)
  ```

### 3.3. Biến đổi & Mã hóa đặc trưng
- **Scaler / FunctionTransformer**: Luôn truyền 2D DataFrame `df[['col']]`:
  ```python
  mms = MinMaxScaler()
  df['a_mms'] = mms.fit_transform(df[['a']])

  log_ft = FunctionTransformer(np.log1p, validate=True)
  df['a_log_ft'] = log_ft.fit_transform(df[['a']])
  ```
- **One-Hot Encoding**: Dùng `OneHotEncoder(sparse_output=False, handle_unknown="ignore")` kết hợp `ColumnTransformer(..., remainder="passthrough")` và ghép lại bằng `pd.concat([df, df_one_hot], axis=1)`.

---

## 4. Phong cách Xây dựng & Đánh giá Mô hình (Predictive Analysis)

### 4.1. Quy trình từng bước & Pipeline
- Với mô hình hồi quy đa thức, luôn đặt `include_bias=False` trong `PolynomialFeatures` để tránh trùng lặp intercept với `LinearRegression()`.
- Đánh số bước rõ ràng bằng comment tiếng Việt (`# Bước 1:`, `# Bước 2:`, `# Bước 3:`):
  ```python
  # Bước 1: Chọn biến độc lập và biến phụ thuộc
  X = df[["SIZE", "FLOOR", "BROADBAND RATE"]]
  y = df["RENTAL PRICE"]

  # Bước 2: Tạo Pipeline: StandardScaler -> PolynomialFeatures -> LinearRegression
  model = Pipeline(steps=[
      ("scaler", StandardScaler()),
      ("poly", PolynomialFeatures(degree=3, include_bias=False)),
      ("reg", LinearRegression()),
  ])

  # Bước 3: Huấn luyện và kiểm tra hệ số
  model.fit(X, y)
  print("\nIntercept (w0):", model.named_steps["reg"].intercept_)
  print("\nCoefficients (w1..wm):")
  print(model.named_steps["reg"].coef_)
  ```

### 4.2. Chia tập dữ liệu & Đánh giá
- Chia train/test theo mẫu:
  ```python
  x_train, x_test, y_train, y_test = train_test_split(
      x_data, y_data, test_size=0.3, random_state=0
  )
  ```
- Đánh giá bằng `r2_score(y, y_pred)` (hoặc `model.score(X, y)`) và `mean_squared_error(y, y_pred)`.
- Kết hợp trực quan hóa Distribution Plot (`sns.kdeplot`) để so sánh phân phối `Actual (y)` và `Predicted (y_pred)`.

---

## 5. Phong cách Trực quan hóa (Visualization)

Ưu tiên sử dụng phương thức vẽ tích hợp sẵn của Pandas (`df.plot()`, `s.plot()`, `df.hist()`, `df.boxplot()`) theo [data-visualization.md](./data-visualization.md). Khi cần `matplotlib`/`seaborn` hoặc chồng nhiều lớp lên cùng một trục (`ax=ax`), tuân thủ cấu trúc **procedural `plt`** theo đúng thứ tự:

1. Khởi tạo kích thước (nếu cần): `plt.figure(figsize=(w, h))`
2. Vẽ biểu đồ: `df.plot(kind=...)` hoặc `sns.violinplot(...)`, `sns.heatmap(...)`, `sns.kdeplot(...)`, `plt.plot(...)`
3. Gắn nhãn & tiêu đề: `plt.title(...)`, `plt.xlabel(...)`, `plt.ylabel(...)`
4. Tùy chỉnh phụ: `plt.grid(True)` (hoặc `False` cho heatmap), `plt.legend()`, `plt.tight_layout()`
5. Hiển thị: `plt.show()`

```python
plt.figure(figsize=(10, 5))
ax = sns.kdeplot(y, label="Actual (y)", color='blue')
sns.kdeplot(y_pred, label="Predicted (y_pred)", color='red', ax=ax)
plt.title("Distribution Plot: Actual vs Predicted")
plt.xlabel("Rental Price")
plt.ylabel("Density")
plt.legend()
plt.show()
```

---

## 6. Ràng buộc chuyên biệt cho đồ án PTDL (Constraints)

### NÊN LÀM (DO)
- **Giới hạn độ dài tệp (<= 500 dòng/file):** Mọi tệp mã nguồn (`.py`) không vượt quá 500 dòng; khi sắp chạm ngưỡng phải tách module theo đúng trách nhiệm (Modular Architecture / Separation of Concerns), tuân thủ đầy đủ coding pattern và quy chuẩn trình bày tại [python-style.md](./python-style.md) cùng [data-visualization.md](./data-visualization.md).
- **Comment bằng tiếng Việt**, ngắn gọn, giải thích ý nghĩa bước xử lý hoặc tham số quan trọng.
- **Tách khối logic** bằng 1 dòng trống (Import -> Đọc/tạo dữ liệu -> Tiền xử lý -> Huấn luyện -> Đánh giá/Vẽ biểu đồ).
- **Truyền tham số tường minh** (`kind='bar'`, `axis='index'`, `inplace=True`, `include_bias=False`, `sparse_output=False`, `handle_unknown="ignore"`).
- **Giữ cột gốc** khi tạo đặc trưng biến đổi mới bằng cách thêm hậu tố (`df['col_mms']`, `df['col_le']`, `df['col_missing']`).

### KHÔNG ĐƯỢC LÀM (DON'T)
- **Không** tự ý dùng OOP/class phức tạp hoặc viết wrapper thừa thãi cho các tác vụ phân tích dữ liệu đơn giản; giữ phong cách script/notebook tuyến tính, dễ đọc.
- **Không** dùng các thư viện ngoài phạm vi môn học (như `plotly`, `polars`, `pytorch`) trừ khi người dùng yêu cầu đích danh.
- **Không** quên `include_bias=False` khi dùng `PolynomialFeatures` trước `LinearRegression()`.
- **Không** truyền Series 1D `df['col']` vào `MinMaxScaler`, `StandardScaler`, `RobustScaler`, `MaxAbsScaler`, `OrdinalEncoder`, `PolynomialFeatures` (gây lỗi shape trong `sklearn`).
- **Không** bỏ qua `plt.title(...)`, `plt.xlabel(...)`, `plt.ylabel(...)` và `plt.show()` khi vẽ biểu đồ phân tích.
