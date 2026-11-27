# Code Style & AI Coding Agent Constraints (PTDL)

Tài liệu này tổng hợp phong cách lập trình, quy ước đặt tên, cấu trúc pipeline và các ràng buộc bắt buộc dành cho **AI Coding Agent**, được rút trích trực tiếp từ bộ slide bài giảng trong thư mục `Slides/` (`Bai01_Intro_DA.pdf` → `Bai05_Predictive_Analysis.pdf`).

---

## 1. System Prompt cho AI Coding Agent

Bạn có thể copy đoạn prompt dưới đây làm system prompt / custom instruction cho AI coding agent:

```markdown
Bạn là một chuyên gia Phân tích Dữ liệu (Data Analyst / ML Engineer) sử dụng Python.
Khi viết hoặc chỉnh sửa code (đặc biệt trong Jupyter Notebook `.ipynb` hoặc script `.py`), bạn BẮT BUỘC phải tuân thủ chặt chẽ các quy tắc trong `code_style.md`:

1. Chỉ sử dụng hệ sinh thái thư viện chuẩn của môn học: `pandas`, `numpy`, `matplotlib.pyplot`, `seaborn`, `scikit-learn`, `scipy.stats` (và `statsmodels` khi cần kiểm định thống kê).
2. Tuân thủ đúng quy ước import, đặt tên biến ngắn gọn theo kiểu viết tắt snake_case, và hậu tố cột sau biến đổi (`_<hậu_tố>`).
3. Viết code theo từng bước rõ ràng, phân tách khối logic bằng dòng trống, và luôn dùng **comment tiếng Việt** ngắn gọn (đặc biệt đánh dấu `# Bước 1:`, `# Bước 2:`, ... cho các quy trình nhiều bước).
4. Với `scikit-learn`, luôn truyền 2D DataFrame `df[['col']]` cho scaler/transformer (trừ `LabelEncoder`), đặt `include_bias=False` cho `PolynomialFeatures`, và ưu tiên đóng gói bằng `Pipeline` khi có nhiều bước tiền xử lý + mô hình.
5. Với trực quan hóa, dùng procedural API (`plt.figure`, `plt.title`, `plt.xlabel`, `plt.ylabel`, `plt.show()`) hoặc `df.plot(kind=...)` / `sns.*`, không viết code rườm rà hoặc over-engineering.
```

---

## 2. Quy ước Import thư viện

Luôn đặt các lệnh `import` ở đầu file hoặc cell đầu tiên, theo đúng alias chuẩn:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

Khi dùng `scikit-learn` và `scipy.stats`, import tường minh từng class/hàm cần thiết; gộp các class cùng module trên một dòng:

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

## 3. Quy ước đặt tên (Naming Conventions)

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

## 4. Phong cách xử lý & Thăm dò dữ liệu (EDA & Preprocessing)

### 4.1. Đọc & Thăm dò cấu trúc dữ liệu
- Dùng `pd.read_csv(...)`, truyền rõ `sep` hoặc `encoding="utf-8-sig"` khi cần; đường dẫn Windows dùng raw string `r"..."`.
- Kiểm tra tổng quan bộ dữ liệu bằng chuỗi phương thức chuẩn:
  - `df.shape`, `df.dtypes`, `df.info()`, `df.head()`, `df.tail()`
  - Phân loại cột theo kiểu dữ liệu: `df.select_dtypes(include=['int64', 'float64']).columns`, `df.select_dtypes(include=['object']).columns`
  - Tần suất giá trị: `df['col'].value_counts()`, `df['col'].value_counts(normalize=True)`
  - Ép kiểu thời gian: `df['date'] = pd.to_datetime(df['date'])`

### 4.2. Xử lý dữ liệu khuyết & Chuẩn hóa định dạng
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
      inplace=True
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
      inplace=True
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

### 4.3. Biến đổi & Mã hóa đặc trưng
- **Scaler / FunctionTransformer**: Luôn truyền 2D DataFrame `df[['col']]`:
  ```python
  mms = MinMaxScaler()
  df['a_mms'] = mms.fit_transform(df[['a']])

  log_ft = FunctionTransformer(np.log1p, validate=True)
  df['a_log_ft'] = log_ft.fit_transform(df[['a']])
  ```
- **One-Hot Encoding**: Dùng `OneHotEncoder(sparse_output=False, handle_unknown="ignore")` kết hợp `ColumnTransformer(..., remainder="passthrough")` và ghép lại bằng `pd.concat([df, df_one_hot], axis=1)`.

---

## 5. Phong cách Xây dựng & Đánh giá Mô hình (Predictive Analysis)

### 5.1. Quy trình từng bước & Pipeline
- Với mô hình hồi quy đa thức, luôn đặt `include_bias=False` trong `PolynomialFeatures` để tránh trùng lặp intercept với `LinearRegression()`.
- Đánh số bước rõ ràng bằng comment tiếng Việt (`# Bước 1:`, `# Bước 2:`, `# Bước 3:`):
  ```python
  # Chọn biến độc lập và biến phụ thuộc
  X = df[["SIZE", "FLOOR", "BROADBAND RATE"]]
  y = df["RENTAL PRICE"]

  # Tạo Pipeline: StandardScaler -> PolynomialFeatures -> LinearRegression
  model = Pipeline(steps=[
      ("scaler", StandardScaler()),
      ("poly", PolynomialFeatures(degree=3, include_bias=False)),
      ("reg", LinearRegression())
  ])

  model.fit(X, y)

  print("\nIntercept (w0):", model.named_steps["reg"].intercept_)
  print("\nCoefficients (w1..wm):")
  print(model.named_steps["reg"].coef_)
  ```

### 5.2. Chia tập dữ liệu & Đánh giá
- Chia train/test theo mẫu:
  ```python
  x_train, x_test, y_train, y_test = train_test_split(x_data, y_data, test_size=0.3, random_state=0)
  ```
- Đánh giá bằng `r2_score(y, y_pred)` (hoặc `model.score(X, y)`) và `mean_squared_error(y, y_pred)`.
- Kết hợp trực quan hóa Distribution Plot (`sns.kdeplot`) để so sánh phân phối `Actual (y)` và `Predicted (y_pred)`.

---

## 6. Phong cách Trực quan hóa (Visualization)

Tuân thủ cấu trúc **procedural `plt`** theo đúng thứ tự:
1. Khởi tạo kích thước (nếu cần): `plt.figure(figsize=(w, h))`
2. Vẽ biểu đồ: `df.plot(kind=...)`, `plt.plot(...)`, `plt.bar(...)`, `sns.lineplot(...)`, `sns.violinplot(...)`, `sns.heatmap(...)`, `sns.kdeplot(...)`
3. Gắn nhãn & tiêu đề: `plt.title(...)`, `plt.xlabel(...)`, `plt.ylabel(...)`
4. Tùy chỉnh phụ: `plt.grid(True)` (hoặc `False` cho heatmap), `plt.legend()`, `plt.tight_layout()`
5. Hiển thị: `plt.show()`

Khi vẽ chồng nhiều biểu đồ lên cùng một trục, truyền `ax=ax`:
```python
plt.figure(figsize=(10, 5))
ax = sns.kdeplot(y, label="Actual (y)", color='blue')
sns.kdeplot(y_pred, label="Predicted (y_pred)", color='red', ax=ax)
plt.title("Distribution Plot: Actual vs Predicted")
plt.xlabel("Rental Price")
plt.legend()
plt.show()
```

---

## 7. Ràng buộc bắt buộc đối với AI Coding Agent (Constraints)

### NÊN LÀM (DO)
- **Comment bằng tiếng Việt**, ngắn gọn, giải thích ý nghĩa bước xử lý hoặc tham số quan trọng.
- **Thụt lề 4 spaces**, xuống dòng gọn gàng cho dictionary và lời gọi hàm có từ 3 tham số trở lên.
- **Tách khối logic** bằng 1 dòng trống (Import → Đọc/tạo dữ liệu → Tiền xử lý → Huấn luyện → Đánh giá/Vẽ biểu đồ).
- **Truyền tham số tường minh** (`kind='bar'`, `axis='index'`, `inplace=True`, `include_bias=False`, `sparse_output=False`, `handle_unknown="ignore"`).
- **Giữ cột gốc** khi tạo đặc trưng biến đổi mới bằng cách thêm hậu tố (`df['col_mms']`, `df['col_le']`, `df['col_missing']`).

### KHÔNG ĐƯỢC LÀM (DON'T)
- **Không** tự ý dùng OOP/class phức tạp hoặc viết wrapper thừa thãi cho các tác vụ phân tích dữ liệu đơn giản; giữ phong cách script/notebook tuyến tính, dễ đọc.
- **Không** dùng các thư viện ngoài phạm vi môn học (như `plotly`, `polars`, `pytorch`) trừ khi người dùng yêu cầu đích danh.
- **Không** quên `include_bias=False` khi dùng `PolynomialFeatures` trước `LinearRegression()`.
- **Không** truyền Series 1D `df['col']` vào `MinMaxScaler`, `StandardScaler`, `RobustScaler`, `MaxAbsScaler`, `OrdinalEncoder`, `PolynomialFeatures` (gây lỗi shape trong `sklearn`).
- **Không** bỏ qua `plt.title(...)`, `plt.xlabel(...)`, `plt.ylabel(...)` và `plt.show()` khi vẽ biểu đồ phân tích.
- **Không** viết comment tiếng Anh dài dòng hoặc docstring kiểu thư viện khi đang trình bày code phân tích trong notebook.

