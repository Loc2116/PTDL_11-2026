---
trigger: model_decision
description: Quy chuẩn viết, chỉnh sửa và review mã nguồn Python (.py) và Jupyter Notebook (.ipynb) trong repo PTDL_11-2026.
---

# Quy Chuẩn Code Python (PTDL_11-2026)

- **Ngắn gọn & Pythonic:** Viết code súc tích, loại bỏ biến trung gian và các bước rườm rà không cần thiết; tận dụng tối đa hàm tích hợp sẵn và idioms của Python/Pandas.
- **Tuân thủ PEP 8 cốt lõi:**
  - Thụt lề chuẩn **4 spaces** (không dùng Tab); tách khối logic bằng dòng trống hợp lý (2 dòng trống quanh hàm/class cấp cao, 1 dòng trống giữa phương thức hoặc các bước xử lý).
  - Sắp xếp import ở đầu file/cell theo **3 nhóm** cách nhau 1 dòng trống: (1) Thư viện chuẩn Python, (2) Thư viện bên thứ ba (`pandas`, `numpy`, `matplotlib`, `seaborn`, `sklearn`, `scipy`...), (3) Module nội bộ của dự án.
  - Đặt tên chuẩn: `snake_case` cho biến, hàm và module; `PascalCase` cho class; `UPPER_SNAKE_CASE` cho hằng số.
  - Giới hạn độ dài dòng: tối đa **79 ký tự** cho dòng code, tối đa **72 ký tự** cho comment và docstring.
- **Phân biệt `.py` và `.ipynb`:**
  - Với script/module `.py`: viết docstring chuẩn **PEP 257** đầy đủ cho module, class và hàm khi cần thiết.
  - Với notebook phân tích (`.ipynb`): giữ cấu trúc tuyến tính theo từng bước (`# Bước 1:`, ...) kèm comment tiếng Việt ngắn gọn; tránh OOP/class phức tạp hoặc docstring dài dòng kiểu thư viện.
- **Giới hạn độ dài tệp (<= 500 dòng/file):**
  - Mỗi tệp mã nguồn (`.py`) **không vượt quá 500 dòng** (tính cả dòng trống, comment và docstring).
  - Khi tệp vượt hoặc sắp chạm ngưỡng 500 dòng, phải **tách module theo đúng trách nhiệm** (*Modular Architecture / Separation of Concerns* — ví dụ tách tầng dữ liệu, xử lý/tính toán, cấu hình/hằng số, trực quan hóa và giao diện), tái sử dụng qua `import` rõ ràng và **giữ nguyên API công khai** để không làm gãy các file gọi đến.
  - Không "lách" giới hạn 500 dòng bằng cách nén code thành dòng quá dài (> 79 ký tự), xóa dòng trống tách khối hay bỏ comment/docstring cần thiết.
  - Mọi tệp sau khi tách vẫn phải tuân thủ đầy đủ coding pattern của đồ án (Modular Architecture, `Pipeline` + `ColumnTransformer`, Custom Transformer `fit`/`transform`, Model Registry), PEP 8/PEP 257 và quy chuẩn trình bày tại [code_style.md](./code_style.md) cùng [data-visualization.md](./data-visualization.md).
- **Quy chuẩn đồ án PTDL:** Tuân thủ quy ước đặt tên, đầu vào 2D (`df[['col']]`) cho scaler/transformer, `include_bias=False` cho `PolynomialFeatures` và hệ sinh thái thư viện chuẩn tại [code_style.md](./code_style.md).
