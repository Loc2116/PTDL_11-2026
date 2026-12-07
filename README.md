# PTDL_11-2026 — Đồ án DS111 (Phân tích dữ liệu bất động sản TP.HCM)

Kho lưu trữ mã nguồn, dữ liệu và tài liệu thực hiện đồ án môn **DS111 - Phân tích dữ liệu**.

## Cấu trúc thư mục

```text
PTDL_11-2026/
├── .agents/rules/                      # Quy chuẩn cho AI coding agent
│   ├── code_style.md                   # Quy chuẩn đặt tên, EDA, Pipeline (PTDL)
│   ├── data-visualization.md           # Quy chuẩn trực quan hóa (ưu tiên Pandas plot)
│   └── python-style.md                 # Quy chuẩn Python PEP 8 & notebook
├── 01_crawling/                        # Bước 1: Thu thập dữ liệu (Scrapling)
│   ├── crawling_pipeline.ipynb
│   └── scrapling_crawler.py
├── 02_preprocessing/                   # Bước 2: Kiểm toán & tiền xử lý dữ liệu
│   ├── 01_data_quality_audit.ipynb
│   ├── 02_preprocessing_pipeline.ipynb
│   ├── 03_interior_encoding_experiment.ipynb
│   ├── data_audit.py
│   └── preprocessing.py
├── 03_eda/                             # Bước 3: Thăm dò dữ liệu & chọn đặc trưng
│   └── eda_feature_selection.ipynb
├── 04_modeling/                        # Bước 4: Huấn luyện & đánh giá mô hình
├── 05_dashboard/                       # Bước 5: Dashboard trực quan & dự đoán
├── data/                               # Dữ liệu xuyên suốt các giai đoạn
│   ├── raw/raw_listings.csv            # Dữ liệu thô (2.000 mẫu, 21 cột)
│   ├── processed/clean_listings.csv    # Dữ liệu sau làm sạch & mã hóa
│   ├── features/selected_features.csv  # Dữ liệu đặc trưng đã chọn sau EDA
│   └── handbook/                       # Từ điển dữ liệu & ghi chú bàn giao
│       ├── raw_data_handbook.txt
│       ├── clean_data_dictionary.csv
│       └── preprocessing_handoff_notes.txt
├── docs/                               # Tài liệu yêu cầu & phân công nhóm
│   ├── project_requirements.md
│   ├── team_assignment.md
│   ├── course_notes.txt
│   └── templates/                      # Biểu mẫu nộp bài & slide gốc
│       ├── Template_DS111.docx
│       ├── Slides.pptx
│       └── PhanCong_DS111.xlsx
├── slides/                             # Slide bài giảng môn DS111 (PDF)
└── assets/                             # Sơ đồ và hình ảnh minh họa
    ├── project_pipeline_diagram.png
    └── team_assignment_diagram.png
```

## Luồng dữ liệu & cách chạy nhanh

1. **Tiền xử lý bằng script (chạy từ mọi thư mục):**
   ```bash
   python 02_preprocessing/preprocessing.py
   ```
   Đọc `data/raw/raw_listings.csv` và xuất `data/processed/clean_listings.csv`.
2. **Chạy notebook theo từng giai đoạn:**
   Mở notebook trực tiếp trong thư mục bước tương ứng (`01_crawling/`, `02_preprocessing/`, `03_eda/`) để các đường dẫn tương đối (`../data/...`) và module cục bộ (`data_audit.py`, `preprocessing.py`) hoạt động đồng nhất trên Windows và macOS.
3. **Tài liệu tham chiếu chính:**
   - Yêu cầu môn học: [docs/project_requirements.md](./docs/project_requirements.md)
   - Phân công nhóm 3 thành viên: [docs/team_assignment.md](./docs/team_assignment.md)
   - Quy chuẩn code & trực quan hóa: [.agents/rules/code_style.md](./.agents/rules/code_style.md)
