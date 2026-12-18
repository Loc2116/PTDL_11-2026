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
│   ├── 04_regex_text_recovery_audit.ipynb
│   ├── Impute_Iterative.py
│   ├── data_audit.py
│   ├── preprocessing.py
│   └── model_data_prepare/             # Tạo biến không gian & chia Train/Test
├── 03_eda/                             # Bước 3: Thăm dò dữ liệu & chọn đặc trưng
│   ├── EDA_beforeImpute.ipynb
│   ├── EDA_imputeQuality.ipynb
│   ├── eda_feature_selection.ipynb
│   └── eda_results_summary.md
├── 04_modeling/                        # Bước 4: Huấn luyện & đánh giá mô hình
│   ├── kaggle_final/                   # Pipeline 6 pha chính thức (5 họ mới, đã xuất delivery/ từ Kaggle)
│   ├── feature_selector.py             # Bộ chọn tập biến FS1..FS3
│   ├── tail_features.py                # Đặc trưng văn bản siêu sang & cụm không gian OOF
│   ├── model_registry.py               # Lưu trữ & định tuyến input động
│   ├── models/deploy/                  # Bộ deploy tham chiếu (7 mô hình refit 100%)
│   ├── results/                        # Bảng chỉ số, phân tích lỗi & ablation
│   ├── figures/                        # Biểu đồ đánh giá & distribution plots
│   └── archive/                        # Lưu trữ thử nghiệm cũ (v1, v2, v3 MLP, v4 cũ, kaggle scripts)
├── 05_dashboard/                       # Bước 5: Dashboard trực quan & dự đoán
│   ├── app.py                          # Ứng dụng Streamlit Demo phân tầng địa lý
│   ├── Nangcao_dashboard/              # Module sinh nhận xét động (smart_narrative)
│   └── mo_dashboard.bat
├── archive/                            # Bản nháp cũ ngoài luồng (LLM imputation, draft preprocessing)
├── data/                               # Dữ liệu xuyên suốt các giai đoạn
│   ├── raw/raw_listings.csv            # Dữ liệu thô (2.000 mẫu, 21 cột)
│   ├── processed/clean_listings.csv    # Dữ liệu sau làm sạch & mã hóa
│   ├── features/selected_features.csv  # Dữ liệu đặc trưng đã chọn sau EDA
│   ├── splits/                         # Tập Train/Test cố định (80/20)
│   ├── external/                       # Dữ liệu GIS nguồn ngoài (OSM, DataSuds, OSRM)
│   └── handbook/                       # Từ điển dữ liệu & ghi chú bàn giao
├── docs/                               # Tài liệu yêu cầu, bàn giao & tổng hợp
│   ├── CODEX_HANDOFF.md
│   ├── Note_PTDL.docx
│   ├── bai05_and_project_requirements.md
│   ├── bai05_and_project_requirements.html
│   ├── literature_review_hcmc_house_price.md
│   ├── tong_hop_thu_nghiem_va_chon_mo_hinh.md
│   ├── project_requirements.md
│   ├── team_assignment.md
│   ├── course_notes.txt
│   └── templates/                      # Biểu mẫu nộp bài, slide & phân công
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
2. **Pipeline mô hình hóa chính thức:**
   Notebook [04_modeling/kaggle_final/DS111_6_phases.ipynb](./04_modeling/kaggle_final/DS111_6_phases.ipynb) triển khai `5` họ mô hình (`Simple`, `OLS`, `Poly`, `XGBoost`, `LightGBM` kèm biến thể `Tweedie p=1.5`, đã bỏ `MLP`) trên `data/` cố định.
3. **Tài liệu tham chiếu chính:**
   - Bàn giao & hiện trạng: [docs/CODEX_HANDOFF.md](./docs/CODEX_HANDOFF.md)
   - Yêu cầu môn học: [docs/project_requirements.md](./docs/project_requirements.md)
   - Phân công nhóm 3 thành viên: [docs/team_assignment.md](./docs/team_assignment.md)
   - Quy chuẩn code & trực quan hóa: [.agents/rules/code_style.md](./.agents/rules/code_style.md)
