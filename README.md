# PTDL_11-2026 — Đồ án DS111 (Phân tích dữ liệu bất động sản TP.HCM)

Kho lưu trữ mã nguồn, dữ liệu và tài liệu thực hiện đồ án môn **DS111 - Phân tích dữ liệu**.

## Cấu trúc thư mục

```text
PTDL_11-2026/
├── .agents/                               # Quy chuẩn Python, EDA, biểu đồ & skill báo cáo
│   ├── rules/
│   │   ├── code_style.md
│   │   ├── data-visualization.md
│   │   └── python-style.md
│   └── skills/ds111-technical-report/
├── 01_crawling/                           # Bước 1: Thu thập dữ liệu (Scrapling)
│   ├── crawling_pipeline.ipynb
│   └── scrapling_crawler.py
├── 02_preprocessing/                      # Bước 2: Kiểm toán, làm sạch & điền khuyết
│   ├── __init__.py
│   ├── 01_data_quality_audit.ipynb
│   ├── 02_preprocessing_pipeline.ipynb
│   ├── 03_interior_encoding_experiment.ipynb
│   ├── 04_regex_text_recovery_audit.ipynb
│   ├── data_audit.py
│   ├── preprocessing.py
│   ├── Impute_Iterative.py
│   └── model_data_prepare/                # Tạo biến không gian & chia Train/Test
│       ├── __init__.py
│       ├── spatial_features.py
│       └── split_and_preprocess.py
├── 03_eda/                                # Bước 3: Thăm dò dữ liệu & ANOVA
│   ├── __init__.py
│   ├── EDA_beforeImpute.ipynb             # Notebook EDA chính (24 quận, chưa điền ML)
│   ├── EDA_imputeQuality.ipynb
│   ├── eda_stats.py                       # Module thống kê & kiểm định giả thuyết
│   ├── eda_plots.py                       # Module trực quan hóa EDA
│   ├── eda_results_summary.md             # [Lịch sử] Tóm tắt EDA v1 cũ (22 quận)
│   ├── figures/                           # Biểu đồ gốc (impute_quality & EDA v1)
│   └── figures_24q/                       # Ảnh trích từ EDA_beforeImpute (24 quận)
├── 04_modeling/                           # Bước 4: Huấn luyện & đánh giá mô hình
│   ├── __init__.py
│   ├── kaggle_final/                      # Pipeline 6 pha chính thức (5 họ chốt, delivery/ từ Kaggle)
│   ├── feature_selector.py                # Bộ chọn tập biến FS1..FS3
│   ├── tail_features.py                   # Đặc trưng văn bản siêu sang & cụm không gian OOF
│   ├── results/                           # Bảng chỉ số tóm tắt, phân tích lỗi, ablation & deploy_handoff
│   ├── figures/                           # Biểu đồ đánh giá & distribution plots (5 mô hình chốt)
│   └── archive/                           # Lưu trữ thử nghiệm cũ (v1, v2, v3 MLP, v4 cũ, legacy_local)
├── 05_dashboard/                          # Bước 5: Dashboard tương tác (3 tầng)
│   ├── __init__.py
│   ├── app.py                             # Presentation Layer (Streamlit + Plotly)
│   ├── data_service.py                    # Data Layer (nạp & tổng hợp phân khúc)
│   ├── consultant_dashboard_demo.html     # Bản demo HTML độc lập (364 căn hold-out + side tab lọc)
│   ├── demo_chart.html                    # Bản mẫu HTML + Plotly.js
│   ├── mo_dashboard.bat                   # Script mở nhanh Streamlit trên Windows
│   └── Nangcao_dashboard/                 # Analytics / NLG & Decision Layer
│       ├── __init__.py
│       ├── smart_narrative.py             # Rule-based NLG Smart Narrative
│       ├── action_rules.py                # Quy tắc khuyến nghị Key Result
│       ├── decision_engine.py             # Chấm điểm đa tiêu chí theo ngân sách
│       └── overprice_engine.py            # Định giá mô hình & kiểm tra Overprice
├── 06_report/                             # Bản thảo các mục báo cáo & biểu đồ xuất A4
│   ├── generate_report_figures.py
│   ├── missing_sections_draft.md
│   └── figures/
├── archive/                               # Bản nháp cũ ngoài luồng (LLM imputation, draft preprocessing)
├── data/                                  # Dữ liệu xuyên suốt các giai đoạn
│   ├── raw/raw_listings.csv               # Dữ liệu thô (2.000 mẫu, 21 cột)
│   ├── processed/                         # data_clean_notImpute.csv, data_clean_imputed.csv, ...
│   ├── features/                          # Đặc trưng chọn lọc sau EDA
│   ├── splits/                            # Tập Train/Test cố định (80/20)
│   ├── external/                          # Dữ liệu GIS nguồn ngoài (OSM, DataSuds, OSRM)
│   └── handbook/                          # Từ điển dữ liệu & ghi chú bàn giao
├── docs/                                  # Tài liệu yêu cầu, bàn giao & tổng hợp
│   ├── architecture_and_patterns.md
│   ├── CODEX_HANDOFF.md
│   ├── Note_PTDL.docx
│   ├── bai05_and_project_requirements.md
│   ├── bai05_and_project_requirements.html
│   ├── literature_review_hcmc_house_price.md
│   ├── tong_hop_thu_nghiem_va_chon_mo_hinh.md
│   ├── project_requirements.md
│   ├── team_assignment.md
│   ├── course_notes.txt
│   └── templates/                         # Biểu mẫu nộp bài, slide & phân công
│       ├── Template_DS111.docx
│       ├── Slides.pptx
│       └── PhanCong_DS111.xlsx
├── slides/                                # Slide bài giảng môn DS111 (PDF)
└── assets/                                # Sơ đồ và hình ảnh minh họa
    ├── project_pipeline_diagram.png
    └── team_assignment_diagram.png
```

## Luồng dữ liệu & cách chạy nhanh

1. **Tiền xử lý bằng script:**
   ```powershell
   python 02_preprocessing/preprocessing.py
   ```
2. **Pipeline mô hình hóa chính thức (5 họ không MLP):**
   Notebook [04_modeling/kaggle_final/DS111_6_phases.ipynb](./04_modeling/kaggle_final/DS111_6_phases.ipynb) chạy trên `data/` cố định (quán quân: `LGBM_Tweedie` trên `FS4` với `Test MAE = 5,9448 tỷ`, `Test R² = 0,8857`, `Test R² log = 0,9189`).
3. **Chạy Dashboard Streamlit:**
   ```powershell
   python -m streamlit run 05_dashboard/app.py
   ```
   Hoặc bấm đúp file `05_dashboard/mo_dashboard.bat`.
4. **Tài liệu tham chiếu chính:**
   - Bàn giao & hiện trạng: [docs/CODEX_HANDOFF.md](./docs/CODEX_HANDOFF.md)
   - Tổng hợp thử nghiệm & chốt mô hình: [docs/tong_hop_thu_nghiem_va_chon_mo_hinh.md](./docs/tong_hop_thu_nghiem_va_chon_mo_hinh.md)
   - Kiến trúc & Code Patterns cho báo cáo: [docs/architecture_and_patterns.md](./docs/architecture_and_patterns.md)
   - Yêu cầu môn học: [docs/project_requirements.md](./docs/project_requirements.md)
   - Phân công nhóm 3 thành viên: [docs/team_assignment.md](./docs/team_assignment.md)
   - Quy chuẩn code & trực quan hóa: [.agents/rules/code_style.md](./.agents/rules/code_style.md)
