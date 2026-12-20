# PTDL_11-2026 — Đồ án DS111 (Phân tích dữ liệu bất động sản TP.HCM)

Kho lưu trữ mã nguồn, dữ liệu và tài liệu thực hiện đồ án môn **DS111 - Phân tích dữ liệu**.

## Cấu trúc thư mục

```text
PTDL_11-2026/
├── .agents/rules/                         # Quy chuẩn Python, EDA và biểu đồ
│   ├── code_style.md
│   ├── data-visualization.md
│   └── python-style.md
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
│   └── model_data_prepare/                # Tách Train/Test & đặc trưng không gian
│       ├── __init__.py
│       ├── spatial_features.py
│       └── split_and_preprocess.py
├── 03_eda/                                # Bước 3: Thăm dò dữ liệu & ANOVA
│   ├── EDA_beforeImpute.ipynb
│   ├── EDA_imputeQuality.ipynb
│   ├── eda_feature_selection.ipynb
│   ├── eda_results_summary.md
│   └── figures/
├── 04_modeling/                           # Bước 4: Huấn luyện, ablation & Registry
│   ├── __init__.py
│   ├── feature_selector.py
│   ├── tail_features.py                   # SpatialWardEncoder (Custom Transformer)
│   ├── modeling_benchmark.ipynb
│   ├── feature_ablation_23.ipynb
│   ├── tail_improvement.ipynb
│   ├── models/                            # Mô hình .joblib đã huấn luyện (v1)
│   ├── results/                           # benchmark_metrics.csv & model_registry.json
│   ├── figures/
│   └── v2_24q_iterative/                  # Benchmark v2 (24 quận + IterativeImputer)
│       ├── __init__.py
│       ├── prepare_splits_v2.py
│       ├── run_benchmark_v2.py
│       ├── compare_v1_v2.py
│       ├── models/
│       ├── results/
│       └── figures/
├── 05_dashboard/                          # Bước 5: Dashboard tương tác (3 tầng)
│   ├── __init__.py
│   ├── app.py                             # Presentation Layer (Streamlit + Plotly)
│   ├── data_service.py                    # Data Layer (nạp & tổng hợp phân khúc)
│   ├── demo_chart.html                    # Bản mẫu HTML + Plotly.js
│   ├── mo_dashboard.bat                   # Script mở nhanh Streamlit trên Windows
│   └── Nangcao_dashboard/                 # Analytics / NLG & Decision Layer
│       ├── __init__.py
│       ├── smart_narrative.py             # Rule-based NLG Smart Narrative
│       ├── action_rules.py                # Quy tắc khuyến nghị Key Result
│       ├── decision_engine.py             # Chấm điểm đa tiêu chí theo ngân sách
│       └── overprice_engine.py            # Định giá mô hình & kiểm tra Overprice
├── data/                                  # Dữ liệu xuyên suốt các giai đoạn
│   ├── raw/raw_listings.csv               # Dữ liệu thô (2.000 mẫu, 21 cột)
│   ├── processed/                         # data_clean_notImpute.csv, data_clean_imputed.csv, ...
│   ├── splits/                            # train/test tách riêng chống rò rỉ
│   ├── features/                          # Đặc trưng chọn lọc sau EDA
│   ├── external/                          # Dữ liệu OSM, OSRM, cao độ, ngập lụt
│   └── handbook/                          # Từ điển dữ liệu & ghi chú bàn giao
├── docs/                                  # Tài liệu yêu cầu, kiến trúc & mẫu nộp
│   ├── architecture_and_patterns.md       # Tổng hợp Code Patterns để viết báo cáo
│   ├── project_requirements.md
│   ├── team_assignment.md
│   ├── course_notes.txt
│   └── templates/
├── slides/                                # Slide bài giảng môn DS111 (PDF)
└── assets/                                # Sơ đồ minh họa pipeline & phân công
```

## Luồng dữ liệu & cách chạy nhanh

1. **Tiền xử lý bằng script:**
   ```powershell
   python 02_preprocessing/preprocessing.py
   ```
2. **Chạy benchmark mô hình v2 (24 quận + IterativeImputer):**
   ```powershell
   python 04_modeling/v2_24q_iterative/run_benchmark_v2.py
   ```
3. **Chạy Dashboard Streamlit:**
   ```powershell
   python -m streamlit run 05_dashboard/app.py
   ```
   Hoặc bấm đúp file `05_dashboard/mo_dashboard.bat`.
4. **Tài liệu tham chiếu chính:**
   - Kiến trúc & Code Patterns cho báo cáo: [docs/architecture_and_patterns.md](./docs/architecture_and_patterns.md)
   - Yêu cầu môn học: [docs/project_requirements.md](./docs/project_requirements.md)
   - Phân công nhóm 3 thành viên: [docs/team_assignment.md](./docs/team_assignment.md)
   - Quy chuẩn code & trực quan hóa: [.agents/rules/code_style.md](./.agents/rules/code_style.md)
