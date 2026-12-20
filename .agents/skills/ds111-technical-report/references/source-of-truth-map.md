# Bản đồ Nguồn Chân lý cho Báo cáo DS111

Khi viết hoặc rà soát bất kỳ phần nào của báo cáo, chỉ trích xuất số liệu và hành vi từ đúng tệp chuẩn dưới đây (tránh dùng các bản nháp v1 cũ đã lỗi thời).

| Phần báo cáo | Nguồn dữ liệu / Mã nguồn / Hình ảnh chuẩn | Lưu ý đối soát |
| :--- | :--- | :--- |
| **Khung mẫu & Quy chuẩn nộp** | `docs/templates/Template_DS111.docx`, `docs/project_requirements.md`, `docs/course_notes.txt` | Kiểm tra giới hạn 5–10 trang, cấm code trong bài chính, định dạng `[TLTK]` |
| **2.1 – 2.2 Thu thập dữ liệu** | `01_crawling/scrapling_crawler.py`, `data/raw/raw_listings.csv`, `02_preprocessing/01_data_quality_audit.ipynb` | Xác nhận tham số delay, retry HTTP, số dòng lỗi tải (128), ngày đăng |
| **2.3 Mô tả cột (Bảng 1)** | `data/raw/raw_listings.csv` | Phân biệt rõ `non-null` (1.872) và `nunique`; tổng nhóm biến phải bằng 21 |
| **3.2 Tiền xử lý & Điền khuyết** | `02_preprocessing/preprocessing.py`, `02_preprocessing/Impute_Iterative.py` | Chạy lại script để lấy số liệu khôi phục regex (847 giá trị), số cờ thiếu và trung vị |
| **3.3 – 4.1 – 4.2 EDA & Kiểm định** | `03_eda/EDA_beforeImpute.ipynb`, `data/processed/data_clean_notImpute.csv`, `03_eda/figures/` | **Không** lấy số liệu từ `eda_results_summary.md` cũ (vốn chạy trên `clean_listings.csv` 22 quận đã điền median) |
| **4.3 Chất lượng điền khuyết** | `03_eda/EDA_imputeQuality.ipynb`, `03_eda/figures/impute_quality/` | Đối chiếu trực tiếp trên `data_clean_notImpute.csv` vs `data_clean_imputed.csv` |
| **3.4 – 5.1 – 5.2 Mô hình hồi quy** | `04_modeling/kaggle_final/DS111_6_phases.ipynb`, `04_modeling/kaggle_final/README.md`, `04_modeling/kaggle_final/delivery/engine.py`, `predictor.py`, `model_registry.json`, `delivery/results/final_metrics.csv`, `comparison_20.csv`, `errors_segment.csv`, `errors_loai_bds.csv`, `input_quality.csv`, `curve.png`, `distribution.png`, `errors.png` | Pipeline chuẩn chính thức là **`kaggle_final`** (5 họ, loại bỏ `MLP`, `20` cấu hình, 24 quận + `IterativeImputer` fit trên Train, `1.818` mẫu = `1.454` Train + `364` Test, quán quân **`LGBM_Tweedie` trên `FS4`**: `Test MAE = 5,9448 tỷ`, `Test R² = 0,8857`, `Test R² log = 0,9189`). Thư mục `04_modeling/archive/v2_24q_iterative/` chỉ dùng đối chiếu lịch sử |
| **5.3 Dashboard & Hành động** | `05_dashboard/app.py`, `data_service.py`, `Nangcao_dashboard/*.py`, `05_dashboard/consultant_dashboard_demo.html` | Tab 1–2 dùng `data_clean_notImpute.csv` (1.839 mẫu); Tab 3 gọi gói **`04_modeling/kaggle_final/delivery/`** (định tuyến động 5 họ: `area → Simple`, `basic/five/extended/gps → Poly`, `full → LGBM_Tweedie`) |

