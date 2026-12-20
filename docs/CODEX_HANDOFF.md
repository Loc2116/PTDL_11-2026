# Codex Handoff Handbook — Dự Án DS111 (`PTDL_11-2026`)

Tài liệu bàn giao nhanh để **Codex** tiếp nhận ngữ cảnh, quy chuẩn, hiện trạng mã nguồn và các đầu việc còn lại của đồ án **DS111 - Phân tích dữ liệu** (hạn nộp: `22/12/2026`).

---

## 1. Quy chuẩn & Ràng buộc bắt buộc

- **Chỉ dẫn dự án:** [AGENTS.md](../../AGENTS.md)
- **Code Python & Notebook:** [.agents/rules/python-style.md](../.agents/rules/python-style.md) (`PEP 8`, tối đa `79` ký tự/dòng code, `72` ký tự/dòng comment/docstring, `3` nhóm import) và [code_style.md](../.agents/rules/code_style.md) (`include_bias=False` cho `PolynomialFeatures`, đầu vào 2D cho scaler/encoder).
- **Trực quan hóa:** [.agents/rules/data-visualization.md](../.agents/rules/data-visualization.md) (ưu tiên `df.plot()` / `s.plot()` từ DataFrame/Series, không dùng `plotly`).
- **Tài liệu Word (`.docx`):** Luôn dùng dấu gạch ngang chuẩn `-` (ASCII), không dùng `–` hoặc `—`.
- **Bảo toàn dữ liệu gốc:** Không sửa `data/raw/`, `data/processed/`, `data/splits/`.

---

## 2. Hiện trạng các phân hệ (Đã hoàn tất)

| Phân hệ | Tệp chính | Kết quả / Trạng thái |
| :--- | :--- | :--- |
| **01_crawling** | [scrapling_crawler.py](../01_crawling/scrapling_crawler.py) | `2.000` tin cào gốc x `21` cột ([raw_listings.csv](../data/raw/raw_listings.csv)). |
| **02_preprocessing** | [preprocessing.py](../02_preprocessing/preprocessing.py), [spatial_features.py](../02_preprocessing/model_data_prepare/spatial_features.py), [split_and_preprocess.py](../02_preprocessing/model_data_prepare/split_and_preprocess.py) | `1.818` dòng sạch x `75` cột ([clean_listings_spatial.csv](../data/processed/clean_listings_spatial.csv)), chia `80/20` (`1.454` Train / `364` Test) trong `data/splits/`. |
| **03_eda** | [EDA_beforeImpute.ipynb](../03_eda/EDA_beforeImpute.ipynb), [eda_stats.py](../03_eda/eda_stats.py), [eda_plots.py](../03_eda/eda_plots.py), [EDA_imputeQuality.ipynb](../03_eda/EDA_imputeQuality.ipynb) | Bản EDA chính trên `data_clean_notImpute.csv` (`24` quận, chưa điền ML); đã tách module thống kê & vẽ hình, bỏ `eda_feature_selection.ipynb` cũ (`22` quận). |
| **04_modeling (TV3 - Kiên)** | [DS111_6_phases.ipynb](../04_modeling/kaggle_final/DS111_6_phases.ipynb), [delivery/report.md](../04_modeling/kaggle_final/delivery/results/report.md), [predictor.py](../04_modeling/kaggle_final/delivery/predictor.py), [feature_selector.py](../04_modeling/feature_selector.py), [tail_features.py](../04_modeling/tail_features.py) | Đã chạy hoàn tất trên Kaggle bản **5 họ mới (`Simple`, `OLS`, `Poly`, `XGB`, `LGBM_Tweedie` — đã bỏ hoàn toàn `MLP`)**, refit `5` mô hình trên `1.818` mẫu tại [kaggle_final/delivery/](../04_modeling/kaggle_final/delivery/) và đồng bộ bộ biểu đồ [04_modeling/figures/](../04_modeling/figures/). Các thực nghiệm cũ (`v1`, `v2`, `v3 MLP`, `v4 có MLP`, `legacy_local`) nằm trong [04_modeling/archive/](../04_modeling/archive). |
| **05_dashboard** | [app.py](../05_dashboard/app.py), [delivery/app.py](../04_modeling/kaggle_final/delivery/app.py), [smart_narrative.py](../05_dashboard/Nangcao_dashboard/smart_narrative.py) | Đã có Dashboard Streamlit phân tầng địa lý đọc `data_clean_notImpute.csv` (`05_dashboard/app.py`), và app dự đoán động `delivery/app.py` (đã test `PASS` trên Kaggle) gắn `5` họ mới. |

### Số liệu chính thức mới nhất từ Kaggle (`5` họ mới, không `MLP`)
Nguồn: [delivery/results/final_metrics.csv](../04_modeling/kaggle_final/delivery/results/final_metrics.csv), [selection.json](../04_modeling/kaggle_final/delivery/results/selection.json), [kaggle_final/README.md](../04_modeling/kaggle_final/README.md) (`1.454` Train `CV5` / `364` Hold-out Test, chọn cấu hình mỗi họ theo `OOF MAE` nhỏ nhất):
- **`LightGBM` (`LGBM_Tweedie`, `FS4`) — Quán quân toàn cục (`primary`):** `OOF MAE = 7.8756` tỷ (`R² log = 0.9104`), **`Test MAE = 5.9448` tỷ**, `Test MedAE = 1.9159` tỷ, `Test RMSE = 13.1675` tỷ, **`Test R² = 0.8857`**, **`Test R² log = 0.9189`**.
- **`Multiple Linear Regression` (`OLS`, `FS4`) — Quán quân Truyền thống (`traditional`):** `OOF MAE = 8.0001` tỷ (`R² log = 0.9034`), `Test MAE = 7.6503` tỷ, `Test MedAE = 2.2187` tỷ, `Test R² = 0.7437`, `Test R² log = 0.8991`.
- **`XGBoost` (`XGB`, `FS4`) — Đại diện họ XGBoost:** `OOF MAE = 8.0338` tỷ (`R² log = 0.9074`), `Test MAE = 6.2785` tỷ, `Test MedAE = 1.9978` tỷ, `Test R² = 0.8621`, `Test R² log = 0.9162` *(ghi chú: `XGB_Tweedie FS4` đạt `Test MAE = 5.9667` tỷ nhưng `OOF MAE = 8.2488` cao hơn `XGB FS4` nên không được chọn đại diện họ)*.
- **`Polynomial Ridge` (`Poly`, `FS3`, bậc 3):** `OOF MAE = 8.3980` tỷ, `Test MAE = 8.1886` tỷ, `Test MedAE = 2.3146` tỷ, `Test R² = 0.7278`, `Test R² log = 0.8884`.
- **`Simple Linear Regression` (`Simple`, `FS1`):** `OOF MAE = 14.3343` tỷ, `Test MAE = 13.6472` tỷ, `Test MedAE = 4.8714` tỷ, `Test R² = 0.2867`, `Test R² log = 0.6206`.
- **`[Lịch sử đối chiếu — V1/Ablation/V4 cũ]`:** Bản `v4` cũ có `MLP` tại [archive/v4_with_mlp/](../04_modeling/archive/v4_with_mlp) và mốc `XGB_Tweedie15 FS4_Pruned` `5.71 tỷ` thuộc vòng ablation cũ ([ablation_23_summary.md](../04_modeling/results/ablation_23_summary.md)).

---

## 3. Đầu việc còn lại cần Codex tiếp tục (`-> 22/12/2026`)

1. **Tích hợp Dashboard (`05_dashboard/`):** Đối chiếu/tích hợp dự đoán động từ [kaggle_final/delivery/predictor.py](../04_modeling/kaggle_final/delivery/predictor.py) (`LGBM_Tweedie`, `XGB`, `OLS`, `Poly`, `Simple`) vào [05_dashboard/app.py](../05_dashboard/app.py) nếu cần chạy chung một giao diện duy nhất khi Demo.
2. **Báo cáo & Slide (`docs/templates/`):**
   - Hoàn thiện [Template_DS111.docx](./templates/Template_DS111.docx): tổng `3` phần chính (`Giới thiệu`, `Nội dung`, `Kết luận`) dài **`5 - 10` trang**, dùng số liệu chính thức của `5` họ mới trong `kaggle_final/delivery/`, không dán code vào nội dung chính, chuẩn `[TLTK]`, đủ phần phân công ([PhanCong_DS111.xlsx](./templates/PhanCong_DS111.xlsx)).
   - Hoàn thiện [Slides.pptx](./templates/Slides.pptx) và kiểm tra chạy demo offline trên `1` laptop (IDE Light mode).

---

## 4. Lệnh kiểm tra nhanh cho Codex

```powershell
# Kiểm tra bộ API suy luận & định tuyến 5 mô hình chốt (cần môi trường khớp delivery/requirements.txt)
Set-Location "d:\Workspace\DS111 Phân tích dữ liệu\PTDL_11-2026\04_modeling\kaggle_final\delivery"
python -c "from predictor import Registry; print(Registry().load().info['models'])"
```
```

Tài liệu đối chiếu quy trình môn học đầy đủ: [bai05_and_project_requirements.md](./bai05_and_project_requirements.md) và [project_requirements.md](./project_requirements.md).
