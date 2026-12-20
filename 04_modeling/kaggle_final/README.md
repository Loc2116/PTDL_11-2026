# DS111 · Kết Quả Chính Thức 5 Họ Mô Hình (`kaggle_final`)

> **Nguồn chạy Kaggle:** Kernel [`kienvo134/v4-final-cho-ds111`](https://www.kaggle.com/code/kienvo134/v4-final-cho-ds111?scriptVersionId=384687677) chạy trực tiếp mã mới từ [DS111_6_phases.ipynb](DS111_6_phases.ipynb) (đã loại bỏ hoàn toàn `MLP`, cho 5 họ: `Simple`, `OLS`, `Poly`, `XGBoost`, `LightGBM` kèm biến thể `log1p` & `Tweedie p=1.5` thi đấu sòng phẳng).
> **Bản lưu trữ đối chiếu cũ (V4 còn MLP):** [../archive/v4_with_mlp/](../archive/v4_with_mlp/).

**`LightGBM (LGBM_Tweedie)` trên `FS4` đứng đầu cả theo MAE ngoài fold (OOF) lẫn MAE Hold-out Test (`Test MAE = 5.9448` tỷ, `Test R² = 0.8857`, `Test R² log = 0.9189`).** Trong nhóm truyền thống, `OLS FS4` dẫn đầu theo OOF MAE (`8.0001` tỷ); trong nhóm Tree Ensemble, đại diện `XGBoost` là `XGB FS4` (`OOF MAE = 8.0338` tỷ, `Test MAE = 6.2785` tỷ) và đại diện `LightGBM` là `LGBM_Tweedie FS4`.

---

## 1. Kiểm tra dữ liệu đầu vào

Từ `1.839` tin, [21 tin bị loại](delivery/results/excluded_21.csv), còn `1.818` tin thuộc `24` quận/huyện. [Danh sách chia cố định](delivery/results/split_lock.csv) gồm `1.454` tin Train và `364` tin Test (`seed 42`); Test thiếu Huyện Củ Chi (toàn bộ `5` mẫu nằm trong Train). Bốn tệp đầu vào trong `data/` khớp từng byte với dữ liệu chuẩn.

---

## 2. So sánh `5` họ mô hình (Chọn theo OOF MAE từ `5-fold CV`)

Mỗi họ chọn cấu hình (`FS1–FS4` và biến thể mục tiêu `log1p` vs `Tweedie p=1.5`) có **MAE gộp ngoài fold (OOF)** thấp nhất trên `1.454` mẫu Train (`CV5`), sau đó đối chiếu trên `364` mẫu Hold-out Test trước refit. MAE và MedAE tính bằng tỷ đồng; R² tính trên giá gốc.

| Họ mô hình | Khóa | Bộ biến | `OOF MAE` | `Test MAE` | `Test MedAE` | `Test RMSE` | `Test R²` | `Test R² log` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LightGBM** (`Tweedie p=1.5`) | `LGBM_Tweedie` | `FS4` | **7.8756** | **5.9448** | **1.9159** | **13.1675** | **0.8857** | **0.9189** |
| **Multiple Linear Regression** | `OLS` | `FS4` | 8.0001 | 7.6503 | 2.2187 | 19.7204 | 0.7437 | 0.8991 |
| **XGBoost** (`log1p`) | `XGB` | `FS4` | 8.0338 | 6.2785 | 1.9978 | 14.4654 | 0.8621 | 0.9162 |
| **Polynomial Ridge** (`deg=3`) | `Poly` | `FS3` | 8.3980 | 8.1886 | 2.3146 | 20.3244 | 0.7278 | 0.8884 |
| **Simple Linear Regression** | `Simple` | `FS1` | 14.3343 | 13.6472 | 4.8714 | 32.9009 | 0.2867 | 0.6206 |

Tài liệu chi tiết: [20 cấu hình](delivery/results/comparison_20.csv) · [Bảng chỉ số đầy đủ `OOF`](delivery/results/metrics_oof.csv) · [Bảng chỉ số đầy đủ `Test`](delivery/results/metrics_test.csv) · [5 mô hình thắng từng họ](delivery/results/final_metrics.csv) · [Đường cong bậc `1–4`](delivery/results/curve.png) · [Sai số từng tin](delivery/results/sample_errors.csv).

- **Chọn bậc đa thức:** Bậc `3` đạt `MSE log CV` thấp nhất trên `FS2`. Hồi quy đơn (`Simple`) chỉ dùng `dien_tich_m2` nên `FS1–FS4` cho kết quả trùng nhau.
- **Đối chứng điền khuyết (`FS3` cố định):** Với `LGBM`, MAE Test khi giữ `NaN`, điền `Median`, và `Iterative` lần lượt là `7.1085`, `7.3284`, `7.1538`; với `XGB` lần lượt là `6.8939`, `7.1223`, `7.0128`. Không có cặp nào trong `12` [kiểm định trên Test](delivery/results/paired_test.csv) đạt ý nghĩa thống kê `5%` sau hiệu chỉnh Holm.

---

## 3. Cải tiến `FS4` & Thi đấu `log1p` vs `Tweedie (p=1.5)`

Từ `67` biến `FS3`, bổ sung [23 biến thuộc 6 nhóm](delivery/groups.json), loại `4` biến `['hdt_missing', 'dtsd_missing', 'log_dtsd_m2', 'log_floor_area_ratio']` theo tiêu chí ablation `XGB_Tweedie` (còn `86` biến cho `FS4` / `90` cột tính cả các nhánh kiểm tra). Bảng đối chiếu trực tiếp `4` biến thể Tree Ensemble trên `FS3` và `FS4` ([tail_cv.csv](delivery/results/tail_cv.csv), [tail_test.csv](delivery/results/tail_test.csv)):

| Nhánh | `OOF MAE (FS3)` | `OOF MAE (FS4)` | `Test MAE (FS3)` | `Test MAE (FS4)` | `Test R² (FS4)` | `Test MAE >100 tỷ (FS4)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LGBM` (`log1p`) | 8.6227 | 8.0608 | 7.1538 | 6.2168 | 0.8543 | 52.7534 |
| **`LGBM_Tweedie`** (`p=1.5`) | 8.4072 | **7.8756** | 7.0659 | **5.9448** | **0.8857** | 46.7050 |
| **`XGB`** (`log1p`) | 8.4759 | **8.0338** | 7.0128 | 6.2785 | 0.8621 | 50.9086 |
| `XGB_Tweedie` (`p=1.5`) | 8.4478 | 8.2488 | 6.9678 | 5.9667 | 0.8819 | **45.0976** |

- Trong họ `LightGBM`, `LGBM_Tweedie FS4` thắng ở **cả OOF lẫn Test** (`OOF MAE = 7.8756 < 8.0608`, `Test MAE = 5.9448 < 6.2168`, `Test R² = 0.8857`, `Test MAE(>100 tỷ) = 46.705` tỷ).
- Trong họ `XGBoost`, tiêu chí chọn theo `OOF MAE` chọn `XGB FS4` (`8.0338 < 8.2488`), dù trên tập Test đơn lẻ `XGB_Tweedie FS4` đạt `Test MAE = 5.9667` và `Test MAE(>100 tỷ) = 45.0976` tỷ.

---

## 4. Đóng gói & Định tuyến Input động (`1.818` mẫu refit)

- [model_registry.json](delivery/model_registry.json) ghi nhận quá trình refit `100%` trên `1.818` tin (`2026-12-18T17:59:45Z`). Gói [delivery/](delivery/) chứa `5` tệp mô hình (`Simple.joblib`, `OLS.joblib`, `Poly.joblib`, `XGB.joblib`, `LGBM_Tweedie.joblib`), `preprocessing.joblib`, `engine.py`, `predictor.py`, `app.py`.
- Định tuyến tự động theo lượng thông tin người dùng nhập (dựa trên `MAE OOF` ở [selection.json](delivery/results/selection.json)):
  - `area`: `Simple` (`Test MAE = 13.6472`, độ phủ `89.84%`)
  - `basic`, `five`, `extended`, `gps`: `Poly` (ví dụ `basic`: `Test MAE = 8.6006`, độ phủ `89.01%`; `gps`: `Test MAE = 7.9403`, độ phủ `87.09%`, chi tiết trong [input_quality.csv](delivery/results/input_quality.csv))
  - `full`: **`LGBM_Tweedie`** (`Test MAE = 5.9448`, `Test MedAE = 1.9159`, độ phủ `88.19%`)

---

## 5. Kiểm chứng & Tái lập

- **Kiểm thử Streamlit:** [`PASS`](delivery/results/streamlit_check.txt). Biểu đồ: [curve.png](delivery/results/curve.png), [distribution.png](delivery/results/distribution.png), [errors.png](delivery/results/errors.png).
- **Tính toàn vẹn kết quả:** [evaluation_hashes.json](delivery/results/evaluation_hashes.json) lưu đủ `32` mã SHA-256 của các tệp kết quả; log thực thi lưu tại [kaggle_run.log](delivery/results/kaggle_run.log).
- **Giới hạn:** Giá tin đăng có thể khác giá giao dịch; `Test` đã được tham chiếu qua nhiều vòng phát triển; khoảng tin cậy `90%` ước lượng theo phân vị sai số `log` ngoài fold; các chỉ số `Test` là điểm đánh giá trước bước refit `1.818` mẫu.
