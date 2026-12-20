# Hướng Dẫn Bàn Giao `ModelRegistry` & Chuẩn Hóa Phần Việc Kiên (`TV3`)

Tài liệu này ghi nhận kiến trúc `ModelRegistry` cục bộ của **Võ Đình Kiên (TV3)** đối chiếu với [Bai05_Predictive_Analysis.pdf](../../slides/Bai05_Predictive_Analysis.pdf), [Note_PTDL.docx](../../docs/Note_PTDL.docx) và [PhanCong_DS111.xlsx](../../docs/templates/PhanCong_DS111.xlsx).

> **Lưu ý cập nhật cấu hình mô hình:** Tuyến thực nghiệm chính thức tại [kaggle_final/DS111_6_phases.ipynb](../kaggle_final/DS111_6_phases.ipynb) đã **loại bỏ `MLP`**, chuẩn hóa thành **5 họ mô hình (`Simple`, `OLS`, `Poly`, `XGBoost`, `LightGBM` — kèm biến thể `Tweedie p=1.5`)** và **đã chạy hoàn tất trên Kaggle** tại [../kaggle_final/README.md](../kaggle_final/README.md) (quán quân toàn cục là **`LGBM_Tweedie` trên `FS4`**: `OOF MAE = 7.8756` tỷ, `Test MAE = 5.9448` tỷ, `Test R² = 0.8857`, `Test R² log = 0.9189`; gói deploy mới nằm tại [../kaggle_final/delivery/](../kaggle_final/delivery/)). Các file `model_registry.py` và `deploy_registry.json` cũ đã được chuyển vào `../archive/legacy_local/` (chỉ giữ để đối chiếu lịch sử; bộ `models/deploy/*.joblib` cũ đã được dọn bỏ để tránh nhầm với gói `delivery/` chốt 5 mô hình).

---

## Kiến trúc hiện tại & Mốc lịch sử đối chiếu

- **Tuyến chính thức mới (đã có kết quả Kaggle):** `5` họ không `MLP` (`LGBM_Tweedie`, `OLS`, `XGB`, `Poly`, `Simple`), đóng gói tại [../kaggle_final/delivery/](../kaggle_final/delivery/) với bộ API [engine.py](../kaggle_final/delivery/engine.py) và [predictor.py](../kaggle_final/delivery/predictor.py).
- **`[Lịch sử]` V2/V3/Ablation trước đây:** Các kết quả cũ (`v2_24q_iterative`, `v3_mlp_regression` với `MLP Huber/MSE`, `XGB_Tweedie15_FS4_Pruned` đạt `5.71 tỷ` vòng ablation) đã được chuyển vào [../archive/](../archive/) để tham khảo lịch sử thực nghiệm; xem thêm [tong_hop_thu_nghiem_va_chon_mo_hinh.md](../../docs/tong_hop_thu_nghiem_va_chon_mo_hinh.md).

## 1. Cấu trúc lưu trữ & Input động `[Lịch sử legacy_local]` ([model_registry.py](../archive/legacy_local/model_registry.py))

- **Tuân thủ slide `Bai05` (tr. 28–29):** Sau khi đánh giá ngoài mẫu `80/20` và `5-fold CV`, các mô hình đại diện được tái huấn luyện trên **`100%` dữ liệu sạch (`1.818` mẫu)**. Ở bản chính thức hiện hành (`kaggle_final`), `5` tệp `.joblib` chốt nằm trong [../kaggle_final/delivery/](../kaggle_final/delivery/).
- **Tệp tham chiếu cũ:** [deploy_registry.json](../archive/legacy_local/results/deploy_registry.json) (đã chuyển vào lưu trữ).

### Danh sách `7` mô hình trong `Tiered Registry` cục bộ hiện hữu

| Key trong Registry | Nhóm | Tập biến | Số biến | Thang mục tiêu | Vai trò khi định tuyến tự động |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `SimpleLinear_LogArea` | `Traditional` | `1_var_LogArea` | `1` | `log1p` | User chỉ nhập duy nhất `dien_tich_m2`. |
| `OLS_FS1_32` | `Traditional` | `FS1_32_CleanVIF` | `32` | `log1p` | Có biến cấu trúc, không chọn `quan_huyen`/GPS. |
| `Poly2_FS2_53` | `Traditional` | `FS2_53_WithQH` | `53` | `log1p` | Có `quan_huyen`, chưa có GPS/mô tả (`Polynomial deg=2, include_bias=False`). |
| `Poly2_FS4_Pruned` | `Traditional` | `FS4_Pruned_87` | `87` | `log1p` | Có GPS/mô tả khi user chọn nhánh Truyền thống (`prefer_family="traditional"`). |
| `LightGBM_FS3_65` | `BlackBox` | `FS3_65_SpatialExt` | `65` | `log1p` | Baseline ML phi tuyến khi có `quan_huyen` (`prefer_family="blackbox"`). |
| `LightGBM_FS4_Pruned` | `BlackBox` | `FS4_Pruned_87` | `87` | `log1p` | ML phi tuyến `log1p` nâng cấp `87` biến (`22/23` biến sau ablation). |
| `XGB_Tweedie15_FS4_Pruned` | `BlackBox` | `FS4_Pruned_87` | `87` | `raw (tỷ)` | **Mặc định tầng cao nhất** trên bộ deploy cục bộ hiện có (mốc `[Lịch sử ablation]`: `Test R²(log)=0.9207`, `MAE=5.71` tỷ). |

---

## 2. Cách gọi từ Dashboard `05_dashboard/` (`predict_dynamic` & `compare_models`)

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_modeling"))
from model_registry import ModelRegistry

reg = ModelRegistry.load()

# Tự động định tuyến theo số biến người dùng nhập:
res = reg.predict_dynamic({
    "dien_tich_m2": 321.6,
    "quan_huyen": "Thành phố Thủ Đức",
    "loai_bds": "Biệt thự liền kề",
    "Latitude": 10.7712,
    "Longitude": 106.7255,
    "Tiêu đề": "Biệt thự Sala Thủ Thiêm 1 hầm",
})
# -> res["predicted_price_ty"], res["model_used"], res["imputed_fields"]

# So sánh cùng lúc cả 7 mô hình (Truyền thống vs Hộp đen):
df_cmp = reg.compare_models({"dien_tich_m2": 80.0, "quan_huyen": "Quận 7"})
```

---

## 3. Tóm tắt ý chính trả lời vấn đáp & viết mục Phương pháp (`Template_DS111.docx`)

1. **Code Pattern (note `13/11`):** Tách module độc lập (`feature_selector.py`, `tail_features.py`, `model_registry.py`); áp dụng **`Pipeline` + `ColumnTransformer`** (`StandardScaler -> PolynomialFeatures(degree=2, include_bias=False) -> Ridge`) và **Registry + Tiered Router Pattern** cho phép mở rộng/thay thế mô hình mà không sửa code giao diện Dashboard.
2. **Thang đo đánh giá (`Bai05` & note `20/11`):**
   - `MSE` lấy **đường hồi quy** làm chuẩn để đo trung bình bình phương sai số; `R² = 1 - MSE(hồi quy) / MSE(trung bình ȳ)` lấy **đường trung bình** làm chuẩn để đo tỷ lệ phương sai được giải thích.
   - Bổ sung `RMSE`, `MAE` và `MedAPE` theo phân khúc khi quy đổi ngược `expm1` vì một số bất động sản ngoại lai `> 100` tỷ làm `MAE` tăng dù `2/3` thị trường đại trà (`<= 20` tỷ) chỉ sai lệch trung vị `~15–16%`.
3. **Chẩn đoán bằng `Distribution Plot`:** Trên nền `FS3_65`, đồ thị KDE cho thấy `y_pred` khớp rất sát phân phối `log1p(gia_ty)`, nhưng trên thang tỷ VNĐ vẫn có xu hướng co thấp nhẹ ở đuôi phải `> 100` tỷ — đã khắc phục phần lớn bằng cụm không gian `In-District Spatial KMeans + KNN` và hàm mục tiêu `XGBoost Tweedie (p=1.5)`.
