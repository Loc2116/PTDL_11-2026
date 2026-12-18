# Hướng Dẫn Bàn Giao `ModelRegistry` & Chuẩn Hóa Phần Việc Kiên (`TV3`)

Tài liệu này chốt phần kiến trúc kỹ thuật của **Võ Đình Kiên (TV3)** đối chiếu với [Bai05_Predictive_Analysis.pdf](../../slides/Bai05_Predictive_Analysis.pdf), [Note_PTDL.docx](../../../Note_PTDL.docx) và [PhanCong_DS111.xlsx](../../../PhanCong_DS111.xlsx) để bàn giao trực tiếp cho Dashboard (`05_dashboard/`) và Báo cáo `Template_DS111.docx`.

---

## Lựa chọn cho báo cáo và dashboard

Trên bộ FS3 gồm 67 biến, [XGBoost v2](../v2_24q_iterative/models/xgboost_fs3_67_spatialext.joblib) là **ứng viên triển khai chính**. [MLP Huber](../v3_mlp_regression/models/mlp_huber.pt) đại diện cho **Deep Learning** trong báo cáo. MLP MSE dùng để đối chứng tác động của hàm mất mát. Xem [bảng so sánh ở mục 7.1](../../docs/tong_hop_thu_nghiem_va_chon_mo_hinh.md).

Danh sách 7 mô hình bên dưới vẫn giữ nguyên. Dashboard hiện dùng `XGB_Tweedie15_FS4_Pruned` cho đầu vào giàu thông tin. Khi tích hợp ứng viên FS3, cần dùng đúng 67 biến và quy trình tiền xử lý v2.

## 1. Cấu trúc lưu trữ & Input động ([model_registry.py](../model_registry.py))

- **Tuân thủ slide `Bai05` (tr. 28–29):** Sau khi đã hoàn tất đánh giá ngoài mẫu `80/20` và `5-fold CV`, toàn bộ `7` mô hình đại diện được tái huấn luyện trên **`100%` dữ liệu sạch (`1.818` mẫu)** trong môi trường local hiện tại (`models/deploy/*.joblib`), tránh hoàn toàn lỗi lệch phiên bản `sklearn` khi trình chiếu Demo.
- **Tệp quản lý:** [deploy_registry.json](./deploy_registry.json) và `models/deploy/reference_stats.joblib` (chứa bảng trung vị theo `loai_bds` / `quan_huyen`, `BallTree` tra cứu GIS lân cận, và `SpatialWardEncoder` fit trên `1.818` mẫu).

### Danh sách `7` mô hình trong `Tiered Registry`

| Key trong Registry | Nhóm | Tập biến | Số biến | Thang mục tiêu | Vai trò khi định tuyến tự động |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `SimpleLinear_LogArea` | `Traditional` | `1_var_LogArea` | `1` | `log1p` | User chỉ nhập duy nhất `dien_tich_m2`. |
| `OLS_FS1_32` | `Traditional` | `FS1_32_CleanVIF` | `32` | `log1p` | Có biến cấu trúc, không chọn `quan_huyen`/GPS. |
| `Poly2_FS2_53` | `Traditional` | `FS2_53_WithQH` | `53` | `log1p` | Có `quan_huyen`, chưa có GPS/mô tả (`Polynomial deg=2, include_bias=False`). |
| `Poly2_FS4_Pruned` | `Traditional` | `FS4_Pruned_87` | `87` | `log1p` | Có GPS/mô tả khi user chọn nhánh Truyền thống (`prefer_family="traditional"`). |
| `LightGBM_FS3_65` | `BlackBox` | `FS3_65_SpatialExt` | `65` | `log1p` | Baseline Hộp đen khi có `quan_huyen` (`prefer_family="blackbox"`). |
| `LightGBM_FS4_Pruned` | `BlackBox` | `FS4_Pruned_87` | `87` | `log1p` | Hộp đen `log1p` nâng cấp `87` biến (`22/23` biến sau ablation). |
| `XGB_Tweedie15_FS4_Pruned` | `BlackBox` | `FS4_Pruned_87` | `87` | `raw (tỷ)` | **Mặc định tầng cao nhất** khi có GPS hoặc mô tả/địa chỉ (`Test R²(log)=0.9207`, `MAE=5.71` tỷ). |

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
