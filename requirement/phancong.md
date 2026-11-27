# Phân Công Nhiệm Vụ Đồ Án DS111 — Nhóm 3 Thành Viên

Tài liệu phân công công việc chi tiết cho nhóm **3 thành viên**, bám sát quy định của [Template_DS111.docx](file:///C:/Users/ADMIN/Downloads/PTDL/Template_DS111.docx), [YeuCauMon.md](file:///C:/Users/ADMIN/Downloads/PTDL/YeuCauMon.md), [Note_PTDL.txt](file:///C:/Users/ADMIN/Downloads/PTDL/Note_PTDL.txt) và chuẩn code tại [code_style.md](file:///C:/Users/ADMIN/Downloads/PTDL/code_style.md).

---

## 1. Sơ đồ Pipeline & Phối hợp 3 Thành viên

![Pipeline phân công nhóm 3 người](Ảnh/phancong_3nguoi.png)

```mermaid
flowchart LR
    subgraph TV1["Thành viên 1: Data, Tiền xử lý & Dashboard"]
        T1A["src/preprocessing.py<br/>(Làm sạch, Missing, Outlier, Encoding)"]
        T1B["dashboard/app.py<br/>(Goal - Metric - KR + Demo dự đoán)"]
    end

    subgraph TV2["Thành viên 2: EDA, Trực quan & Thống kê"]
        T2A["src/eda_stats.py + 01_EDA_ANOVA.ipynb<br/>(Phân loại biến, df con -> Plot)"]
        T2B["Series.corr + ANOVA<br/>(F-test, p-value, Chọn đặc trưng)"]
    end

    subgraph TV3["Thành viên 3: Mô hình Hồi quy & Tổng hợp"]
        T3A["src/modeling.py + model_registry.py<br/>(Linear/Poly + Hộp đen, CV, Dist Plot)"]
        T3B["02_Regression_Eval.ipynb + Báo cáo/Slide<br/>(Template 5-10 trang, Lưu model, Input động)"]
    end

    T1A -->|"df_clean"| T2A
    T1A -->|"df_clean"| T3A
    T2B -->|"Đặc trưng chọn lọc"| T3A
    T3A -->|"Model đã lưu"| T1B
    T2B --> T3B
    T1B --> T3B
```

---

## 2. Bảng Phân Công Chi Tiết (Dùng cho *Phụ lục phân công nhiệm vụ*)

| Thành viên | Nhiệm vụ Code & Kỹ thuật | Nhiệm vụ Báo cáo ([Template_DS111.docx](file:///C:/Users/ADMIN/Downloads/PTDL/Template_DS111.docx)) | Câu hỏi trọng tâm cần nắm khi bảo vệ |
| :--- | :--- | :--- | :--- |
| **Thành viên 1**<br>*(Data, Tiền xử lý & Dashboard)* | • Kiểm kê [data_bds_scrapling_raw.csv](file:///C:/Users/ADMIN/Downloads/PTDL/Data/data_bds_scrapling_raw.csv) (2.000 dòng, 21 cột) & [Scrapling](file:///C:/Users/ADMIN/Downloads/PTDL/Scrapling).<br/>• Viết `src/preprocessing.py`: chuẩn hóa giá/diện tích, xử lý missing, outlier, **Encoding** → xuất `df_clean`.<br/>• Xây dựng `dashboard/app.py` (Streamlit theo **Goal + Metric + Key Result**, nhúng form dự đoán). | • Viết mục **GIỚI THIỆU** (2 đoạn, ~10 dòng, cam kết minh bạch nguồn dữ liệu/repo mẫu).<br/>• Viết mục **MÔ TẢ BỘ DỮ LỆU** (Bảng 1 mô tả 21 cột + quy trình thu thập). | • Tỷ lệ missing từng cột, lý do giữ/bỏ.<br/>• **Dùng phương pháp Encoding nào và ở cột nào?**<br/>• Động cơ & hành động đề xuất của Dashboard là gì? |
| **Thành viên 2**<br>*(EDA, Trực quan & Kiểm định)* | • Viết `src/eda_stats.py` + `notebooks/01_EDA_ANOVA.ipynb`.<br/>• Phân loại biến (**định lượng rời rạc/liên tục, định tính/thứ tự**), **tạo `df` con** từ dataset gốc rồi mới vẽ `plot`.<br/>• Tính tương quan tường minh `Series.corr(method='pearson'\|'spearman'\|'kendall')` + `p-value`.<br/>• Chạy **ANOVA** ($F = \text{MSB}/\text{MSW}$, `p-value`) theo nhóm (`Quận`, `Loại đường`, `Pháp lý`...). | • Viết phần **KẾT QUẢ PHÂN TÍCH (EDA & Thống kê)**: giải thích biểu đồ đơn biến/đa biến, bảng tương quan & kết quả ANOVA.<br/>• Chỉ ra nhóm/biến nào có giá trị cao nhất cho mô hình. | • Vì sao biến này dùng Boxplot/Violin mà không dùng Bar chart?<br/>• Khi nào dùng Pearson vs Spearman vs Kendall?<br/>• Công thức $F$ trong ANOVA và cách kết luận từ `p-value < 0.05`. |
| **Thành viên 3**<br>*(Mô hình Hồi quy & Tổng hợp)* | • Viết `src/modeling.py` + `src/model_registry.py` + `notebooks/02_Regression_Eval.ipynb`.<br/>• Chạy **Simple/Multivariable/Polynomial Regression** (`Pipeline`, `include_bias=False`) + 1 mô hình hộp đen (XGBoost/RF) để *double check*.<br/>• Chạy **Cross-Validation**, tính **MSE, $R^2$**, vẽ **Distribution Plot** ($y$ vs $\hat{y}$).<br/>• Xây cấu trúc **lưu trữ model** & nhận **input động**. | • Viết mục **PHƯƠNG PHÁP PHÂN TÍCH** (mô tả code pattern, kiến trúc lưu model) + **KẾT QUẢ MÔ HÌNH** + **KẾT LUẬN**.<br/>• Tổng hợp Word/PDF đúng template (5–10 trang), `[TLTK]`, làm Slide & kiểm tra chạy sẵn trên **1 laptop (Light mode)**. | • **MSE** lấy chuẩn là đường hồi quy, **$R^2$** lấy chuẩn là đường trung bình.<br/>• Nhìn Distribution Plot chẩn đoán mô hình lệch cao/thấp hay underfit thế nào?<br/>• Cách lưu và gọi lại model với input động. |

---

## 3. Lộ Trình Thực Thi Song Song (3 Nhịp)

1. **Nhịp 1 — Khởi động & Chốt Schema (`df_clean`)**:
   - **Thành viên 1** xử lý dữ liệu thô, chốt tên cột & kiểu dữ liệu của `df_clean` + viết phần *Giới thiệu* & *Mô tả bộ dữ liệu*.
   - **Thành viên 2 & 3** thống nhất schema `df_clean` để chuẩn bị khung code `eda_stats.py` và `modeling.py`.
2. **Nhịp 2 — Phân tích & Xây dựng Mô hình Song song**:
   - **Thành viên 2** chạy EDA, tương quan (`Series.corr`) và kiểm định **ANOVA**, chuyển danh sách đặc trưng có ý nghĩa thống kê cho Thành viên 3.
   - **Thành viên 3** xây `Pipeline` hồi quy (truyền thống + hộp đen), chạy Cross-Validation, vẽ Distribution Plot và lưu model vào `models/`.
   - **Thành viên 1** dựng giao diện Dashboard theo chuẩn **Goal – Metric – Key Result**.
3. **Nhịp 3 — Tích hợp, Đóng gói & Chạy thử Demo**:
   - **Thành viên 1** gắn model đã lưu từ Thành viên 3 vào form dự đoán trên Dashboard.
   - **Thành viên 3** ráp toàn bộ nội dung vào [Template_DS111.docx](file:///C:/Users/ADMIN/Downloads/PTDL/Template_DS111.docx) (đủ 5–10 trang, không dính code trong phần nội dung chính, chuẩn `[TLTK]`), hoàn thiện Slide và chạy thử toàn bộ trên **1 laptop duy nhất (IDE Light mode)**.


---

## 4. Lịch Deadline & Các Mốc Kiểm Tra (27/11 – 22/12)

Mục tiêu: **Hoàn thành toàn bộ phần kỹ thuật & bản nháp báo cáo vào 15/12** (trước hạn nộp 1 tuần), dành 6 ngày cuối để rà lỗi format, làm Slide và tập dượt demo.

| Giai đoạn | Thời gian | Mục tiêu & Đầu ra (Deliverable) | Phụ trách |
| :--- | :--- | :--- | :--- |
| **Mốc 1: Chốt Data sạch** | **27/11 – 01/12**<br>*(5 ngày)* | • Hoàn thành `src/preprocessing.py` và xuất `df_clean` cố định schema.<br/>• Viết nháp mục *Giới thiệu* + *Mô tả bộ dữ liệu* (21 cột).<br/>• TV2 & TV3 dựng sẵn khung module theo [code_style.md](file:///C:/Users/ADMIN/Downloads/PTDL/code_style.md). | **TV1** chính<br>*(TV2, TV3 review schema)* |
| **Mốc 2: Phân tích & Model** | **02/12 – 08/12**<br>*(7 ngày)* | • **05/12**: TV2 chốt kết quả EDA (`df` con → plot), `Series.corr` và **ANOVA**, gửi danh sách biến/nhóm tốt nhất cho TV3.<br/>• **08/12**: TV3 xong Regression (Linear/Poly + hộp đen *double check*), CV, MSE/$R^2$, **Distribution Plot**, lưu model `.pkl`.<br/>• TV1 dựng xong khung Dashboard (`Goal – Metric – KR`). | **TV2 & TV3** song song<br>*(TV1 dựng UI Dashboard)* |
| **Mốc 3: Ghép & Đóng băng** | **09/12 – 15/12**<br>*(7 ngày)* | • Gắn model `.pkl` vào Dashboard để chạy dự đoán input động.<br/>• Toàn nhóm gửi nội dung cho TV3 ráp vào [Template_DS111.docx](file:///C:/Users/ADMIN/Downloads/PTDL/Template_DS111.docx).<br/>• **15/12 (Code Freeze)**: Chạy mượt toàn bộ code + xong bản Word hoàn chỉnh (5–10 trang). | **Cả nhóm**<br>*(TV3 tổng hợp)* |
| **Tuần đệm: Review & Demo** | **16/12 – 21/12**<br>*(6 ngày)* | • **16/12 – 18/12**: Soát lỗi trừ điểm (`[TLTK]`, không để code trong nội dung chính, *Phụ lục phân công*), làm Slide & xuất PDF.<br/>• **19/12 – 21/12**: Chạy sẵn toàn bộ trên **1 laptop (IDE Light mode)**, tập trả lời câu hỏi vấn đáp từng người. | **Cả nhóm** |
| **Nộp bài** | **22/12** | • Nộp riêng từng file (Word + PDF, Code/Data, Slide), **không nén**, đặt tên bắt đầu bằng tên nhóm. | **TV3** nộp |

### 3 Mốc "Hard Gates" không được trễ
1. **Tối 01/12**: Chốt `df_clean` (khóa schema để TV2 & TV3 không bị nghẽn).
2. **Tối 05/12**: TV2 gửi kết quả `corr` + `ANOVA` cho TV3 chốt tập đặc trưng.
3. **Tối 15/12**: Đóng băng code (`Code Freeze`) — từ 16/12 chỉ chỉnh báo cáo, Slide và luyện demo.
