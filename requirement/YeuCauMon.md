# Bản Đồ Thực Thi Đồ Án Môn DS111 (Phân Tích Dữ Liệu)

Tài liệu này tổng hợp toàn bộ yêu cầu từ [Template_DS111.docx](file:///C:/Users/ADMIN/Downloads/PTDL/Template_DS111.docx) và các ghi chú thực chiến trên lớp từ [Note_PTDL.txt](file:///C:/Users/ADMIN/Downloads/PTDL/Note_PTDL.txt) để làm kim chỉ nam thực thi đồ án.

---

## 1. Sơ đồ Pipeline tổng thể

![Pipeline thực thi đồ án DS111](Ảnh/pipeline_ds111.png)

```mermaid
flowchart TD
    S1["1. Xác định Bài toán & Nguồn dữ liệu<br/>(Goal + Metric + Key Result)"]
    S2["2. Thu thập & Mô tả Bộ dữ liệu<br/>(Tối thiểu 15 cột, 200 mẫu | Minh bạch nguồn)"]
    S3["3. Làm sạch & Tiền xử lý (Module tách riêng)<br/>(Missing, Outlier, Encoding có giải thích)"]
    S4["4. Phân loại biến & EDA<br/>(Định lượng/Định tính -> Tạo df con -> Plot)"]
    S5["5. Kiểm định Thống kê & Tương quan<br/>(Series.corr + ANOVA F-test & p-value)"]
    S6["6. Xây dựng Mô hình Hồi quy<br/>(Truyền thống trước -> Hộp đen double-check)"]
    S7["7. Đánh giá & Lưu trữ Mô hình<br/>(CV, MSE, R2, Distribution Plot, Lưu model & Input động)"]
    S8["8. Dashboard Demo & Đề xuất Hành động<br/>(Goal - Metric - Key Result -> Demo trực tiếp)"]
    S9["9. Đóng gói Sản phẩm & Bảo vệ<br/>(Báo cáo 5-10 trang + Code/Data + Slide)"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9
```

---

## 2. Chi tiết từng giai đoạn (Map Template & Note)

| Giai đoạn | Yêu cầu kỹ thuật ([Note_PTDL.txt](file:///C:/Users/ADMIN/Downloads/PTDL/Note_PTDL.txt)) | Yêu cầu báo cáo ([Template_DS111.docx](file:///C:/Users/ADMIN/Downloads/PTDL/Template_DS111.docx)) |
| :--- | :--- | :--- |
| **1. Bài toán & Triết lý** | Xác định rõ **Goal – Metric – Key Result** (động cơ + chỉ số đo + hành động đề xuất). | **Mục GIỚI THIỆU** (2 đoạn văn, ~10 dòng/nửa trang, **không gạch đầu dòng**): trả lời Làm gì, Mục tiêu, Công cụ/Giải pháp, Kết quả + Cam kết minh bạch dữ liệu/AI. |
| **2. Dữ liệu** | Tự cào (Chợ Tốt, BĐS...) để đạt mức **Case Study (8.5–10đ)**; tối thiểu **15 cột, 200 mẫu**. | **Mục MÔ TẢ BỘ DỮ LỆU** (bắt buộc, 1–2 trang): Bảng mô tả cột (`STT \| Tên cột \| Kiểu dữ liệu \| Phạm vi \| Giải thích`), thống kê dòng/cột/missing, trình bày các bước tự thu thập. |
| **3. Tiền xử lý & Code Pattern** | **Tách module** (không dồn hết vào notebook); xây dựng **pattern/mẫu code** để đưa vào báo cáo; trả lời rõ **Encoding** bằng phương pháp nào và ở đâu. | **Không đưa code vào nội dung chính**; chỉ mô tả phương pháp/pattern trong mục **PHƯƠNG PHÁP PHÂN TÍCH** (nếu cần đưa code thì để ở **Phụ lục**). |
| **4. EDA & Trực quan** | Phân loại rõ biến (**Định lượng rời rạc/liên tục**, **Định tính/thứ tự**). Code xuất phát từ cấu trúc dữ liệu: **tạo `df` con** từ dataset gốc rồi mới vẽ `plot`. | Trình bày phát hiện chính theo biến đã chọn lọc trong mục **KẾT QUẢ PHÂN TÍCH** + giải thích hình ảnh. |
| **5. Tương quan & ANOVA** | Dùng tường minh `Series.corr(other, method='pearson'\|'spearman'\|'kendall')` (tránh `df.corr()` mặc định). Dùng **ANOVA** ($F = \text{MSB}/\text{MSW}$, $p\text{-value}$) để tìm nhóm khác biệt có ý nghĩa nhất. | Giải thích ý nghĩa thống kê rút ra được giữa các nhóm/biến, phục vụ bước chọn đặc trưng và mô hình. |
| **6. Mô hình Hồi quy** | Bắt buộc có **thuật toán truyền thống** (Simple/Multivariable/Polynomial Regression) làm nền tảng, sau đó mới dùng hộp đen (XGBoost/RF) để *double check*. | Trình bày rõ danh sách mô hình thực nghiệm và lý do chọn mô hình phù hợp với dữ liệu. |
| **7. Đánh giá & Lưu trữ** | Dùng **Cross-Validation**, **MSE** (chuẩn đường hồi quy) và **$R^2$** (chuẩn đường trung bình). Vẽ **Distribution Plot** chồng $y$ thực và $\hat{y}$ dự đoán để chẩn đoán lệch. **Lưu trữ các mô hình đã train** & hỗ trợ nhận **linh hoạt số lượng biến input**. | So sánh các mô hình trên bảng metric chính, giải thích ý nghĩa metric và kết quả nổi bật nhất trong mục **KẾT LUẬN** (~10 dòng/nửa trang). |
| **8. Dashboard Demo** | Dashboard phải thể hiện cách làm/phương pháp áp dụng ngay trên giao diện và gắn với hành động nghiệp vụ. | Chuẩn bị **demo chạy sẵn** trên 1 laptop duy nhất khi bảo vệ. |
| **9. Đóng gói & Nộp bài** | Nộp đủ 3 sản phẩm: **Báo cáo + Code/Data + Slide**; ghi rõ **phân công nhiệm vụ** của từng thành viên. | Tổng phần nội dung chính **5–10 trang** (không tính bìa, TLTK, phụ lục). Nộp riêng từng file (Word + PDF, Code/Data, Slide), **không nén**, đặt tên bắt đầu bằng tên nhóm (vd: `NhomXX_Bao_cao.docx`). |

---

## 3. Checklist chống mất điểm & Chuẩn bị bảo vệ

### Các lỗi bị trừ điểm nặng
- [ ] **Không** tự ý sửa cấu trúc/style của [Template_DS111.docx](file:///C:/Users/ADMIN/Downloads/PTDL/Template_DS111.docx) (**-2 điểm**).
- [ ] **Không** trình bày sai định dạng Tài liệu tham khảo `[TLTK]` (**-1 điểm**); hạn chế trích dẫn blog công nghệ, Wikipedia, Facebook, YouTube.
- [ ] **Không** đưa code vào phần nội dung chính báo cáo, **không** thêm Lời cảm ơn / Tóm tắt / Mục lục, **không** nén file khi nộp (**-0.5 điểm/lần**).
- [ ] **Không** thiếu cam kết minh bạch nguồn dữ liệu / dự án mẫu ở phần Giới thiệu (copy nguyên văn trên Internet sẽ nhận **0 điểm**).
- [ ] Tổng số trang 3 phần chính (*Giới thiệu, Các phần nội dung, Kết luận*) nằm trong khoảng **5–10 trang**.

### Khi thuyết trình / bảo vệ đồ án
- [ ] Dùng **duy nhất 1 laptop** để báo cáo.
- [ ] Mở sẵn: **File Word báo cáo + Slide thuyết trình + Code + Dashboard Demo**.
- [ ] Màn hình IDE / Code để **chế độ sáng (Light mode)**.
- [ ] Đã **chạy sẵn** toàn bộ code phân tích và demo trước khi lên trình bày.
- [ ] Nắm chắc câu trả lời cho các câu hỏi kỹ thuật:
  - Phân loại từng biến (định lượng rời rạc/liên tục, định tính/thứ tự) và lý do chọn biểu đồ?
  - Dùng `pearson` / `spearman` / `kendall` ở đâu, tại sao?
  - Encode bằng phương pháp nào, ở cột nào?
  - Cách tính và ý nghĩa của **MSE** (chuẩn đường hồi quy) và **$R^2$** (chuẩn đường trung bình)?
  - Nhìn **Distribution Plot** ($y$ vs $\hat{y}$) đánh giá mô hình lệch cao/thấp/underfit như thế nào?

