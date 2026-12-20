---
name: ds111-technical-report
description: >-
  Quy chuẩn viết văn, kiểm chứng số liệu chống hallu và trình bày báo cáo đồ án/kỹ
  thuật cho môn DS111 theo Template_DS111.docx. Kích hoạt khi người dùng yêu cầu
  viết mới, chỉnh sửa, mở rộng, rà soát tính nhất quán hoặc xuất bản nội dung báo
  cáo kỹ thuật/đồ án (Google Docs, DOCX, Markdown), hoặc đồng bộ định hướng nghiệp vụ
  giữa báo cáo và dashboard.
---

# Kỹ năng Soạn thảo & Kiểm định Báo cáo Kỹ thuật (DS111)

Kỹ năng này chuẩn hóa văn phong kỹ thuật tiếng Việt, cấu trúc từng chương, quy trình kiểm chứng số liệu chống bịa đặt (anti-hallucination) và quy tắc trình bày theo [Template_DS111.docx](../../../docs/templates/Template_DS111.docx) cùng [project_requirements.md](../../../docs/project_requirements.md).

## 1. Quy chuẩn văn phong: Kỹ thuật Sắc – Trực quan (Bớt hàn lâm, dễ hình dung)

Mục tiêu là viết để **người đọc hiểu ngay cơ chế và nhớ được kết luận kỹ thuật**, tránh kiểu liệt kê thao tác như nhật ký code nhưng cũng **không lạm dụng từ ngữ hàn lâm nặng nề**.

1. **Cấu trúc lập luận "Vấn đề → Cơ chế → Kết luận/Đánh đổi":**
   - Mở đầu mỗi đoạn hoặc ý bằng **câu nhận định mang kết luận** (*Assertion-First*), không kể lể việc làm theo thứ tự máy móc (*"Loại bỏ... Chuyển đổi... Áp dụng..."*).
   - Mỗi đoạn ngắn (2–4 câu) chỉ giải quyết **1 luận điểm kỹ thuật rõ ràng**: *Dữ liệu gặp vấn đề gì → Dùng cơ chế nào để xử lý → Kết quả thực tế hoặc sự đánh đổi là gì*.
   - **Tạo điểm neo bằng cặp số tương phản:** Thay vì rải đều 8–10 con số, chọn cặp số đối lập mạnh nhất làm câu chốt để đọng lại trong đầu (ví dụ: *66,5% nhà phổ thông ≤ 20 tỷ dự đoán lệch rất thấp `MAE = 1,51–3,29 tỷ`*, đối lập *12,6% nhà siêu sang > 50 tỷ lại gánh tới 57,3% tổng sai số*).
2. **Diễn giải trực quan, dễ tưởng tượng (thay thế chữ hàn lâm):**
   - Dùng đúng tên kỹ thuật cốt lõi khi cần (`log1p`, `IterativeImputer`, `MNAR/MAR`, `VIF`, `Overfit/Underfit`, `Welch ANOVA`, `R²/MAE/RMSE`), nhưng **luôn giải thích cơ chế bằng hình ảnh trực quan, đời thường** thay vì thuật ngữ trừu tượng:
     - *Tránh:* "làm phẳng phương sai" → *Dùng:* **"dồn nhiều giá trị về một đỉnh nhọn, làm méo/lệch phân phối tự nhiên của dữ liệu"**.
     - *Tránh:* "tuyến tính hóa quan hệ co giãn" → *Dùng:* **"nén khoảng cách các căn siêu sang và kéo giãn nhóm giá thấp để biến đường cong giá–diện tích thành gần đường thẳng"**.
     - *Tránh:* "hiệu ứng co cụm về trung bình (shrinkage toward the mean) ở vùng thưa đuôi phải" → *Dùng:* **"giá dự đoán ở phân khúc siêu sang bị kéo tụt về vùng phổ thông do quá ít căn mẫu tương đồng để mô hình học ranh giới"**.
     - *Tránh:* "triệt tiêu ngoại suy phi vật lý" → *Dùng:* **"chặn các giá trị dự đoán vô lý vượt quá giới hạn thực tế của căn nhà"**.
     - *Tránh:* "khai thác hiệp phương sai đa biến" → *Dùng:* **"suy luận chéo dựa trên mối liên hệ thực tế giữa diện tích, vị trí và loại nhà"**.
   - **Không dùng từ ngữ bình dân hay ẩn dụ đặt trong ngoặc kép** (như *"nhìn trộm" đáp án*, *"ăn gian"*, *"dữ liệu thiếu"*). Thay bằng thuật ngữ kỹ thuật chuẩn: **`tránh rò rỉ dữ liệu (data leakage)`**, **`tín hiệu khuyết thông tin`**.
3. **Ngôn ngữ, đối tượng & quy ước số:**
   - Giữ giọng văn kỹ thuật khách quan, súc tích; quy chiếu nhất quán về đối tượng sử dụng của đồ án: **Chuyên viên tư vấn bất động sản tại khu vực TP. Hồ Chí Minh** (trừ khi người dùng đổi định hướng).
   - Thống nhất quy chuẩn số tiếng Việt trong văn xuôi và bảng: dấu phẩy cho phần thập phân (`0,9042`, `13,5 tỷ`), dấu chấm phân tách hàng nghìn (`1.839 mẫu`, `2.000 dòng`).
4. **Những điều cấm của Template (vi phạm bị trừ điểm):**
   - **Không chèn mã nguồn (code)** vào nội dung chính của báo cáo; chỉ diễn giải thuật toán, quy trình và kết quả (nếu cần đưa code thì chuyển vào Phụ lục cuối bài).
   - **Không** thêm Lời cảm ơn, Tóm tắt (Abstract), Mục lục tự tạo; **không** ghi tên GVHD trên trang bìa.
   - **Kiểm soát chặt dung lượng 5–10 trang** cho tổng cộng 3 phần (*1. Giới thiệu*, *2–5. Các phần nội dung*, *6. Kết luận*), không tính bìa, Tài liệu tham khảo và Phụ lục phân công nhiệm vụ.
   - **Tài liệu tham khảo** trình bày đúng mẫu `[TLTK]`, hạn chế trích dẫn blog công nghệ, Wikipedia, mạng xã hội.

## 2. Ranh giới nội dung từng chương (tránh trùng lặp)

- **Chương 1 – Giới thiệu (~10 dòng / nửa trang):** Viết đúng **2 đoạn văn liền mạch, KHÔNG gạch đầu dòng**. Đoạn 1 trả lời: làm gì, hướng tới đối tượng nào, công cụ/mô hình sử dụng và tóm tắt kết quả; Đoạn 2 cam kết minh bạch nguồn dữ liệu tự thu thập, quy trình tự xây dựng và mức độ sử dụng AI hỗ trợ.
- **Chương 2 – Mô tả bộ dữ liệu (1–2 trang):** Nguồn gốc tự thu thập, quy trình crawl 4 bước, thống kê kiểu biến (đếm tổng từng nhóm phải khớp tổng số cột) và **Bảng 1** mô tả toàn bộ thuộc tính thô. Phân biệt rõ số giá trị không khuyết (`non-null`) với số giá trị duy nhất (`nunique`).
- **Chương 3 – Phương pháp phân tích (HOW – Methodology):**
  - *3.1 Quy trình tổng thể:* Mô tả luồng xuyên suốt gắn với **Hình 1** tự vẽ (không dùng lại hình mẫu của template).
  - *3.2 Tiền xử lý, làm sạch & điền khuyết:* Tách rạch ròi hai phân giai đoạn: **(A) Tiền xử lý & Làm sạch đưa vào EDA** (lọc nhiễu, chuẩn hóa, **trích xuất khôi phục thông số từ Tiêu đề & Mô tả bằng Regex**, mã hóa) và **(B) Điền khuyết bằng Học máy (`IterativeImputer`) chỉ phục vụ mô hình ML**, kèm bảng thống kê khuyết qua từng mốc.
  - *3.3 Phương pháp EDA & kiểm định:* Chỉ nêu phương pháp phân loại biến, biểu đồ, phép tương quan và kiểm định giả thuyết **thực sự có chạy** trong notebook EDA.
  - *3.4 Xây dựng & đánh giá mô hình:* Nêu rõ điều kiện lọc mẫu bổ sung (nếu có), tách Train/Test chống rò rỉ dữ liệu, tập đặc trưng đối chứng, danh sách mô hình và hệ chỉ số đánh giá. Khẳng định rõ mô hình huấn luyện trên dữ liệu đã điền khuyết.
- **Chương 4 – Phân tích thăm dò & kiểm định (WHAT – Findings):** Chọn lọc các biến và phát hiện đắt giá nhất từ dữ liệu **chưa điền khuyết** (4.1–4.2) và đối chiếu chất lượng điền khuyết ở 4.3; luôn đi kèm giải thích hình ảnh và bảng số liệu `r`, thống kê kiểm định (`Welch F`, `Kruskal H`, `p-value`, $\eta^2$).
- **Chương 5 – Kết quả mô hình & Dashboard:**
  - *5.1 So sánh hiệu năng:* Bảng đối chiếu CV5 và Hold-out Test trên cả thang log lẫn đơn vị thực (`tỷ VNĐ`), lý giải tác động nâng cấp dữ liệu/tiền xử lý và lý do chọn tập biến triển khai.
  - *5.2 Chẩn đoán sai số & Distribution Plot:* Mô tả trực tiếp từ các hình `.png` đã xuất và phân tích tỷ trọng sai số theo phân khúc giá/loại hình.
  - *5.3 Dashboard & đề xuất hành động:* Trình bày đúng theo khung **Goal – Metric – Key Result** phục vụ nghiệp vụ của đối tượng mục tiêu đã chọn.
- **Chương 6 – Kết luận (~10 dòng / nửa trang):** Tóm tắt mục tiêu, phương pháp, kết quả nổi bật nhất và giá trị ứng dụng thực tế.

## 3. Quy trình viết & rà soát chống hallu (bắt buộc)

Thực hiện đủ 4 bước cho mọi yêu cầu viết hoặc chỉnh sửa báo cáo:

1. **Định vị nguồn chân lý (Source of Truth):** Tra cứu [source-of-truth-map.md](./references/source-of-truth-map.md) để mở đúng script, file CSV và hình ảnh mới nhất của pipeline chuẩn hiện hành (tránh lấy nhầm số liệu từ bản nháp/summary cũ như bản 22 quận điền median).
2. **Kiểm chứng trực tiếp trước khi viết:**
   - Chạy lệnh Python đọc số liệu thực (`shape`, `non-null`, `nunique`, `min/max`, `median`, metric từ CSV, kết quả kiểm định) cho mọi con số dự kiến đưa vào bài.
   - Đọc trực tiếp file ảnh `.png` bằng `read_file` trước khi viết bất kỳ câu nhận xét hình thái đồ thị nào.
   - Chỉ nêu tên thuật toán, phép kiểm định hoặc biến có tồn tại trong code/notebook đã kiểm tra.
3. **Kiểm tra nhất quán liên chương (Cross-Chapter Audit):**
   - Mốc số lượng mẫu phải nối khớp liên tục qua các chương: ví dụ `2.000` (thô) → `1.869` (sau lọc lỗi & trùng `Mã tin`) → `1.839` (sau bỏ `"Thỏa thuận"` cho EDA & Dashboard tab 1–2) → `1.818` (sau lọc 21 bản ghi lệch tọa độ cho GIS/Mô hình: `1.454` Train / `364` Test).
   - Phép biến đổi/điền khuyết ở 3.2, 3.3 và 3.4 không được mâu thuẫn nhau (EDA chính dùng bản chưa điền khuyết; mô hình dùng bản đã điền khuyết `IterativeImputer` fit trên Train).
   - Ngữ cảnh đối tượng nghiệp vụ thống nhất từ Mở đầu → Dashboard → Kết luận.
4. **Cập nhật & xác minh bản xuất bản:**
   - Với Google Docs (`gdocs mutate batch`), giữ nguyên hệ style (`Times New Roman`, Heading 1/2, màu `#1F4E79` / `#2C3E50`, bảng căn `"START"`/`"CENTER"`/`"END"`), giữ lại chỉ dẫn chèn hình `[Chèn Hình ...]` khi chưa upload ảnh.
   - Sau khi đẩy lên Google Docs, luôn chạy `gdocs readonly toc`, `word-count` và đọc kiểm tra lại nội dung hiển thị thực tế trước khi báo hoàn thành.

