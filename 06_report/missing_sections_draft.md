> **Ghi chú biên tập:** Bản thảo triển khai **5 mục chưa viết** gồm 3.1, 4.1, 4.2, 4.3 và 6, đã đồng bộ hoàn toàn với tuyến mô hình chính thức **`04_modeling/kaggle_final/`** (commit `d1801e9`). Toàn bộ số liệu đối chiếu trực tiếp từ `data_clean_notImpute.csv`, `data_clean_imputed.csv`, `03_eda/EDA_beforeImpute.ipynb`, `03_eda/EDA_imputeQuality.ipynb` và `04_modeling/kaggle_final/delivery/results/final_metrics.csv`, `errors_segment.csv`, `errors_loai_bds.csv`. Số hiệu giữ là Hình 1 đến Hình 4 và Bảng 4.1 đến Bảng 4.3.

---

## [Thay thế placeholder tại Mục 3.1. Quy trình thực hiện đồ án]

### 3.1. Quy trình thực hiện đồ án

Để giữ trung thực phân phối thị trường và tránh rò rỉ dữ liệu khi huấn luyện, luồng xử lý của đồ án tách bạch thành hai nhánh ngay sau bước làm sạch nền tảng, được minh họa tại **Hình 1**. Từ 2.000 tin rao thô gồm 21 thuộc tính do nhóm tự thu thập trên Batdongsan.com.vn từ ngày 14/09/2026 đến 08/11/2026, Giai đoạn A loại bỏ 128 dòng lỗi tải và 3 tin trùng mã tin để còn 1.869 dòng, sau đó tiếp tục bỏ 30 tin ghi giá Thỏa thuận còn lại **1.839 mẫu**, đồng thời chuẩn hóa 24 quận/huyện và khôi phục 847 giá trị thật bằng Regex từ nội dung văn bản.

Tại điểm rẽ này, nhánh phân tích thăm dò và kiểm định ở Chương 4 cùng hai phân hệ đầu của Dashboard chạy trực tiếp trên tập dữ liệu chưa điền khuyết bằng học máy gồm 1.839 dòng và 54 cột nhằm bảo toàn quy luật gốc. Trong khi đó, nhánh học máy kiểm chứng chất lượng điền khuyết trên cùng 1.839 mẫu rồi lọc bỏ 21 bản ghi lệch tọa độ ngoài TP. Hồ Chí Minh để còn **1.818 mẫu**, chia phân tầng theo tỷ lệ 80/20 thành **1.454 mẫu huấn luyện và 364 mẫu kiểm thử**. Bộ `IterativeImputer` chỉ được huấn luyện riêng trên tập Train trước khi thử nghiệm **20 cấu hình thuộc năm họ mô hình không dùng mạng nơ-ron** trên bốn bộ đặc trưng từ `FS1` đến `FS4`, tái huấn luyện năm mô hình thắng cuộc trên đủ 1.818 mẫu và hợp nhất cùng các kết quả thống kê vào Dashboard Streamlit ba phân hệ theo khung Goal – Metric – Key Result, phục vụ trực tiếp **Chuyên viên tư vấn bất động sản tại khu vực TP. Hồ Chí Minh**.

`[Chèn Hình 1: 06_report/figures/fig1_pipeline_workflow.png]`

*Hình 1. Sơ đồ quy trình thực hiện đồ án tách bạch nhánh phân tích thăm dò chưa điền khuyết và nhánh mô hình học máy.*

---

## [Thay thế placeholder tại Mục 4.1. Phân tích đơn biến và đa biến các đặc trưng cốt lõi]

### 4.1. Phân tích đơn biến và đa biến các đặc trưng cốt lõi

Trên tập dữ liệu sạch chưa điền khuyết học máy gồm **1.839 mẫu**, giá nhà và diện tích đều lệch phải cực mạnh khiến giá trị trung bình bị các căn siêu sang kéo lên gấp đôi trung vị. Cụ thể, tổng giá có trung vị 13,50 tỷ VNĐ trong khi trung bình lên tới 27,66 tỷ VNĐ và giá trị lớn nhất chạm ngưỡng 1.200 tỷ VNĐ, được tổng hợp tại **Bảng 4.1** và **Hình 2a**. Sau phép biến đổi log1p, khoảng cách của các căn siêu sang được nén lại và nhóm phổ thông giãn đều hơn, kéo độ lệch của tổng giá từ **9,87 xuống còn 0,83**, tạo nền tảng phù hợp cho kiểm định thống kê và mô hình hồi quy.

| Đặc trưng | Đơn vị | Số mẫu | Trung bình | Trung vị | Q1 – Q3 | Khoảng biến thiên | Độ lệch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tổng giá `gia_ty` | tỷ VNĐ | 1.839 | 27,66 | 13,50 | 7,40 – 28,00 | 0,95 – 1.200,00 | 9,87 |
| Đơn giá | triệu VNĐ/m² | 1.839 | 185,73 | 145,12 | 107,19 – 218,00 | 10,92 – 2.264,15 | 4,59 |
| Diện tích `dien_tich_m2` | m² | 1.839 | 139,17 | 90,40 | 60,00 – 150,00 | 8,00 – 3.000,00 | 7,05 |
| Mặt tiền `mat_tien_m` | m | 1.664 | 7,07 | 5,00 | 4,00 – 8,00 | 2,00 – 62,00 | 4,41 |
| Đường vào `duong_vao_m` | m | 1.123 | 11,82 | 8,00 | 6,00 – 14,00 | 1,00 – 62,00 | 2,06 |
| Số phòng ngủ `so_phong_ngu` | phòng | 1.384 | 5,07 | 4,00 | 3,00 – 5,00 | 1 – 70 | 5,60 |
| Số WC `so_wc` | phòng | 1.290 | 4,88 | 4,00 | 3,00 – 5,00 | 1 – 70 | 5,53 |
| Số tầng `so_tang` | tầng | 1.750 | 3,57 | 3,00 | 2,00 – 4,00 | 1 – 14 | 0,97 |

*Bảng 4.1. Thống kê mô tả các biến định lượng cốt lõi trước điền khuyết học máy trên 1.839 mẫu.*

Nguồn cung và mặt bằng giá đồng thời phân hóa rõ giữa Nhà riêng với nhóm thương mại – cao cấp, cũng như giữa lõi trung tâm với khu vực vùng ven theo **Hình 2b–d**. Nhà riêng chiếm gần một nửa giỏ hàng ở mức **48,1%** với tổng giá trung vị thấp nhất là **7,6 tỷ VNĐ**, trong khi Nhà mặt phố chiếm 30,1%, Biệt thự liền kề chiếm 19,5% và Shophouse chiếm 2,3% đều có tổng giá trung vị cao gấp hơn ba lần, dao động từ **23,9 đến 26,25 tỷ VNĐ**. Xét theo địa lý, trung vị đơn giá tại Quận 1 đạt 370,7 triệu VNĐ/m² với 92 tin, cao gấp **20 lần** Huyện Củ Chi ở mức 18,4 triệu VNĐ/m² với 5 tin và gấp 3,6 lần Quận 12 ở mức 101,6 triệu VNĐ/m² với 86 tin. Các khu vực có ít hơn 15 tin như Củ Chi, Quận 4 và Cần Giờ cần được diễn giải thận trọng kèm cỡ mẫu. Ngoài ra, nhóm biến định tính phụ mất cân bằng rõ khi 84,0% tài sản đã có Sổ đỏ/Sổ hồng, 89,6% là Tin thường và 47,6% chưa rõ tình trạng nội thất.

`[Chèn Hình 2: 06_report/figures/fig2_eda_core_distributions.png]`

*Hình 2. Phân tích đơn biến và đa biến trên 1.839 mẫu chưa điền khuyết học máy: phân phối giá gốc và sau log1p, cơ cấu bốn loại hình, tổng giá theo loại hình và nhóm quận/huyện có trung vị đơn giá cao nhất và thấp nhất.*

---

## [Thay thế placeholder tại Mục 4.2. Phân tích tương quan và kiểm định ANOVA]

### 4.2. Phân tích tương quan và kiểm định ANOVA

Biến đổi log1p trên cả biến giá lẫn các biến kích thước làm lộ rõ cường độ quan hệ vốn bị vài căn siêu sang kéo lệch, thể hiện ở **Hình 3a**. Sau biến đổi, hệ số tương quan Pearson tăng mạnh và bám sát tương quan hạng Spearman: diện tích tăng từ **0,54 lên 0,79** so với Spearman 0,78, đường vào tăng từ **0,31 lên 0,64** so với Spearman 0,68, mặt tiền tăng từ **0,48 lên 0,65** so với Spearman 0,62 và số phòng ngủ tăng từ **0,21 lên 0,46** so với Spearman 0,54. Đồng thời, số phòng ngủ và số WC tương quan tuyến tính cực sát với hệ số Pearson **0,9768** trên thang gốc và **0,9208** trên thang log1p, đây là căn cứ trực tiếp để loại `so_wc` khỏi hai bộ biến sạch đa cộng tuyến là `FS1` và `FS2`.

Do không có biến phân loại nào đạt giả định của ANOVA cổ điển theo kiểm định Shapiro–Wilk và Levene ở mức ý nghĩa 0,05, nhóm sử dụng Welch ANOVA và kiểm định phi tham số Kruskal–Wallis kết hợp chỉ số Eta-squared tại **Hình 3b** và **Bảng 4.2**. Trên tổng giá thang log1p, **loại hình bất động sản** và **quận/huyện** là hai yếu tố phân hóa mạnh nhất với Eta-squared lần lượt đạt **36,18%** và **21,99%**, đều có p-value nhỏ hơn 0,0001. Ngược lại, khi chuyển sang thước đo **đơn giá triệu VNĐ/m²**, vị trí địa lý trở thành yếu tố áp đảo với Eta-squared đạt **39,67%**, vượt xa loại hình bất động sản ở mức 12,54%, trong khi pháp lý, nội thất và loại tin đều mang mức ảnh hưởng nhỏ dưới 2,9%.

| Biến phân nhóm | Số nhóm | Welch F trên giá log | Kruskal H trên giá log | p-value Welch | Eta-squared giá log | Eta-squared đơn giá | Mức tác động |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `loai_bds` | 4 | 361,02 | 753,83 | < 0,0001 | **36,18%** | 12,54% | Mạnh |
| `quan_huyen` | 24 | 22,62 | 408,37 | < 0,0001 | **21,99%** | **39,67%** | Mạnh |
| `phap_ly_nhom` | 5 | 263,06 | 51,18 | < 0,0001 | 2,87% | 0,51% | Nhỏ |
| `noi_that_nhom` | 4 | 10,75 | 37,11 | < 0,0001 | 1,62% | 0,60% | Nhỏ |
| `loai_tin_chuan` | 4 | 7,45 | 22,42 | 0,0003 | 1,18% | 0,75% | Nhỏ |

*Bảng 4.2. Kết quả kiểm định Welch ANOVA, Kruskal–Wallis và chỉ số Eta-squared trên 1.839 mẫu chưa điền khuyết học máy.*

Bên cạnh đó, kiểm định Chi-square khẳng định trạng thái bỏ trống thông số phụ thuộc mạnh vào loại hình nhà ở cả năm biến với p-value đều không vượt quá 7,04 × 10⁻¹⁴. Độ phụ thuộc mạnh nhất xuất hiện ở số phòng ngủ với giá trị Chi-square đạt 164,16 do tỷ lệ khuyết lên tới 48,8% ở Shophouse nhưng chỉ 11,5% ở Nhà riêng, tiếp theo là số WC đạt 131,84, mặt tiền đạt 103,48, đường vào đạt 82,83 do khuyết 52,0% ở Biệt thự so với 28,4% ở Nhà riêng, và số tầng đạt 64,31. Phát hiện này củng cố cơ sở giữ lại hai cờ đánh dấu khuyết là `is_na_duong_vao` và `is_na_so_phong_ngu` trước khi điền bằng học máy.

`[Chèn Hình 3: 06_report/figures/fig3_corr_and_anova.png]`

*Hình 3. So sánh hệ số tương quan trước và sau biến đổi log1p cùng biểu đồ violin tổng giá log1p theo loại hình bất động sản và kết quả kiểm định khác biệt.*

---

## [Thay thế placeholder tại Mục 4.3. Đánh giá chất lượng điền khuyết dữ liệu]

### 4.3. Đánh giá chất lượng điền khuyết dữ liệu

Phương pháp `IterativeImputer` giữ hình thái phân phối tự nhiên hơn hẳn cách điền trung vị theo loại nhà `BDS_Median`, như thể hiện ở **Hình 4a–b**. Với biến `duong_vao_m` đang khuyết 38,93%, `BDS_Median` dồn toàn bộ tin thiếu của Nhà riêng về mốc 6,0 m khiến số dòng tại mốc này tăng từ 150 lên **401 dòng** và phát sinh thêm cột nhọn giả quanh 16 m, kéo tương quan Pearson giữa `log1p` đường vào và `log1p` tổng giá tụt từ **0,641 xuống 0,601**. Ngược lại, `IterativeImputer` suy luận chéo mượt qua nhiều khoảng giá trị, không tạo đỉnh nhọn giả và nâng hệ số tương quan này lên **0,692** cùng Spearman đạt 0,739. Trên biến `mat_tien_m` khuyết 9,52%, `IterativeImputer` duy trì tỷ lệ độ lệch chuẩn so với gốc ở mức **0,972** và cho chỉ số KS bằng 0,019 với p-value 0,905, tốt hơn `BDS_Median` ở mức 0,031 với p-value 0,379. Cần lưu ý phép `ks_2samp` giữa tập quan sát gốc gồm 1.664 mẫu và tập sau điền gồm 1.839 mẫu bao hàm chính tập gốc chỉ phục vụ **chẩn đoán mức độ giữ hình thái phân phối**, không phải kiểm định hai mẫu độc lập.

Trên kiểm chứng chéo che thử 5-fold masked cross-validation, `IterativeImputer` vượt trội `BDS_Median` ở toàn bộ năm biến được đánh giá tại **Hình 4c** và **Bảng 4.3**. Thay vì cho hệ số R² xấp xỉ 0 hoặc âm ở số phòng ngủ và số WC như cách điền trung vị cứng, mô hình điền khuyết đa biến nâng cao R² đồng loạt và giảm rõ rệt sai số MAE lẫn RMSE. Riêng biến `so_wc` đạt R² tới **0,9339** nhờ được suy trực tiếp từ `so_phong_ngu` khi che thử từng biến độc lập; trong các dòng bị khuyết đồng thời cả hai biến đếm, độ chính xác thực tế sẽ gần hơn với nhóm đường vào và số tầng.

| Biến mục tiêu | Tỷ lệ khuyết | Số mẫu kiểm chứng | MAE Iterative | MAE Median | RMSE Iterative | RMSE Median | R² gốc Iterative | R² gốc Median | R² log Iterative | R² log Median | KS Iterative | KS Median |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mat_tien_m` | 9,52% | 1.664 | **1,80** | 2,63 | **4,10** | 5,57 | **0,4596** | 0,0055 | **0,5911** | 0,1007 | **0,019** | 0,031 |
| `duong_vao_m` | 38,93% | 1.123 | **4,14** | 4,45 | **7,04** | 7,57 | **0,4405** | 0,3538 | **0,5901** | 0,5303 | **0,136** | 0,146 |
| `so_phong_ngu` | 24,74% | 1.384 | **1,03** | 2,16 | **2,88** | 5,27 | **0,6872** | -0,0435 | **0,7476** | -0,0092 | **0,063** | 0,087 |
| `so_wc` | 29,85% | 1.290 | **0,75** | 2,17 | **1,16** | 4,52 | **0,9339** | -0,0014 | **0,8516** | 0,0117 | **0,054** | 0,104 |
| `so_tang` | 4,84% | 1.750 | **0,87** | 1,19 | **1,44** | 1,59 | **0,2040** | 0,0297 | **0,3578** | 0,0104 | **0,009** | 0,013 |

*Bảng 4.3. So sánh sai số kiểm chứng chéo che thử 5-fold và chỉ số chẩn đoán giữ hình thái giữa IterativeImputer và BDS_Median.*

`[Chèn Hình 4: 06_report/figures/fig4_impute_quality.png]`

*Hình 4. Đánh giá chất lượng điền khuyết trên 1.839 mẫu gồm phân phối đường vào, mặt tiền và hệ số R² kiểm chứng chéo che thử 5-fold.*

---

## [Thay thế placeholder tại Mục 6. KẾT LUẬN]

## 6. KẾT LUẬN

Đề tài đã xây dựng hoàn chỉnh quy trình phân tích thị trường và định giá nhà ở TP. Hồ Chí Minh trên 2.000 tin rao tự thu thập từ ngày 14/09 đến 08/11/2026, hướng tới phục vụ **Chuyên viên tư vấn bất động sản tại khu vực TP. Hồ Chí Minh**. Bằng cách tách bạch nhánh phân tích thăm dò chưa điền khuyết học máy trên 1.839 mẫu với nhánh mô hình hóa dùng `IterativeImputer` huấn luyện riêng trên tập Train trong 1.818 mẫu chuẩn, nghiên cứu xác nhận loại hình bất động sản và quận/huyện là hai trục chi phối giá mạnh nhất với Eta-squared trên tổng giá log lần lượt đạt 36,18% và 21,99%, riêng quận/huyện giải thích tới 39,67% biến động đơn giá, đồng thời khẳng định `IterativeImputer` vượt trội cách điền trung vị cứng trên cả năm biến khuyết.

Ở giai đoạn dự đoán, sau khi đánh giá chéo 5-fold và kiểm thử trên 364 mẫu độc lập qua **20 cấu hình thuộc năm họ mô hình**, **LightGBM dùng hàm mục tiêu Tweedie trên bộ 86 đặc trưng `FS4`** dẫn đầu cả trong đánh giá chéo lẫn kiểm thử với sai số tuyệt đối trung bình OOF đạt **7,88 tỷ VNĐ**, Test đạt **5,94 tỷ VNĐ**, trung vị sai số **1,92 tỷ VNĐ**, R² gốc **0,8857** và R² thang log **0,9189**. Năm mô hình đại diện gồm Simple Linear Regression, Multiple Linear Regression, Polynomial Ridge bậc ba, XGBoost và LightGBM Tweedie được tái huấn luyện trên toàn bộ 1.818 mẫu và tích hợp vào Dashboard Streamlit ba phân hệ kèm định tuyến động theo mức độ đầy đủ dữ liệu nhập để hỗ trợ định vị mặt bằng giá, gợi ý quận phù hợp và cảnh báo giá rao lệch chuẩn. Hạn chế chính của mô hình nằm ở phân khúc nhà trên 50 tỷ VNĐ — chỉ chiếm 12,6% mẫu kiểm thử nhưng gánh 51,0% tổng sai số với MAE 23,99 tỷ VNĐ do dữ liệu tin rao công khai thiếu thông tin dòng tiền cho thuê và vị trí lô góc.

---

## [Các đoạn thay thế đã đồng bộ cho Chương 1 và Mục 5.3]

### A. Chương 1 – Đoạn 1 (bỏ câu *"chưa chốt"* và xóa dòng `[Ghi chú: ...]`)
> Hiện tại, khung phân tích dữ liệu, thực nghiệm 20 cấu hình thuộc năm họ mô hình và hệ thống Dashboard Streamlit đã hoàn thiện và chốt triển khai tuyến mô hình chính thức với năm mô hình đại diện tái huấn luyện trên 1.818 mẫu kèm định tuyến động theo mức thông tin nhập. Mô hình dẫn đầu toàn cục là LightGBM dùng hàm mục tiêu Tweedie trên bộ 86 đặc trưng `FS4`, đạt sai số tuyệt đối trung bình trên tập kiểm thử là 5,94 tỷ VNĐ, trung vị sai số 1,92 tỷ VNĐ, R² thang tỷ VNĐ đạt 0,8857 và R² thang log đạt 0,9189.

### B. Mục 5.3 – Phân hệ 1 (khớp đúng chỉ số `η²` cho đơn giá và tổng giá)
> Key Result khẳng định chênh lệch địa lý có ý nghĩa thống kê với **Eta-squared đạt 39,67% trên đơn giá triệu VNĐ/m²** và **21,99% trên tổng giá thang log1p**, đều có p-value nhỏ hơn 0,0001; đồng thời cung cấp khuyến nghị hành động theo từng loại bất động sản...
