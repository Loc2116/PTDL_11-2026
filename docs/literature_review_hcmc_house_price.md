# Literature Review: Dự Đoán Giá Nhà Tại TP. Hồ Chí Minh (Trọng Tâm Nhà Đất & Đối Chiếu Đồ Án DS111)

> [!NOTE]
> Tài liệu này tổng hợp các nghiên cứu học thuật về định giá và dự đoán giá nhà ở tại **TP. Hồ Chí Minh** (trọng tâm phân khúc nhà đất/nhà phố), đối chiếu trực tiếp với bộ dữ liệu 54 cột trong [clean_data_dictionary.csv](file:///d:/Workspace/DS111%20Ph%C3%A2n%20t%C3%ADch%20d%E1%BB%AF%20li%E1%BB%87u/PTDL_11-2026/data/handbook/clean_data_dictionary.csv) và quy chuẩn báo cáo tại [project_requirements.md](file:///d:/Workspace/DS111%20Ph%C3%A2n%20t%C3%ADch%20d%E1%BB%AF%20li%E1%BB%87u/PTDL_11-2026/docs/project_requirements.md).

---

## 1. Quy Trình Sàng Lọc & Phân Tầng Tài Liệu (Tier 1 – Tier 4)

### 1.1. Tiêu chí lọc và loại trừ
- **Địa bàn & Loại hình:** Ưu tiên tuyệt đối các nghiên cứu sử dụng dữ liệu **nhà riêng, nhà phố liền kề, đất ở/nhà đất tại TP.HCM**; chỉ bổ sung nghiên cứu có chung cư khi cần đối chiếu phương pháp hoặc động lực thị trường TP.HCM theo đúng thang hạ bậc.
- **Chuẩn xuất bản:** Ưu tiên tạp chí **Q1/Q2 (SCImago SJR 2025)** và hội nghị **CORE A/A\***; **loại trừ 100%** bài thuộc nhà xuất bản **MDPI** (ví dụ: *Sustainability*, *Buildings*, *Land*) và **Frontiers**, loại bỏ hoàn toàn preprint chưa phản biện, blog cá nhân, Wikipedia và mạng xã hội.
- **Khung thời gian:** Tập trung giai đoạn **2018–2026**, kèm 2 công trình kinh điển trước 2018 thuộc nhóm tạp chí Q1/Q2 làm nền tảng lý thuyết Hedonic và thể chế quyền sở hữu đất tại TP.HCM.

### 1.2. Thống kê kết quả tuyển chọn (15 công trình đạt chuẩn)
Qua truy xuất đa nguồn trên **Consensus** (3 phiên truy vấn tổng cộng 250 bản ghi thô với bộ lọc `exclude_publisher_name="MDPI,Frontiers"` và `exclude_preprints=true`), **Tavily / Web Search** (IEEE Xplore, ScienceDirect, Springer, Emerald, Taylor & Francis, VJOL) và kiểm chứng độc lập trên **SCImago Journal & Country Rank** (dữ liệu Scopus đến tháng 03/2026):

| Phân tầng | Tiêu chuẩn | Số bài chọn | Vai trò trong tổng quan |
| :--- | :--- | :---: | :--- |
| **Tier 1** | Đúng nhà đất/nhà ở TP.HCM & Tạp chí Q1/Q2 (ngoài MDPI/Frontiers) | **6** | Bằng chứng cốt lõi về đặc trưng pháp lý, môi trường, vị trí & định giá Hedonic tại TP.HCM |
| **Kinh điển (<2018)** | Nền tảng nhà đất/nhà ở TP.HCM & Tạp chí Q1/Q2 | **2** | Giải thích cấu trúc thể chế hai giá đất & sổ đỏ/sổ hồng tại TP.HCM |
| **Tier 2** | Nhà ở TP.HCM nói chung & Tạp chí Q1/Q2 | **1** | Bổ sung bằng chứng tách biệt cấu trúc giá TP.HCM so với Hà Nội |
| **Tier 3** | Nhà đất/BĐS TP.HCM & Scopus Q3/Q4 hoặc Hội nghị IEEE uy tín | **4** | Đối chiếu trực tiếp hồi quy tuyến tính, không gian & Boosting/RF trên dữ liệu tin rao |
| **Tier 4** | Nhà riêng/nhà đất TP.HCM & Tạp chí khoa học Việt Nam có phản biện | **2** | Cung cấp benchmark số liệu cụ thể cho phân khúc **Nhà riêng** TP.HCM (`R² = 0.756–0.772`) và biến độ rộng mặt đường/vỉa hè |

> [!IMPORTANT]
> **Ghi nhận thực tế về khoảng trống Q1/Q2 + ML thuần nhà đất TP.HCM:** Các bài Q1/Q2 về đúng nhà phố/nhà đất TP.HCM (ngoài MDPI/Frontiers) chủ yếu thuộc nhánh **Kinh tế học BĐS / Kinh tế lượng không gian** (dùng Hedonic, SAR/SEM/SAC/SDM) hơn là nhánh **Machine Learning dự báo hàng loạt**. Các thực nghiệm ML trực tiếp trên tin rao TP.HCM (`Random Forest`, `XGBoost`, `CatBoost`, `LightGBM`, `PhoBERT`) xuất hiện ở **Tier 3** (IEEE KSE 2024, *International Real Estate Review* 2025) và **Tier 4** (Nghiên cứu Kinh tế - Tài chính 2026). Đây là khoảng trống nghiên cứu rõ rệt mà đồ án DS111 có thể khai thác.

---

## 2. Bảng Tổng Hợp 15 Nghiên Cứu Đã Kiểm Chứng (Master Literature Matrix)

> [!NOTE]
> Với một số bài có bản toàn văn sau paywall (Emerald, Taylor & Francis, IEEE), các chỉ số $R^2$/RMSE không công bố trong phần tóm tắt/trích đoạn công khai được ghi rõ là *"Không công bố trong tóm tắt công khai"* thay vì suy đoán.

| STT | Tác giả & Năm | Tên công trình | Nơi công bố & NXB | Rank (SJR 2025) & Tier | Dữ liệu & Phạm vi TP.HCM | Mô hình sử dụng | Kết quả / Thang đo chính |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Bui, N., Wen, L., & Sharp, B. (2024; online 2022) | *House Prices and Flood Risk Exposure: An Integration of Hedonic Property Model and Spatial Econometric Analysis* | *J. Real Estate Finance and Economics*, 69, 100–131 (Springer) | **Q1** (SJR 0.882) · **Tier 1** | **2.367** tin rao nhà ở tại Quận 7, TP.HCM (07/2017–01/2018); kiểm soát loại nhà, **sổ hồng/sổ đỏ**, khoảng cách CBD | Hedonic (ln Price) + DiD + Spatial (SAR, SEM, SDM, **SAC**) | SAC tối ưu theo AIC/BIC; ngập lụt làm giảm ~**9%** giá nhà; pháp lý sổ hồng tăng giá trị rõ rệt |
| **2** | Nguyen, D., & Nguyen, T. H. T. (2021) | *The external impacts of historic landmarks and buildings on townhouse prices in Vietnam* | *Int. J. Housing Markets and Analysis*, 14(5), 1092–1110 (Emerald) | **Q2** (SJR 0.398) · **Tier 1** | **274 nhà phố liền kề** (attached townhouses) tại TP.HCM (2018–2019) | Global Moran's I, LM test, **SAR, SEM, SDM** | Xác nhận tự tương quan không gian mạnh; giá nhà phố gần di tích có phần bù nhưng giảm phi tuyến hình chữ U |
| **3** | Truong, H. T., & Nguyen, H. T. B. (2026) | *When Discounts Fail to Clear: Price–Liquidity Divergence and Selective Shadow Costs in an Opaque Housing Market* | *J. Real Estate Literature* (Taylor & Francis) | **Q2** (SJR 0.367) · **Tier 1** | **430** giao dịch **nhà phố tự xây** đã hoàn tất tại TP.HCM (khớp tin rao & giá công chứng) | **Hedonic benchmark** + kiểm chứng out-of-fold | Phát hiện 62 giao dịch lệch chuẩn (giá rao dưới ngưỡng hedonic & tồn kho $\ge$ P70) phản ánh chi phí ẩn (an ninh, tiếng ồn) |
| **4** | Nguyen, H. T. B., & Truong, H. T. (2025; online 2024) | *Impact of Asking Price Signals on House Buyer Behavior: Evidence from Ho Chi Minh City* | *J. Real Estate Literature*, 33(1), 24–39 (Taylor & Francis) | **Q2** (SJR 0.367) · **Tier 1** | **448** người mua **nhà riêng tự xây** tại TP.HCM (2017–2018) | Quy trình 3 bước: **Hedonic** + **Cox proportional hazards** | Rao giá thấp bất thường gây nghi ngờ, kéo dài thời gian bán (hiệu ứng stigma sau 30 ngày đầu) |
| **5** | Truong, H. T., & Nguyen, H. T. B. (2026) | *Heterogeneous buyers and relative negotiation advantage: how ambiguous price signals reshape transaction outcomes in opaque markets* | *Int. J. Housing Markets and Analysis*, pp. 1–28 (Emerald) | **Q2** (SJR 0.398) · **Tier 1** | **430** giao dịch nhà ở hoàn tất tại TP.HCM (phỏng vấn sau chốt) | **Hedonic benchmark** + `PriceGap` + chọn ngưỡng qua **AIC/BIC** | Ngưỡng `Flagged = 0.95` tối ưu qua AIC/BIC; chênh lệch giá rao–chốt phụ thuộc mạnh vào thanh khoản người mua |
| **6** | Nguyen, H. T. B., Miller, N. G., Pham, N. K., & Truong, H. T. (2022) | *Flood risk and buyer search behavior in Ho Chi Minh City* | *Int. J. Housing Markets and Analysis*, 15(4), 895–909 (Emerald) | **Q2** (SJR 0.398) · **Tier 1** | Khảo sát hộ gia đình tìm mua nhà tại TP.HCM có/không trải nghiệm ngập | **Hedonic property modeling** | Chiết khấu rủi ro ngập lụt mang tính dai dẳng trong tâm lý người mua tại TP.HCM do thiếu bảo hiểm tài sản |
| **7** | Truong, T. T., & Perera, R. (2011) | *Consequences of the two-price system for land in the land and housing market in Ho Chi Minh City, Vietnam* | *Habitat International*, 35(1), 30–39 (Elsevier) | **Q1** (SJR 1.892) · **Kinh điển** | **494** dự án nhà ở/đất ở trên 4 vùng TP.HCM (Trung tâm, Nội đô, Ven đô, Ngoại thành) | Phân tích định lượng khảo sát & cấu trúc hai giá đất | Giải thích sự chênh lệch giá mạnh giữa nội đô và vùng ven cùng cơ chế đầu cơ đất nền/nhà ở |
| **8** | Kim, A. M. (2004) | *A Market Without the ‘Right’ Property Rights: Ho Chi Minh City, Vietnam’s Newly-Emerged Private Real Estate Market* | *Economics of Transition*, 12(2), 275–305 (Wiley) | **Q2** (SJR 0.426) · **Kinh điển** | **2.954** tin rao nhà ở tại TP.HCM (1998–2001); đủ diện tích, mặt tiền (`street`), quận/phường, pháp lý | **Box–Cox & Semi-log Hedonic OLS**, Probit | Adjusted $R^2 = 0.604\text{–}0.611$ ($\lambda_{\text{Box-Cox}} = 0.20$); có sổ/giấy tờ hợp lệ tăng giá +8,7% đến +10,5% |
| **9** | Nguyen, N. T., Nguyen, L. H. M., Do, Q., & Luu, L. K. (2025; online 2023) | *Determinants of apartment price volatility in Vietnam: a comparison between Hanoi and Ho Chi Minh City* | *Int. J. Housing Markets and Analysis*, 18(1), 249–271 (Emerald) | **Q2** (SJR 0.398) · **Tier 2** | **117** quan sát chuỗi tháng tại TP.HCM & Hà Nội (căn hộ) | Mô hình **VECM** | Cấu trúc biến động giá TP.HCM khác biệt có ý nghĩa so với Hà Nội; cần mô hình riêng cho TP.HCM |
| **10** | Thuy, T. T. T., Le, L. B., Anh, L. N. Q., & Hy, T. M. (2026) | *What drives appraisal adjustments in residential valuation? Paired evidence from Ho Chi Minh City* | *Property Management*, pp. 1–22 (Emerald) | **Q3** (SJR 0.346) · **Tier 3** | **168 cặp** tài sản thẩm định – so sánh từ 56 chứng thư **đất ở/nhà ở TP.HCM** | **OLS** sai số cụm + Fixed Effects + Leave-one-report-out CV | Sai khác **vị trí** và **diện tích** chi phối mạnh nhất (1 bậc vị trí = 4,6 điểm %); CV **RMSE = 0.079** (82% sai số trong $\pm 0.10$) |
| **11** | Nguyen, H. M. (2026) | *The role of public transportation in shaping urban property values: A case study of Thu Duc City, Vietnam* | *Real Estate Management and Valuation*, 34(1), 16–31 (Sciendo) | **Q3** (SJR 0.225) · **Tier 3** | **730** BĐS đô thị tại **TP. Thủ Đức (TP.HCM)** (còn **692** sau lọc ngoại lệ $\pm 3\sigma$); có biến nhà riêng lẻ (`D2`) | **MLR (OLS)** vs **SAR, SEM, SDM** (ma trận Queen) | **SEM-Queen** tốt nhất do MLR bị tự tương quan không gian phần dư; thêm 1 tuyến buýt tăng 1,4%–2,2% giá |
| **12** | Ha, M.-T., Nguyen, T.-C., Pham, T.-H., & Nguyen, V.-H. (2025) | *Using Machine Learning Regression Algorithms to Predict House Prices in Vietnam* | *International Real Estate Review*, 28(4), 505–527 (GSSI) | **Q4** (SJR 0.139) · **Tier 3** | **28.156** tin rao `alonhadat.com.vn` (tập con **TP.HCM: 6.810 train / 1.140 test = 7.950 mẫu**, 11 biến) | OLS, Ridge, Lasso, ElasticNet, SVR, RANSAC vs **RF, XGBoost, LightGBM, CatBoost + SHAP** | Toàn quốc: OLS/Ridge/Lasso bị $R^2$ âm (`-0.171` đến `-0.158`), CatBoost $R^2=0.510$. Tại **TP.HCM: RF tốt nhất ($R^2 = 0.623$, RMSE = 18.824, MAE = 6.202, MAPE = 33.320%)** |
| **13** | Tran, H. T., Ha, T. M., Nguyen, H. N., Nguyen, Q. P., Doan, T. T. N., Chung, J. K., & Nguyen, B. T. (2024) | *Real Estate Pricing Prediction Based on Advertising Information* | *2024 16th IEEE Int. Conf. on Knowledge and System Engineering (KSE)*, pp. 01–06 (IEEE) | **Hội nghị IEEE** (Scopus, chưa xếp A/A\* ICORE) · **Tier 3** | Tin rao BĐS tại **TP.HCM** (trọng tâm căn hộ) | **Random Forest, CatBoost, GradientBoosting, LightGBM** | Đánh giá qua MAE, RMSE, $R^2$; xác định **diện tích, quận, phường, đường** là 4 đặc trưng ảnh hưởng mạnh nhất |
| **14** | Trần Thị Thanh Thảo (2026) | *Định giá bất động sản tại TP. Hồ Chí Minh trên cơ sở ngôn ngữ: Bằng chứng từ mô hình TF-IDF, PhoBERT, XGBOOST và SHAP* | *Nghiên cứu Kinh tế - Tài chính* (Bộ Tài chính, e-ISSN 3093-334X) | **Tạp chí VN chuyên ngành** · **Tier 4** | **41.555** tin rao TP.HCM (cắt ngoại lệ 0,5%–99,5% đơn giá), gồm **7.811 Nhà riêng**, 26.391 Đất nền, 7.353 Căn hộ | **XGBoost** (M1: cấu trúc, M2: +TF-IDF, M3: +PhoBERT-BDS) + **SHAP** | Riêng **Nhà riêng**: M1 **$R^2=0.756$** (MedAPE 17,2%), M2 **$R^2=0.760$** (16,9%), M3 **$R^2=0.772$** (16,5%); **Phường** là biến số 1 |
| **15** | Nguyễn Thị Hồng Thu (2020) | *Giá trị kinh tế của vỉa hè tại Thành phố Hồ Chí Minh* | *Tạp chí KH ĐH Mở TP.HCM - Kinh tế & QTKD*, 15(1), 88–100 | **ACI, DOAJ, HĐGSNN** · **Tier 4** | **283 nhà ở riêng lẻ** tại TP.HCM (khảo sát giá bán, hiện trạng nhà, vỉa hè, tiện ích) | Mô hình định giá **Hedonic** | Độ rộng vỉa hè trước nhà tăng 1 m làm giá trị nhà riêng lẻ tại TP.HCM tăng khoảng **4%** |

---

## 3. Phân Tích Tổng Hợp Theo 4 Trục Kỹ Thuật

### 3.1. Nguồn dữ liệu và Đặc trưng cốt lõi (Features)
- **Tính hợp lệ của giá rao bán (Asking Price):** Bui et al. (2024) và Kim (2004) chỉ ra đặc thù thị trường Việt Nam là giá khai thuế trên hợp đồng công chứng thường thấp hơn giá thực, trong khi giao dịch thứ cấp thiếu dữ liệu số hóa tập trung. Do đó, giá rao bán từ sàn giao dịch trực tuyến (`batdongsan.com.vn`, `alonhadat.com.vn`) được cộng đồng học thuật chấp nhận là **chỉ báo dẫn dắt (leading indicator)** tin cậy cho giá thị trường, với điều kiện phải xử lý nhiễu tin rao ảo hoặc rao thấp bất thường (Truong & Nguyen, 2026; Nguyen & Truong, 2025).
- **4 nhóm biến quyết định giá nhà đất TP.HCM:**
  1. **Vị trí hành chính & Không gian (`quan_huyen`, phường, `Latitude`/`Longitude`):** Liên tục giữ vị trí #1 về tầm quan trọng trên SHAP (Trần Thị Thanh Thảo, 2026) và điều chỉnh thẩm định (Thuy et al., 2026). Ngoài khoảng cách tới CBD Quận 1 (Bui et al., 2024; Kim, 2004), các yếu tố hạ tầng vi mô như độ gần di tích lịch sử (Nguyen & Nguyen, 2021), tuyến giao thông công cộng/Metro (Nguyen, 2026) và vùng ngập lụt (Bui et al., 2024) tạo ra sự phân hóa không gian rất mạnh.
  2. **Kích thước & Hình học lô đất (`dien_tich_m2`, `mat_tien_m`, `duong_vao_m`, `so_tang`):** Diện tích là biến số quan trọng hàng đầu trong hầu hết mô hình (Ha et al., 2025; Tran et al., 2024). Đặc thù nhà đất TP.HCM ("nhà ống") khiến **độ rộng mặt tiền / đường vào / vỉa hè** mang giá trị kinh tế trực tiếp (tăng 1 m vỉa hè làm tăng ~4% giá nhà — Nguyễn Thị Hồng Thu, 2020; phân biệt nhà mặt phố và nhà trong hẻm).
  3. **Pháp lý sở hữu (`phap_ly_nhom`):** Khác với thị trường phương Tây nơi sổ đỏ mặc định, tại TP.HCM việc có **Sổ hồng / Sổ đỏ (BOLURC)** tạo phần bù giá +8,7% đến +10,5% (Kim, 2004) và giảm rủi ro tranh chấp (Bui et al., 2024).
  4. **Tín hiệu văn bản & tiện ích (`noi_that_nhom`, `Mô tả`):** Nghiên cứu của Trần Thị Thanh Thảo (2026) chứng minh điểm rất đáng chú ý cho phân khúc **Nhà riêng**: khác với căn hộ (nơi PhoBERT tăng $R^2$ từ `0.660` lên `0.848`), ở phân khúc **Nhà riêng**, mô hình chỉ dùng biến cấu trúc (`M1: R² = 0.756`) đã gần tiệm cận mô hình NLP phức tạp (`M3 PhoBERT: R² = 0.772`), vì thông tin nhà riêng chủ yếu nằm gọn ở các thuộc tính rõ ràng như diện tích, số tầng, mặt tiền, hẻm và sổ hồng.

### 3.2. Tiền xử lý, Dữ liệu khuyết và Ngoại lệ (Outliers)
- **Biến đổi logarit biến mục tiêu (`ln(Price)` hoặc `ln(Price/m²)`):** Hầu như toàn bộ các nghiên cứu kinh tế lượng tại TP.HCM (Kim, 2004; Nguyen & Nguyen, 2021; Bui et al., 2024; Nguyen, 2026) và nghiên cứu XGBoost TP.HCM (Trần Thị Thanh Thảo, 2026) đều áp dụng **$\ln(\text{giá})$** hoặc Box–Cox để khử độ lệch phải cực mạnh của phân phối giá bất động sản. Khi KHÔNG biến đổi mục tiêu và giữ nguyên ngoại lệ nặng, Ha et al. (2025) cho thấy Linear/Ridge/Lasso bị sụp đổ hoàn toàn (**$R^2$ âm từ `-0.171` đến `-0.158`**).
- **Xử lý ngoại lệ (Outliers):** Hai trường phái chính trên dữ liệu TP.HCM là: (i) cắt theo phân vị $\pm 3\sigma$ của phần dư (Nguyen, 2026 — giảm 730 xuống 692 mẫu) hoặc cắt phân vị 0,5%–99,5% đơn giá/m² theo từng phân khúc (Trần Thị Thanh Thảo, 2026); (ii) giữ nguyên phân khúc giá trị cao (Biệt thự/Nhà mặt phố) nhưng dùng mô hình cây (Random Forest/XGBoost) vốn kháng ngoại lệ tốt hơn OLS tuyến tính (Ha et al., 2025).
- **Mã hóa biến vị trí nhiều nhãn (High-cardinality Encoding):** Với biến cấp phường/quận, Trần Thị Thanh Thảo (2026) dùng Target Encoding theo giá trị trung bình $\ln(\text{giá/m}^2)$, còn các mô hình Hedonic dùng dummy theo quận (Kim, 2004) hoặc biến liên tục không gian (`Latitude`/`Longitude`, ma trận trọng số Queen trong SEM/SAC).

### 3.3. Đối chiếu Mô hình Truyền thống vs. Học máy Hộp đen
- **Nhóm truyền thống (OLS / Hedonic / Spatial Regression):**
  - OLS chuẩn trên TP.HCM thường giải thích khoảng $R^2 \approx 0.60\text{–}0.62$ khi có biến đổi logarit (Kim, 2004) nhưng dễ vi phạm giả định độc lập phần dư do **tự tương quan không gian** (Nguyen & Nguyen, 2021; Nguyen, 2026).
  - Các mô hình mở rộng không gian (**SAR, SEM, SDM, SAC**) khắc phục hiện tượng này và nâng cao độ tin cậy hệ số ước lượng (Bui et al., 2024; Nguyen, 2026).
- **Nhóm hộp đen (Random Forest, XGBoost, CatBoost, LightGBM):**
  - Vượt trội rõ rệt so với hồi quy tuyến tính đa biến trên dữ liệu rao bán thực tế có quan hệ phi tuyến và nhiễu (Ha et al., 2025; Tran et al., 2024).
  - Trên tập dữ liệu TP.HCM (`alonhadat.com.vn`), **Random Forest** đạt hiệu suất tốt hơn cả XGBoost/CatBoost (`R² = 0.623`, `MAE = 6.202`, `MAPE = 33.32%`), do cơ chế bagging giúp giảm phương sai trước các tin rao giá ảo/cực đoan (Ha et al., 2025). Khi dữ liệu được làm sạch kỹ theo phân khúc và đặt mục tiêu $\ln(\text{giá/m}^2)$, **XGBoost** đạt $R^2 = 0.756\text{–}0.772$ riêng cho Nhà riêng (Trần Thị Thanh Thảo, 2026).

### 3.4. Thang đo & Đánh giá Mô hình
- Các thang đo phổ biến nhất trong nhóm nghiên cứu TP.HCM là **$R^2$ / Adjusted $R^2$**, **RMSE**, **MSE**, **MAE**, **MAPE/MedAPE**.
- Các nghiên cứu mới khuyến nghị kiểm chứng chéo theo không gian hoặc theo nhóm báo cáo (**Leave-one-report-out CV** trong Thuy et al., 2026; **Out-of-fold validation** trong Truong & Nguyen, 2026) để tránh ước lượng quá lạc quan ($R^2$ ảo) do các căn nhà nằm cạnh nhau bị rò rỉ vào cả tập train và test.

---

## 4. Đối Chiếu Trực Tiếp Với Pipeline Nhóm DS111 (`clean_listings.csv` – 54 Cột)

Bảng dưới đây ánh xạ các phát hiện từ Literature Review vào cấu trúc dữ liệu [clean_data_dictionary.csv](file:///d:/Workspace/DS111%20Ph%C3%A2n%20t%C3%ADch%20d%E1%BB%AF%20li%E1%BB%87u/PTDL_11-2026/data/handbook/clean_data_dictionary.csv) và phân công tại [team_assignment.md](file:///d:/Workspace/DS111%20Ph%C3%A2n%20t%C3%ADch%20d%E1%BB%AF%20li%E1%BB%87u/PTDL_11-2026/docs/team_assignment.md):

| Thành phần trong `PTDL_11-2026` | Hiện trạng trong dữ liệu sạch | Bằng chứng từ Literature Review | Đề xuất cụ thể cho TV2 (EDA) & TV3 (Modeling) |
| :--- | :--- | :--- | :--- |
| **Biến mục tiêu `gia_ty`** | `0.95 – 1.200` tỷ VNĐ, chưa cắt ngoại lệ Biệt thự/Shophouse | Khi giữ ngoại lệ nặng và không log-transform, OLS bị $R^2 < 0$ (Ha et al., 2025); tất cả bài Hedonic/XGBoost TP.HCM đều dùng `ln(Price)` hoặc `ln(Price/m²)` (Kim, 2004; Bui et al., 2024; Trần Thị Thanh Thảo, 2026). | **TV3:** Thử nghiệm song song 2 phương án mục tiêu: (1) `gia_ty` gốc (đo MSE/RMSE trực tiếp theo yêu cầu DS111) và (2) `np.log1p(gia_ty)` bên trong `TransformedTargetRegressor` rồi `expm1` ngược về tỷ VNĐ để kiểm chứng cải thiện $R^2$ cho mô hình tuyến tính/đa thức. |
| **Biến vị trí `quan_huyen`, `Latitude`, `Longitude`** | 22 quận/huyện TP.HCM (đang chờ ANOVA để gom nhóm); có sẵn tọa độ `Latitude/Longitude` | `Phường/Quận` là biến #1 trên SHAP (Trần Thị Thanh Thảo, 2026); `Latitude/Longitude` giúp tránh bỏ sót tự tương quan không gian (Nguyen & Nguyen, 2021; Nguyen, 2026) và đo khoảng cách CBD Quận 1 (Bui et al., 2024). | **TV2:** Chạy One-way ANOVA + Boxplot `gia_ty` theo `quan_huyen` và `loai_bds` để xác định các cụm quận tương đồng về giá.<br>**TV3:** Tạo thêm 1 biến khoảng cách vật lý tới trung tâm TP.HCM (VD: Chợ Bến Thành `10.7725, 106.6980`) từ `Latitude`/`Longitude` bằng công thức Haversine (phù hợp cả Polynomial Regression và Tree models). |
| **Đặc trưng nhà đất `dien_tich_m2`, `mat_tien_m`, `duong_vao_m`, `so_tang`** | Đã điền khuyết median theo `loai_bds`; có kèm 5 cờ `*_missing` (MAR) | Độ rộng mặt đường/vỉa hè tăng giá trị nhà riêng lẻ ~4%/mét (Nguyễn Thị Hồng Thu, 2020); diện tích & mặt tiền là top biến chi phối giá nhà phố (Tran et al., 2024; Trần Thị Thanh Thảo, 2026). | **TV2:** Dùng `Series.corr(method='spearman')` (do lệch phải và ngoại lệ) giữa `gia_ty` với `dien_tich_m2`, `mat_tien_m`, `duong_vao_m`, `so_tang` thay vì chỉ dùng Pearson. |
| **Pháp lý & Nội thất (`phap_ly_nhom`, `noi_that_nhom`)** | Đã giữ nhóm `Chưa rõ` theo MNAR + OHE (5 nhóm pháp lý, 4 nhóm nội thất) + `phap_ly_missing`, `noi_that_missing` | Có Sổ hồng/Sổ đỏ tạo phần bù giá thực chất tại TP.HCM (Kim, 2004; Bui et al., 2024); tín hiệu thiếu/mơ hồ trong tin rao mang thông tin bất cân xứng (Truong & Nguyen, 2026). | **Điểm mạnh của TV1 cần nhấn mạnh trong báo cáo:** Việc giữ lại nhóm `Chưa rõ` và 2 cờ `*_missing` (thay vì xóa dòng hay gộp bừa) có cơ sở thực nghiệm vững chắc từ đặc thù minh bạch thông tin thị trường TP.HCM. |
| **Loại hình & Tín hiệu tin (`loai_bds`, `loai_tin_ord`)** | OHE 4 loại (`Nhà riêng`, `Nhà mặt phố`, `Biệt thự liền kề`, `Shophouse`); Ordinal 0–3 cho `loai_tin_ord` | Bui et al. (2024) xác nhận khác biệt giá mang tính cấu trúc giữa nhà phố/biệt thự và các loại hình khác; Nguyen & Truong (2025) cho thấy tín hiệu tin rao ảnh hưởng hành vi định giá. | **TV2 & TV3:** Kiểm định ANOVA theo `loai_bds` và `loai_tin_ord`; kiểm tra xem `Nhà mặt phố` vs `Nhà riêng` có tạo tương tác phi tuyến với `dien_tich_m2` (gợi ý dùng `PolynomialFeatures` bậc 2 hoặc XGBoost/RF). |
| **Chuẩn mô hình DS111 (Truyền thống -> Hộp đen)** | Yêu cầu bắt buộc: Simple/Multivariable/Poly Regression -> RF/XGBoost *double check* | Các thực nghiệm tại TP.HCM chứng minh OLS/MLR giải thích xu hướng tuyến tính cơ bản ($R^2 \approx 0.60$), nhưng RF và XGBoost vượt trội khi xử lý phi tuyến và tương tác vùng (`R² = 0.62–0.77`) (Ha et al., 2025; Trần Thị Thanh Thảo, 2026). | **TV3:** Thiết kế thực nghiệm phân tầng đúng chuẩn [project_requirements.md](file:///d:/Workspace/DS111%20Ph%C3%A2n%20t%C3%ADch%20d%E1%BB%AF%20li%E1%BB%87u/PTDL_11-2026/docs/project_requirements.md): Baseline (Simple/Multiple/Polynomial Regression trong `Pipeline` với `StandardScaler`/`RobustScaler`) $\rightarrow$ *Double check* bằng `RandomForestRegressor` và `XGBRegressor` cùng 5-fold CV (hoặc Spatial/District-grouped CV để tránh rò rỉ vị trí), so sánh bằng MSE, $R^2$ và Distribution Plot ($y$ vs $\hat{y}$). |

---

## 5. Đoạn Tổng Quan Ngắn Gợi Ý Cho Báo Cáo DS111 ([Template_DS111.docx](file:///d:/Workspace/DS111%20Ph%C3%A2n%20t%C3%ADch%20d%E1%BB%AF%20li%E1%BB%87u/PTDL_11-2026/docs/templates/Template_DS111.docx))

> [!TIP]
> Có thể lồng ghép trực tiếp đoạn văn súc tích dưới đây vào đầu mục **PHƯƠNG PHÁP PHÂN TÍCH** (hoặc rút gọn vào phần **GIỚI THIỆU**) để đảm bảo không vượt giới hạn 5–10 trang và không dùng gạch đầu dòng:

*Trong các nghiên cứu định giá bất động sản tại Thành phố Hồ Chí Minh, giá rao bán từ các nền tảng trực tuyến được chứng minh là chỉ báo dẫn dắt đáng tin cậy trong bối cảnh dữ liệu giao dịch công chứng còn hạn chế [1], đồng thời chịu tác động mạnh từ cấu trúc thể chế quyền sử dụng đất, tình trạng pháp lý sổ hồng/sổ đỏ [2], [3] và độ rộng đường tiếp cận phía trước nhà [4]. Tuy nhiên, phần lớn các công trình kinh tế lượng truyền thống dựa trên mô hình Hedonic tuyến tính thường gặp hạn chế trước mối quan hệ phi tuyến, tự tương quan không gian giữa các khu vực nội đô – vùng ven [5], [6] và độ lệch phân phối giá nhà đất [7]. Trước thực tế đó, các thực nghiệm gần đây tại TP. Hồ Chí Minh cho thấy những thuật toán học máy tập hợp như Random Forest và XGBoost cải thiện rõ rệt sai số dự báo so với hồi quy tuyến tính thuần túy, đặc biệt khi kết hợp với phân tích giải thích mô hình và xử lý chuẩn xác đặc trưng vị trí theo quận/phường [7], [8]. Kế thừa nền tảng này, đồ án kết hợp có hệ thống giữa hồi quy truyền thống (đơn biến, đa biến, đa thức) làm mô hình cơ sở diễn giải và các mô hình học máy phi tuyến (Random Forest, XGBoost) để kiểm chứng chéo trên bộ dữ liệu nhà đất tự thu thập tại TP. Hồ Chí Minh.*

---

## 6. Danh Sách Tài Liệu Tham Khảo (`[TLTK]`)

### 6.1. Định dạng chuẩn theo `Template_DS111.docx`
*(Quy cách yêu cầu trong Template: `Họ và tên tác giả 1, Họ và tên tác giả 2, …, Tên bài tham khảo, năm.` — không trích dẫn blog, Wikipedia, mạng xã hội)*

[1] Nam Bui, Le Wen, Basil Sharp, House Prices and Flood Risk Exposure: An Integration of Hedonic Property Model and Spatial Econometric Analysis, 2024.

[2] Annette Miae Kim, A Market Without the ‘Right’ Property Rights: Ho Chi Minh City, Vietnam’s Newly-Emerged Private Real Estate Market, 2004.

[3] Truong Thien Thu, Ranjith Perera, Consequences of the two-price system for land in the land and housing market in Ho Chi Minh City, Vietnam, 2011.

[4] Nguyễn Thị Hồng Thu, Giá trị kinh tế của vỉa hè tại Thành phố Hồ Chí Minh, 2020.

[5] Doan Nguyen, Thu Hong Thi Nguyen, The external impacts of historic landmarks and buildings on townhouse prices in Vietnam, 2021.

[6] Hai Minh Nguyen, The role of public transportation in shaping urban property values: A case study of Thu Duc City, Vietnam, 2026.

[7] Minh-Thang Ha, Thi-Cham Nguyen, Thanh-Huyen Pham, Van-Hau Nguyen, Using Machine Learning Regression Algorithms to Predict House Prices in Vietnam, 2025.

[8] Trần Thị Thanh Thảo, Định giá bất động sản tại TP. Hồ Chí Minh trên cơ sở ngôn ngữ: Bằng chứng từ mô hình TF-IDF, PhoBERT, XGBOOST và SHAP, 2026.

[9] Hiep Thanh Truong, Hong Thi Bich Nguyen, When Discounts Fail to Clear: Price–Liquidity Divergence and Selective Shadow Costs in an Opaque Housing Market, 2026.

[10] Hong Thi Bich Nguyen, Hiep Thanh Truong, Impact of Asking Price Signals on House Buyer Behavior: Evidence from Ho Chi Minh City, 2025.

[11] Hiep Thanh Truong, Hong Thi Bich Nguyen, Heterogeneous buyers and relative negotiation advantage: how ambiguous price signals reshape transaction outcomes in opaque markets, 2026.

[12] Hong Thi Bich Nguyen, Norman G. Miller, Nam Khanh Pham, Hiep Thanh Truong, Flood risk and buyer search behavior in Ho Chi Minh City, 2022.

[13] Nhung Thi Nguyen, Lan Hoang Mai Nguyen, Quyen Do, Linh Khanh Luu, Determinants of apartment price volatility in Vietnam: a comparison between Hanoi and Ho Chi Minh City, 2025.

[14] Tran Thi Thu Thuy, L. B. Le, L. N. Q. Anh, T. M. Hy, What drives appraisal adjustments in residential valuation? Paired evidence from Ho Chi Minh City, 2026.

[15] Huynh Trong Tran, Tuan Minh Ha, Hoang Nam Nguyen, Quynh Phuong Nguyen, Tung Tran Nguyen Doan, Jenny Kyunghwa Chung, Binh Thanh Nguyen, Real Estate Pricing Prediction Based on Advertising Information, 2024.

### 6.2. Phụ lục đối chiếu DOI, URL gốc & Minh chứng xếp hạng (Dùng khi bảo vệ)

| STT | Tạp chí / Hội nghị | Nhà xuất bản | Minh chứng xếp hạng (SJR 2025) | DOI / Liên kết xác minh |
| :---: | :--- | :--- | :--- | :--- |
| [1] | *The Journal of Real Estate Finance and Economics*, 69, 100–131 | Springer | **Q1** (SJR 0.882, #37/293 Urban Studies) | https://doi.org/10.1007/s11146-022-09930-z |
| [2] | *Economics of Transition*, 12(2), 275–305 | Wiley | **Q2** (SJR 0.426 — *ETIC*) | https://eml.berkeley.edu/~webfac/groland/e261_f04/kim.pdf |
| [3] | *Habitat International*, 35(1), 30–39 | Elsevier | **Q1** (SJR 1.892, #5/293 Urban Studies) | https://doi.org/10.1016/j.habitatint.2010.03.005 |
| [4] | *Tạp chí KH ĐH Mở TP.HCM - Kinh tế & QTKD*, 15(1), 88–100 | ĐH Mở TP.HCM | ACI, DOAJ, HĐGSNN (0–1,0 điểm) | https://doi.org/10.46223/HCMCOUJS.econ.vi.15.1.255.2020 |
| [5] | *Int. J. Housing Markets and Analysis*, 14(5), 1092–1110 | Emerald | **Q2** (SJR 0.398) | https://doi.org/10.1108/IJHMA-08-2020-0104 |
| [6] | *Real Estate Management and Valuation*, 34(1), 16–31 | Sciendo (De Gruyter) | **Q3** (SJR 0.225) | https://doi.org/10.2478/remav-2026-0002 |
| [7] | *International Real Estate Review*, 28(4), 505–527 | GSSI | **Q4** (SJR 0.139) | https://www.gssinst.org/irer/wp-content/uploads/2026/01/vol28_no4_3-MS24082701-Predicting-House-Prices-Nyugen.pdf |
| [8] | *Chuyên trang Nghiên cứu Kinh tế - Tài chính* (e-ISSN 3093-334X) | Bộ Tài chính | Tạp chí chuyên ngành Việt Nam | https://nghiencuu.tapchikinhtetaichinh.vn/dinh-gia-bat-dong-san-tai-tp-ho-chi-minh-tren-co-so-ngon-ngu-bang-chung-tu-mo-hinh-tf-idf-phobert-xgboost-va-shap-164897.html |
| [9] | *Journal of Real Estate Literature* (Ahead-of-print) | Taylor & Francis | **Q2** (SJR 0.367) | https://doi.org/10.1080/09277544.2026.2740376 |
| [10] | *Journal of Real Estate Literature*, 33(1), 24–39 | Taylor & Francis | **Q2** (SJR 0.367) | https://doi.org/10.1080/09277544.2024.2426336 |
| [11] | *Int. J. Housing Markets and Analysis* (Ahead-of-print) | Emerald | **Q2** (SJR 0.398) | https://doi.org/10.1108/IJHMA-01-2026-0009 |
| [12] | *Int. J. Housing Markets and Analysis*, 15(4), 895–909 | Emerald | **Q2** (SJR 0.398) | https://doi.org/10.1108/IJHMA-05-2021-0060 |
| [13] | *Int. J. Housing Markets and Analysis*, 18(1), 249–271 | Emerald | **Q2** (SJR 0.398) | https://doi.org/10.1108/IJHMA-06-2023-0081 |
| [14] | *Property Management* (Ahead-of-print) | Emerald | **Q3** (SJR 0.346) | https://doi.org/10.1108/PM-03-2026-0058 |
| [15] | *2024 16th IEEE Int. Conf. on Knowledge & System Engineering (KSE)*, pp. 01–06 | IEEE | Hội nghị IEEE (chỉ mục Scopus) | https://doi.org/10.1109/KSE63888.2024.11063561 |
