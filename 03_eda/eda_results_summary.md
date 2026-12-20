# Báo Cáo Kết Quả EDA Sau Tiền Xử Lý (`03_eda`)

> **Lưu ý lịch sử:** Báo cáo tóm tắt dưới đây chạy trên bản cũ `clean_listings.csv` (`22` quận, đã điền median) và `eda_feature_selection.ipynb` (**đã xóa**). Bản EDA chính thức hiện hành là [EDA_beforeImpute.ipynb](./EDA_beforeImpute.ipynb) (tách module [eda_stats.py](./eda_stats.py), [eda_plots.py](./eda_plots.py)) trên `data_clean_notImpute.csv` (`24` quận, chưa điền ML).

- **Người thực hiện notebook:** Đoàn Hải Long (`DoanLong <doanhailong8197@gmail.com>`)
- **Mã nguồn đối chiếu:** [eda_feature_selection.ipynb](./eda_feature_selection.ipynb) (commit `6d03fcd`, `eefa858`)
- **Dữ liệu đầu vào:** [clean_listings.csv](../data/processed/clean_listings.csv) (`1.839` dòng x `54` cột)
- **Dữ liệu đầu ra:** [selected_features.csv](../data/features/selected_features.csv) (`1.839` dòng x `35` cột)

---

## Tóm Tắt Insight Trọng Tâm (Rút Trích Từ Số Liệu)

Các nhận định dưới đây được rút trích trực tiếp từ thống kê mô tả, bảng chéo và kiểm định giả thuyết trên `1.839` bản ghi của [clean_listings.csv](../data/processed/clean_listings.csv).

### A. Insight Thị Trường & Phân Khúc BĐS TP.HCM
1. **Phân hóa giá cực lệch phải — `10.44%` căn siêu sang kéo trung bình gấp đôi trung vị:**
   - **Số liệu:** `65.52%` nguồn cung (`1.205 / 1.839` căn) nằm ở mức `<= 20` tỷ (`42.09%` hay `774` căn `<= 10` tỷ). Ngược lại, `192` căn vượt ngưỡng trên IQR (`> 58.90` tỷ, `10.44%`, trong đó `78` căn `>= 100` tỷ và đỉnh `1.200` tỷ) kéo `mean = 27.66` tỷ lên gấp **`2.05` lần** `median = 13.50` tỷ (`Skewness = +9.8715`, `Kurtosis = 168.5611`).
   - **Hàm ý:** Cần dùng **trung vị (Median)** để phản ánh mặt bằng giá thị trường trên Dashboard và chuyển mục tiêu sang thang log khi huấn luyện mô hình.
2. **`loai_bds` là yếu tố phân loại định hình giá mạnh nhất ($\eta^2 = 36.18\%$):**
   - **Số liệu:** `Welch_F = 361.02`, `Kruskal_H = 753.83` (`p = 0.0000`). Nhóm `Nhà riêng` (`885` căn, `48.12%`) có trung vị **`7.60` tỷ** (diện tích `64.0 m²`, hẻm/đường vào `6.0 m`, đơn giá `122.93` triệu/m²), thấp hơn **`3.1 – 3.5` lần** so với `Nhà mặt phố` (`553` căn, `23.90` tỷ, `193.75` tr/m²), `Shophouse` (`43` căn, `25.50` tỷ, `203.03` tr/m²) và `Biệt thự liền kề` (`358` căn, `26.25` tỷ, `147.5 m²`, `167.87` tr/m²).
   - **Hàm ý:** Phân loại bất động sản phải được giữ làm trục phân tầng cốt lõi trong cả phân tích mô tả lẫn mô hình dự đoán.
3. **Phân tầng địa lý `quan_huyen` ($\eta^2 = 18.81\%$) — Tách biệt "Giá tổng" và "Đơn giá (`triệu/m²`)":**
   - **Số liệu:** `Welch_F = 22.09`, `Kruskal_H = 354.69` (`p = 0.0000`). Nếu nhìn tổng giá, `Quận 4` thấp nhất (`5.70` tỷ), nhưng đơn giá `Quận 4` đạt **`151.79` tr/m²** (do diện tích nhỏ nhất TP.HCM: median `48.0 m²`). Trong khi đó, đơn giá `Quận 1` đạt **`370.73` tr/m²** — gấp **`20.2` lần** `Huyện Củ Chi` (`18.36` tr/m²) và **`7.1` lần** `Huyện Hóc Môn` (`52.57` tr/m²). Về nguồn cung, `TP. Thủ Đức` áp đảo với **`28.00%`** toàn tập (`515 / 1.839` căn, median `18.00` tỷ, `137.14` tr/m²).
   - **Hàm ý:** Vị trí đóng vai trò quyết định nhưng tên quận thô chưa phản ánh độ phân hóa nội bộ trong cùng một quận (như TP. Thủ Đức), gợi ý bổ sung đặc trưng khoảng cách vi mô (`spatial_features.py`).
4. **Nghịch lý ở `phap_ly_nhom`, `noi_that_nhom` và `loai_tin_chuan` ($\eta^2 < 2\%$) do hiệu ứng nhiễu phân khúc:**
   - **Số liệu:** Cả 3 biến đều có `p < 0.001` nhưng mức tác động nhỏ ($\eta^2 = 0.0118 – 0.0172$). Trên số liệu thô, `Hợp đồng mua bán` (`20.40` tỷ) và `Đang chờ sổ` (`21.50` tỷ) cao hơn `Sổ đỏ/Sổ hồng` (`12.50` tỷ); `Không nội thất/Thô` (`24.00` tỷ) cao hơn `Đầy đủ` (`11.50` tỷ). Nguyên nhân do bảng chéo: **`87.7%` `Hợp đồng mua bán`**, **`64.3%` `Đang chờ sổ`** và **`56.2%` `Không nội thất/Thô`** rơi vào phân khúc **`Biệt thự liền kề`** dự án mới bàn giao thô, còn `51.7%` `Sổ đỏ/Sổ hồng` là `Nhà riêng`. Tương tự, `Tin VIP Kim Cương` chỉ có `16` mẫu (`0.87%`, median `10.50` tỷ) còn `Tin thường` chiếm **`89.56%`** (`1.647` mẫu).
   - **Hàm ý:** Không diễn giải nhân quả trực tiếp từ pháp lý hay nội thất khi chưa kiểm soát đồng thời `loai_bds` và `quan_huyen`.

### B. Insight Kỹ Thuật Cho Tiền Xử Lý & Mô Hình Hóa
5. **Biến đổi Log-Log chuẩn hóa mạnh mục tiêu và tuyến tính hóa quan hệ kích thước – giá:**
   - **Số liệu:** `Log_gia_ty = np.log1p(gia_ty)` kéo Skewness từ `9.8715` xuống **`0.8305`**. Trên thang `Log-Log`, tương quan tuyến tính Pearson của `Log_dien_tich_m2` đạt **`+0.7915`** (tăng mạnh so với `+0.5436` ở thang gốc) và `Log_duong_vao_m` đạt **`+0.6052`** (so với `+0.3020`).
   - **Hàm ý:** Bắt buộc dự đoán trên `Log_gia_ty` (thay vì `gia_ty` gốc) và cân nhắc biến đổi `log1p`/đa thức cho các biến kích thước, khoảng cách.
6. **Dữ liệu khuyết là tín hiệu phân khúc thực sự (MNAR — Missing Not At Random):**
   - **Số liệu:** Các cờ `so_phong_ngu_missing` (`r = +0.3260` với `Log_gia_ty`) và `so_wc_missing` (`+0.3056`) có tương quan dương đáng kể. Nhóm **bỏ trống `Số phòng ngủ`** (`n = 513`) có trung vị **`24.00` tỷ** (`120.0 m²`), cao gấp **`2.42` lần** nhóm khai báo đủ (`9.90` tỷ, `81.75 m²`); `so_wc_missing = 1` (`n = 584`) đạt **`23.00` tỷ** vs **`9.80` tỷ**; `duong_vao_m_missing = 1` (`n = 798`) đạt **`17.92` tỷ** vs **`10.50` tỷ**. Theo bảng chéo, **`83.84%` `Nhà riêng`** ghi rõ số phòng ngủ, trong khi **`48.84%` `Shophouse`**, **`39.06%` `Nhà mặt phố`** và **`37.15%` `Biệt thự liền kề`** thường bỏ trống (bán theo mặt bằng/nhà thô).
   - **Hàm ý:** Việc giữ các cờ `*_missing` sau khi điền median là hoàn toàn chính xác vì cờ khuyết phản ánh trực tiếp phân khúc tài sản giá trị cao.
7. **Đa cộng tuyến nội tại & Phân bố thời gian dồn cuối kỳ:**
   - **Số liệu:** `so_phong_ngu` <-> `so_wc` tương quan rất cao (`Pearson = +0.8988`, `Spearman = +0.7651`); `phap_ly_missing` == `phap_ly_nhom_Chưa rõ` và `noi_that_missing` == `noi_that_nhom_Chưa rõ` trùng `100%` (`r = +1.0000`). Ngoài ra, **`56.33%`** dữ liệu (`1.036 / 1.839` tin) có `ngay_dang` tập trung trong 3 ngày `06–08/11/2026`.
   - **Hàm ý:** Không được đưa cả `so_phong_ngu` lẫn `so_wc` cùng các cờ missing trùng One-Hot vào hồi quy tuyến tính nếu không kiểm soát VIF (đây là cơ sở hình thành option `v2_no_wc` trong `feature_selector.py` với `Max VIF = 2.41`), đồng thời tránh coi mẫu này là chuỗi thời gian dài hạn.

---

## 1. Thăm dò cấu trúc & Làm sạch bổ sung trước EDA

1. **Đọc dữ liệu & chuyển kiểu thời gian:**
   - Bộ dữ liệu đầu vào gồm `1.839` bản ghi x `54` cột (toàn bộ cột sạch không còn `NaN`, chỉ các cột thô gốc `Mặt tiền`, `Đường vào`, `Số phòng ngủ`, `Số phòng tắm, vệ sinh`, `Số tầng`, `Pháp lý`, `Nội thất` còn giữ giá trị khuyết để đối chiếu).
   - Chuyển đổi `ngay_dang` và `ngay_het_han` sang `datetime64[ns]` (`dayfirst=True`, `format="mixed"`), ghi nhận `0` giá trị lỗi `NaT`.
2. **Loại bỏ cột thô đợt 1 (`11` cột):**
   - Loại: `Link`, `Tiêu đề`, `Mặt tiền`, `Đường vào`, `Số phòng ngủ`, `Số phòng tắm, vệ sinh`, `Số tầng`, `Pháp lý`, `Ngày đăng`, `Diện tích`, `Khoảng giá` -> còn `43` cột (`16` định lượng, `27` định tính).
3. **Phân loại biến theo thang đo (`5` nhóm):**
   - **Định lượng rời rạc (`3` cột):** `so_phong_ngu`, `so_wc`, `so_tang`.
   - **Định lượng liên tục (`6` cột):** `dien_tich_m2`, `gia_ty`, `mat_tien_m`, `duong_vao_m`, `Latitude`, `Longitude`.
   - **Định tính có thứ tự (`2` cột):** `loai_tin_chuan`, `loai_tin_ord`.
   - **Thời gian (`2` cột):** `ngay_dang`, `ngay_het_han`.
   - **Định tính danh nghĩa & cờ nhị phân (`30` cột):** `Mã tin`, `Địa chỉ`, `Nội thất`, `Ngày hết hạn`, `Loại tin`, `Mô tả`, `quan_huyen`, `loai_bds`, `phap_ly_nhom`, `noi_that_nhom`, `7` cờ `*_missing` và `13` cột One-Hot.

![Phân phối biến định lượng rời rạc](./figures/01_discrete_distributions.png)

![Phân phối biến định lượng liên tục](./figures/02_continuous_distributions.png)

![Tần suất các biến định tính](./figures/03_categorical_countplots.png)

![Phân bố tin đăng theo ngày đăng](./figures/04_ngay_dang_timeline.png)

---

## 2. Phân tích đơn biến & Thống kê mô tả

### 2.1. Biến mục tiêu (`gia_ty` và `Log_gia_ty`)
- **`gia_ty` (tỷ VNĐ):** `count = 1.839`, `mean = 27.664`, `std = 52.148`, `min = 0.950`, `Q1 = 7.400`, `median = 13.500`, `Q3 = 28.000`, `max = 1200.000`, `IQR = 20.600`.
- **Độ lệch & độ nhọn:** `Skewness = 9.8715`, `Kurtosis = 168.5611`, `missing = 0`.
- **Biến đổi logarit (`Log_gia_ty = np.log1p(gia_ty)`):** Skewness giảm mạnh từ `9.8715` xuống **`0.8305`**.
- **Nhận xét:** Biến mục tiêu lệch phải rất nặng, tồn tại nhiều ngoại lệ giá cao nhưng hợp lý với đặc thù nhà mặt phố trung tâm và biệt thự diện tích lớn.

![Phân phối và Boxplot biến mục tiêu gia_ty](./figures/05_target_gia_ty_distribution.png)

### 2.2. Các biến định lượng chính (`Cell 13` & `Cell 18`)

| Biến | Mean | Std | Min | Q1 (25%) | Median (50%) | Q3 (75%) | Max | IQR | Skewness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dien_tich_m2` | `139.172` | `178.289` | `8.000` | `60.000` | `90.400` | `150.000` | `3000.000` | `90.000` | `+7.0483` |
| `gia_ty` *(Target)* | `27.664` | `52.148` | `0.950` | `7.400` | `13.500` | `28.000` | `1200.000` | `20.600` | `+9.8715` |
| `mat_tien_m` | `6.492` | `4.551` | `2.000` | `4.550` | `5.000` | `7.000` | `62.000` | `2.450` | `+5.6600` |
| `duong_vao_m` | `11.840` | `7.747` | `1.000` | `6.000` | `10.000` | `16.000` | `62.000` | `10.000` | `+2.1590` |
| `so_phong_ngu` | `4.688` | `3.972` | `1.000` | `4.000` | `4.000` | `5.000` | `70.000` | `1.000` | `+6.4313` |
| `so_wc` | `4.816` | `3.790` | `1.000` | `3.000` | `5.000` | `5.000` | `70.000` | `2.000` | `+6.6342` |
| `so_tang` | `3.551` | `1.460` | `1.000` | `3.000` | `3.000` | `4.000` | `14.000` | `1.000` | `+1.0499` |
| `Latitude` | `10.791` | `0.057` | `10.386` | `10.765` | `10.795` | `10.829` | `10.985` | `0.064` | `-2.3378` |
| `Longitude` | `106.700` | `0.063` | `106.485` | `106.656` | `106.694` | `106.736` | `107.110` | `0.080` | `+0.5709` |

- **Điểm nổi bật về tần suất rời rạc:** `so_phong_ngu = 4` chiếm `934 / 1.839` (`50.79%`), `so_wc = 5` chiếm `646` dòng (`35.13%`), `so_tang` tập trung ở `3` tầng (`550`) và `4` tầng (`526`). Tất cả các biến kích thước/cấu trúc đều bị **lệch phải**.

![Histogram toàn bộ các biến số](./figures/06_numeric_all_histograms.png)

![Boxplot toàn bộ các biến số](./figures/07_numeric_all_boxplots.png)

### 2.3. Các biến định tính (`Cell 20`)

| Biến phân loại | Số nhóm (`unique`) | Nhãn phổ biến nhất (`top`) | Tần suất (`freq`) | Tỷ lệ (`top_pct`) | Thiếu (%) |
| :--- | :---: | :--- | ---: | ---: | ---: |
| `loai_tin_chuan` / `Loại tin` | `4` | `Tin thường` | `1.647` | `89.56%` | `0.00%` |
| `phap_ly_nhom` | `5` | `Sổ đỏ/Sổ hồng` | `1.541` | `83.80%` | `0.00%` |
| `loai_bds` | `4` | `Nhà riêng` | `885` | `48.12%` | `0.00%` |
| `noi_that_nhom` | `4` | `Chưa rõ` | `875` | `47.58%` | `0.00%` |
| `quan_huyen` | `22` | `Thành phố Thủ Đức` | `515` | `28.00%` | `0.00%` |
| `ngay_dang` | `31` | `2026-11-07` | `498` | `27.08%` | `0.00%` |
| `ngay_het_han` | `35` | `2026-11-22` | `473` | `25.72%` | `0.00%` |
| `Nội thất` *(thô)* | `74` | `Đầy đủ` | `482` | `26.21%` | `47.58%` |

- **Nhận xét:** Mất cân bằng nhãn nặng ở `Loại tin` (`Tin thường` chiếm `89.56%`) và `phap_ly_nhom` (`Sổ đỏ/Sổ hồng` chiếm `83.80%`).

![Tần suất các biến phân loại có số nhóm <= 15](./figures/08_categorical_low_card_countplots.png)

---

## 3. Phân tích tương quan đa biến

Do dữ liệu chứa nhiều outlier làm giảm độ tin cậy của Pearson tuyến tính trên giá gốc, notebook ưu tiên **Spearman** khi đánh giá với `gia_ty`, sau đó đánh giá lại **Pearson & Spearman trên `Log_gia_ty`** và kiểm tra quan hệ **Log-Log (`np.log1p`)**.

### 3.1. Tương quan với `gia_ty` gốc và `Log_gia_ty` (Top biến nổi bật)

| Biến đặc trưng | `Pearson (gia_ty)` | `Spearman (gia_ty)` | `Pearson (Log_gia_ty)` | `Spearman (Log_gia_ty)` |
| :--- | ---: | ---: | ---: | ---: |
| `dien_tich_m2` | **`+0.5436`** | **`+0.7823`** | `+0.5937` | **`+0.7823`** |
| `loai_bds_Nhà riêng` | `-0.3194` | `-0.6382` | **`-0.5992`** | `-0.6382` |
| `duong_vao_m` | `+0.3020` | `+0.6573` | `+0.5180` | `+0.6573` |
| `mat_tien_m` | `+0.3337` | `+0.5809` | `+0.3964` | `+0.5809` |
| `so_tang` | `+0.3261` | `+0.3659` | `+0.4065` | `+0.3659` |
| `loai_bds_Nhà mặt phố` | `+0.2249` | `+0.3770` | `+0.3672` | `+0.3770` |
| `so_wc` | `+0.1601` | `+0.5172` | `+0.3089` | `+0.5172` |
| `so_phong_ngu_missing` | `+0.1943` | `+0.3377` | `+0.3260` | `+0.3377` |
| `loai_bds_Biệt thự liền kề` | `+0.1422` | `+0.3443` | `+0.3137` | `+0.3443` |
| `so_wc_missing` | `+0.1733` | `+0.3212` | `+0.3056` | `+0.3212` |
| `so_phong_ngu` | `+0.1171` | `+0.4239` | `+0.2539` | `+0.4239` |
| `Longitude` | `+0.0764` | `+0.2426` | `+0.2002` | `+0.2426` |
| `duong_vao_m_missing` | `+0.1177` | `+0.1786` | `+0.1857` | `+0.1786` |
| `phap_ly_nhom_Sổ đỏ/Sổ hồng` | `-0.0666` | `-0.1274` | `-0.1175` | `-0.1274` |
| `noi_that_nhom_Chưa rõ` / `noi_that_missing` | `+0.0610` | `+0.0784` | `+0.0814` | `+0.0784` |
| `loai_tin_ord` | `+0.0250` | `+0.0872` | `+0.0525` | `+0.0872` |
| `Latitude` | `-0.0261` | `-0.0561` | `-0.0490` | `-0.0561` |

- Lưu ý trong bảng tương quan: `phap_ly_missing` và `phap_ly_nhom_Chưa rõ` có hệ số trùng khít tuyệt đối (`+0.109767` với `Log_gia_ty`); tương tự giữa `noi_that_missing` và `noi_that_nhom_Chưa rõ` (`+0.081372`).

![Ma trận tương quan Pearson với gia_ty](./figures/09_corr_pearson_gia_ty.png)

![Ma trận tương quan Spearman với gia_ty](./figures/10_corr_spearman_gia_ty.png)

![Ma trận tương quan Pearson với Log_gia_ty](./figures/11_corr_pearson_log_gia_ty.png)

![Ma trận tương quan Spearman với Log_gia_ty](./figures/12_corr_spearman_log_gia_ty.png)

### 3.2. Hiệu quả biến đổi Log-Log (`np.log1p`) trên 5 biến số mạnh
Khi lấy `log1p(x)` đối chiếu với `Log_gia_ty` (Cell 30 & Cell 31), quan hệ phi tuyến cong bậc 2 chuyển rõ sang tuyến tính hơn trên các biến kích thước:

| Biến | `Spearman (x vs gia_ty)` | `Pearson (log1p(x) vs Log_gia_ty)` | Mức tương quan tuyến tính Log-Log với `Log_gia_ty` |
| :--- | ---: | ---: | :--- |
| `dien_tich_m2` | `0.7823` | **`0.7915`** | Rất mạnh (`Log_dien_tich_m2`) |
| `duong_vao_m` | `0.6573` | **`0.6052`** | Mạnh (`Log_duong_vao_m`) |
| `mat_tien_m` | `0.5809` | **`0.5242`** | Khá (`Log_mat_tien_m`) |
| `so_wc` | `0.5172` | `0.4271` | Trung bình (`Log_so_wc`) |
| `so_phong_ngu` | `0.4239` | `0.3485` | Trung bình yếu (`Log_so_phong_ngu`) |
| `so_tang` *(Cell 30)* | `0.3659` | `0.3612` | Trung bình yếu (`Log_so_tang`) |

- Kết luận tại Cell 32 của notebook: Trên thang gốc chưa log-x, các biến đơn lẻ chưa có quan hệ tuyến tính thật sự mạnh với biến mục tiêu (phải kết hợp logarit hóa hoặc biến phi tuyến).

![Ma trận tương quan Pearson Log-Log](./figures/13_corr_pearson_log_log.png)

![So sánh hồi quy bậc 2 và Log-Log cho 5 biến mạnh](./figures/14_regplot_quad_vs_loglog.png)

---

## 4. Kiểm định giả định ANOVA, Welch ANOVA & Kruskal-Wallis

### 4.1. Kiểm tra điều kiện Classic One-Way ANOVA (`Shapiro-Wilk` & `Levene`)
Kiểm tra trên **cả 2 biến mục tiêu (`gia_ty` và `Log_gia_ty`)** cho kết quả **`0` biến định tính nào đáp ứng đồng thời hai giả định** (toàn bộ `Shapiro_Min_p = 0.0` -> `Normality_Pass = False`):

| Biến kiểm tra | Nhóm gốc / kiểm định | `Levene_p` (`gia_ty`) | `Equal_Var` (`gia_ty`) | `Levene_p` (`Log_gia_ty`) | `Equal_Var` (`Log_gia_ty`) | Đạt Classic ANOVA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `quan_huyen` | `22 / 22` | `0.0000` | `False` | `0.0000` | `False` | `False` |
| `loai_bds` | `4 / 4` | `0.0000` | `False` | `0.0000` | `False` | `False` |
| `phap_ly_nhom` | `5 / 5` | `0.1304` | `True` | `0.0011` | `False` | `False` |
| `noi_that_nhom` | `4 / 4` | `0.0328` | `False` | `0.0013` | `False` | `False` |
| `loai_tin_chuan` | `4 / 4` | `0.2277` | `True` | `0.3039` | `True` | `False` |

*(Các cột còn lại như `Nội thất` thô, `Địa chỉ`, `Ngày hết hạn`, `ngay_dang`, `ngay_het_han`, `Mô tả`, `Loại tin` đều không đạt chuẩn Shapiro-Wilk.)*

### 4.2. Kết quả Welch ANOVA, Kruskal-Wallis & Eta-Squared ($\eta^2$) trên `Log_gia_ty` (`Cell 39`)

| Biến phân loại | Số nhóm (`Groups`) | `Welch_F` | `Welch_p` | `Kruskal_H` | `Kruskal_p` | `Eta_Squared` ($\eta^2$) | Mức tác động (`Impact`) |
| :--- | :---: | ---: | :---: | ---: | :---: | ---: | :--- |
| **`loai_bds`** | `4` | **`361.02`** | `0.0000` | **`753.83`** | `0.0000` | **`0.3618`** | **Mạnh** |
| **`quan_huyen`** | `22` | **`22.09`** | `0.0000` | **`354.69`** | `0.0000` | **`0.1881`** | **Mạnh** |
| `phap_ly_nhom` | `5` | `7.44` | `0.0002` | `36.54` | `0.0000` | `0.0172` | Nhỏ |
| `noi_that_nhom` | `4` | `10.42` | `0.0000` | `36.40` | `0.0000` | `0.0157` | Nhỏ |
| `loai_tin_chuan` | `4` | `7.45` | `0.0003` | `22.42` | `0.0001` | `0.0118` | Nhỏ |

- **Kết luận thống kê:** Cả 5 biến phân loại đều có sự khác biệt có ý nghĩa thống kê (`p < 0.001`), nhưng **`loai_bds`** ($\eta^2 = 36.18\%$) và **`quan_huyen`** ($\eta^2 = 18.81\%$) là 2 yếu tố phân loại giải thích biến động giá nhà mạnh nhất.

### 4.3. So sánh trung vị `gia_ty` & `Log_gia_ty` theo nhóm (`Cell 40` & `Cell 41`)
- **Theo `loai_bds`:**
  - `Biệt thự liền kề` (`n=358`): trung vị `26.25` tỷ (`Log = 3.3050`), trung bình `42.74` tỷ.
  - `Shophouse` (`n=43`): trung vị `25.50` tỷ (`Log = 3.2771`), trung bình `27.96` tỷ.
  - `Nhà mặt phố` (`n=553`): trung vị `23.90` tỷ (`Log = 3.2149`), trung bình `45.55` tỷ.
  - `Nhà riêng` (`n=885`): trung vị **`7.60`** tỷ (`Log = 2.1518`), trung bình `10.38` tỷ — chênh lệch rất lớn so với 3 nhóm trên.
- **Theo `quan_huyen` (`22` đơn vị hành chính):**
  - **Nhóm dẫn đầu:** `Quận 1` (`n=92`, median `40.00` tỷ / `Log=3.7136`), `Quận 3` (`n=53`, `24.00` tỷ), `Quận 5` (`n=22`, `22.00` tỷ), `Quận 10` (`n=63`, `19.50` tỷ), `Thành phố Thủ Đức` (`n=515`, `18.00` tỷ), `Quận 7` (`n=161`, `16.90` tỷ).
  - **Nhóm thấp nhất:** `Quận 4` (`n=9`, median `5.70` tỷ / `Log=1.9021`), `Huyện Hóc Môn` (`n=26`, `6.04` tỷ), `Quận 12` (`n=86`, `6.985` tỷ), `Huyện Củ Chi` (`n=5`, `7.00` tỷ), `Quận 8` (`n=29`, `7.28` tỷ), `Quận Bình Tân` (`n=104`, `7.40` tỷ).
- **Theo `phap_ly_nhom`, `noi_that_nhom`, `loai_tin_chuan`:**
  - `phap_ly_nhom`: `Đang chờ sổ` (`21.50` tỷ) và `Hợp đồng mua bán` (`20.40` tỷ) thường thuộc dự án mới/biệt thự khu đô thị; `Sổ đỏ/Sổ hồng` (`n=1.541`, `12.50` tỷ); `Khác` (`n=9`, `3.50` tỷ).
  - `noi_that_nhom`: `Không nội thất/Thô` (`n=105`, `24.00` tỷ, chủ yếu dự án bàn giao thô/biệt thự) cao hơn `Chưa rõ` (`15.20` tỷ), `Đầy đủ` (`11.50` tỷ) và `Cơ bản` (`9.70` tỷ).
  - `loai_tin_chuan`: `Tin VIP Bạc` (`18.95` tỷ) > `Tin VIP Vàng` (`15.75` tỷ) > `Tin thường` (`12.80` tỷ) > `Tin VIP Kim Cương` (`10.50` tỷ, `n=16`).

![Boxplot Log_gia_ty theo các biến phân loại](./figures/15_anova_boxplot_log_gia_ty.png)

![Violin plot Log_gia_ty theo các biến phân loại](./figures/16_anova_violinplot_log_gia_ty.png)

---

## 5. Kết quả chọn lọc đặc trưng đầu ra (`selected_features.csv`)

- Ở Cell 44, notebook bỏ thêm **`9` cột**: `Mã tin`, `Địa chỉ`, `Ngày hết hạn`, `Mô tả`, `ngay_dang`, `ngay_het_han`, `loai_tin_chuan`, `loai_tin_ord`, `Nội thất`.
- Tập đầu ra [selected_features.csv](../data/features/selected_features.csv) có kích thước **`1.839` dòng x `35` cột** (`23` cột `float64`, `7` cột `int64`, `5` cột `object`, `0` missing):
  - `object (5)`: `Loại tin`, `quan_huyen`, `loai_bds`, `phap_ly_nhom`, `noi_that_nhom`.
  - `float64 (23)`: `Latitude`, `Longitude`, `dien_tich_m2`, `gia_ty`, `mat_tien_m`, `duong_vao_m`, `so_phong_ngu`, `so_wc`, `so_tang`, `13` cột One-Hot (`loai_bds_*`, `phap_ly_nhom_*`, `noi_that_nhom_*`) và `Log_gia_ty`.
  - `int64 (7)`: `mat_tien_m_missing`, `duong_vao_m_missing`, `so_phong_ngu_missing`, `so_wc_missing`, `so_tang_missing`, `phap_ly_missing`, `noi_that_missing`.

---

## 6. Nhận xét kỹ thuật & Điểm cần lưu ý khi đưa vào mô hình

Khi đối chiếu sang giai đoạn kỹ thuật đặc trưng không gian và huấn luyện mô hình (`02_preprocessing/spatial_features.py`, `feature_selector.py`, `04_modeling/`), notebook EDA này còn `4` điểm tồn đọng đã được khắc phục ở các bước tiếp theo:

1. **Xóa nhầm cột số `loai_tin_ord` nhưng giữ `Loại tin` thô:** Ở Cell 44, notebook drop `loai_tin_ord` và `loai_tin_chuan`, trong khi vẫn giữ lại cột chữ gốc `Loại tin` (còn lỗi tổ hợp Unicode NFD `Vàng`, `Bạc`).
2. **Chưa loại bỏ đa cộng tuyến / cột trùng lặp 100%:** `selected_features.csv` vẫn giữ nguyên `phap_ly_missing` (trùng `100%` với `phap_ly_nhom_Chưa rõ`), `noi_that_missing` (trùng `100%` với `noi_that_nhom_Chưa rõ`), giữ đủ tất cả nhóm One-Hot (dễ dính bẫy biến giả ở hồi quy tuyến tính) và giữ đồng thời `so_phong_ngu` <-> `so_wc` (`r = +0.8988`).
3. **Chưa loại `21` dòng lỗi tọa độ Hà Nội ở dữ liệu thô & chưa có đặc trưng không gian ngoài:** Trong `clean_listings.csv`, `21` dòng bị lỗi tọa độ Hà Nội ở dữ liệu thô đã được điền median `Latitude`/`Longitude` theo `quan_huyen` thay vì loại bỏ, nên `Latitude`/`Longitude` trong tập `1.839` dòng chưa phản ánh đồng nhất vị trí vi mô thực tế (đến bước `spatial_features.py` đã lọc bỏ `21` dòng này còn `1.818` dòng và bổ sung `17` biến không gian từ OSRM/OSM/DataSuds/DEM).
4. **Còn `5` cột `object` trong `selected_features.csv`:** Tệp xuất ra mang tính tập hợp dữ liệu phân tích trung gian; trước khi nạp vào `scikit-learn` cần loại cột `object` hoặc chọn lọc thông qua [feature_selector.py](../04_modeling/feature_selector.py) (chi tiết xem [feature_selector_options.md](../data/handbook/feature_selector_options.md)).
