# DS111 · Lựa chọn mô hình giá bất động sản TP.HCM

Trong 5 họ × 4 cấu hình, OLS trên FS4 đạt MAE OOF thấp nhất (8.000 tỷ). MAE hold-out là 7.650 tỷ và sai số trung vị là 2.219 tỷ. Đại diện truyền thống là OLS, đại diện XGBoost là XGB và đại diện học sâu là MLP Huber. Định tuyến form theo MAE mô phỏng từng mức input, xem model_registry.json.

| family | kind | fs | mae_cv | mae_test | medae_test | r2_test | r2_log_test |
|---|---|---|---|---|---|---|---|
| Multiple Linear Regression | OLS | FS4 | 8.0001 | 7.6503 | 2.2187 | 0.7437 | 0.8991 |
| XGBoost | XGB | FS4 | 8.0338 | 6.2785 | 1.9978 | 0.8621 | 0.9162 |
| Polynomial Ridge | Poly | FS3 | 8.398 | 8.1886 | 2.3146 | 0.7278 | 0.8884 |
| MLP Huber | MLP | FS4 | 8.8966 | 8.6838 | 2.2363 | 0.6767 | 0.8791 |
| Simple Linear Regression | Simple | FS1 | 14.3343 | 13.6472 | 4.8714 | 0.2867 | 0.6206 |

## Đánh giá

- 1.839 mã trước lọc, 1.818 mã modeling, 1.454 train, 364 test. Xem excluded_21.csv và districts.csv. 24 quận/huyện trên toàn bộ mẫu, thiếu Củ Chi ở test.
- CV5 seed 42, MAE gộp dự đoán ngoài fold. Biến phụ thuộc giá được tạo chéo trên riêng train. Chọn bậc 3 trên FS2 theo MSE log CV. FS4 loại ['hdt_missing', 'dtsd_missing', 'log_dtsd_m2', 'log_floor_area_ratio'] theo ablation Tweedie. Xem tail_test.csv để so sánh với mốc lịch sử 5,71 tỷ của FS4 cũ.
- Đối chứng điền khuyết dùng FS3 cố định. Delta MAE dương trong paired_test.csv ủng hộ phương pháp bên phải. Bootstrap theo mã tin 10.000 lần, Wilcoxon hai phía trên chênh lệch sai số tuyệt đối và hiệu chỉnh Holm. OLS và Poly bỏ dòng thiếu khi không điền, chỉ so trên giao các mã. Kiểm định mang tính khám phá.
- MAE, MedAE, P90 AE theo tỷ đồng. MdAPE và Hit20 theo %. Phân khúc giá cao dùng phân vị 90% giá thực. Sai số có dấu bằng giá thực trừ dự đoán.

Kiểm thử Streamlit: PASS. Chi tiết trong streamlit_check.txt.

## Giới hạn

Giá tin đăng có thể khác giá giao dịch. Các cấu hình được chọn trên cùng CV nên điểm OOF có thiên lệch chọn mô hình. Test đã được xem trong những vòng phát triển trước. Khoảng 90% lấy phân vị sai số log ngoài fold, là tham khảo theo mức input gần nhất. Xem input_quality.csv để kiểm tra độ bao phủ. GPS thiếu được xấp xỉ theo phân khúc, GIS có GPS dùng tin gần nhất. Điểm test thuộc mô hình trước refit. Không suy diễn nhân quả từ hoán vị.
