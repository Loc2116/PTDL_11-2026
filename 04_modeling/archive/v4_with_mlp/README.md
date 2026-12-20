# DS111 · Hướng dẫn

Giải nén, mở terminal tại thư mục có app.py. Dùng cùng phiên bản Python trong environment.json và tạo môi trường riêng. Chỉ nạp joblib do chính bạn tạo.

```sh
python -m pip install -r requirements.txt
python test_app.py
python -m streamlit run app.py
```

```python
from predictor import predict
print(predict({'dien_tich_m2':80,'quan_huyen':'Quận 9','loai_bds':'Nhà riêng','so_tang':2},'auto'))
```

Xem khóa models và levels của model_registry.json. Trường tùy chọn gồm so_phong_ngu, so_wc, mat_tien_m, duong_vao_m, Latitude và Longitude theo cặp, Địa chỉ, Tiêu đề, Mô tả. Kết quả price, lower, upper theo tỷ đồng. Chạy lại notebook gốc từ đầu với CPU, seed 42. Xem evaluation_hashes.json để kiểm tra các file đánh giá và environment.json để đối chiếu môi trường.
