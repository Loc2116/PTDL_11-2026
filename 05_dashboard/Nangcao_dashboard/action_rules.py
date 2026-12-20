"""Quy tắc khuyến nghị hành động (Key Result) theo phân khúc BĐS."""

ACTIONS_BY_TYPE = {
    "Tất cả": [
        (
            "<b>Tư vấn khách ở thực (&le; 10 tỷ):</b> Đề xuất rổ hàng "
            "Bình Tân, Quận 12, Nhà Bè, Quận 9 và Quận Thủ Đức (đơn giá "
            "~102&ndash;123 tr/m&sup2;) hoặc Quận 4/11 nếu khách ưu tiên "
            "gần lõi trung tâm với diện tích gọn 45&ndash;60 m&sup2;."
        ),
        (
            "<b>Hiệu quả tách TP. Thủ Đức (&eta;&sup2; tăng 18.81% "
            "&rarr; 21.99%):</b> Quận 2 đạt <b>219.3 tr/m&sup2;</b> "
            "(trung vị 30.0 tỷ &mdash; phân khúc cao cấp), cao gần "
            "gấp đôi Quận 9 (<b>119.3 tr/m&sup2;</b>) và Quận Thủ Đức "
            "(<b>123.1 tr/m&sup2;</b>)."
        ),
        (
            "<b>Nguyên tắc tư vấn chuyên viên:</b> Luôn trình bày song "
            "song <i>Tổng giá</i> và <i>Đơn giá (tr/m&sup2;)</i> để "
            "khách tránh hiểu nhầm khu vực diện tích nhỏ (Quận 4, Phú "
            "Nhuận) có mặt bằng giá rẻ."
        ),
    ],
    "Nhà riêng": [
        (
            "<b>Rổ hàng phổ thông chủ lực:</b> 91.6% nhà riêng nằm "
            "dưới 20 tỷ (trung vị 7.6 tỷ, 64 m&sup2;) &mdash; nguồn sản "
            "phẩm trọng tâm khi tư vấn khách mua ở thực tại TP.HCM."
        ),
        (
            "<b>Tối ưu tệp khách ngân sách 6&ndash;8 tỷ:</b> Quận Thủ "
            "Đức (77 tin, 96.6 tr/m&sup2;), Quận 9 (35 tin, 97.0 "
            "tr/m&sup2;), Quận 12, Bình Tân và Nhà Bè có thanh khoản "
            "tốt và đơn giá ổn định quanh 97&ndash;101 tr/m&sup2;."
        ),
        (
            "<b>Kịch bản so sánh lõi vs cận lõi:</b> Tư vấn thêm Quận "
            "Phú Nhuận &amp; Quận 4 cho khách có ngân sách 5.5&ndash;8.5 "
            "tỷ nhưng chấp nhận diện tích 45&ndash;51 m&sup2; (đơn giá "
            "140&ndash;184 tr/m&sup2;)."
        ),
    ],
    "Nhà mặt phố": [
        (
            "<b>Phân khúc giá trị lớn &amp; biên độ rộng:</b> Trung vị "
            "23.9 tỷ nhưng 9.6% căn vượt 100 tỷ (lõi Q.1, Q.3, Q.10 "
            "đạt 403&ndash;446 tr/m&sup2;) &rarr; cần thẩm định kỹ sai "
            "số đuôi phải trước khi báo giá khách."
        ),
        (
            "<b>Phân tầng rõ tại khu Đông:</b> Nhà mặt phố Quận 2 "
            "đạt <b>219.7 tr/m&sup2;</b> (40.0 tỷ), cao hơn rõ rệt "
            "Quận Thủ Đức (<b>150.7 tr/m&sup2;</b>, 54 tin) và hơn "
            "gấp đôi Quận 9 (<b>101.6 tr/m&sup2;</b>, 24 tin)."
        ),
        (
            "<b>Checklist thẩm định nhà mặt phố:</b> Chuyên viên cần "
            "hỏi thêm bề ngang mặt tiền, độ rộng đường và dòng tiền "
            "hợp đồng thuê (HĐT) khi nhập form định giá."
        ),
    ],
    "Biệt thự liền kề": [
        (
            "<b>Tập trung nguồn cung cực mạnh:</b> Riêng Quận 9 "
            "(100 tin), Quận 2 (88 tin), Quận 7 (41 tin) và Quận "
            "Thủ Đức (28 tin) chiếm 71.8% toàn phân khúc biệt thự "
            "&mdash; thuận lợi ghép lịch dẫn khách theo cụm dự án."
        ),
        (
            "<b>Chênh lệch gấp đôi giữa Q.2 và Q.9:</b> Biệt thự "
            "Quận 2 đạt <b>258.4 tr/m&sup2;</b> (trung vị 35.7 tỷ), "
            "gấp gần 2&times; Quận 9 (<b>131.9 tr/m&sup2;</b>, "
            "trung vị 18.0 tỷ) và cao hơn hẳn Quận Thủ Đức "
            "(<b>143.8 tr/m&sup2;</b>)."
        ),
        (
            "<b>Lưu ý giải thích cho khách:</b> Đa số tin 'Hợp đồng "
            "mua bán' và 'Nhà thô' nằm ở phân khúc này nên chuyên viên "
            "cần giải thích rõ yếu tố phân khúc dự án mới."
        ),
    ],
    "Shophouse": [
        (
            "<b>Thị trường ngách tập trung tại khu Đông:</b> Quận 2 "
            "(14 tin, <b>305.3 tr/m&sup2;</b>, 29.0 tỷ), Quận 9 "
            "(13 tin, <b>171.4 tr/m&sup2;</b>, 11.2 tỷ) và Quận "
            "Thủ Đức (5 tin, <b>260.0 tr/m&sup2;</b>) chiếm 74.4% "
            "toàn bộ nguồn cung Shophouse."
        ),
        (
            "<b>Cảnh báo độ tin cậy mẫu khi báo giá:</b> Nhiều quận chỉ "
            "có 1 tin đăng nên cần bật lọc <code>Quận &ge; 3 tin</code> "
            "khi so sánh mặt bằng giá liên quận."
        ),
        (
            "<b>Khuyến nghị thẩm định:</b> Khi tư vấn Shophouse, nên "
            "so sánh các căn cùng dự án/tuyến phố thay vì lấy trung "
            "bình toàn quận."
        ),
    ],
}


def get_actions_by_type(bds_type):
    """Trả về danh sách khuyến nghị hành động theo loại BĐS."""
    return ACTIONS_BY_TYPE.get(bds_type, ACTIONS_BY_TYPE["Tất cả"])

