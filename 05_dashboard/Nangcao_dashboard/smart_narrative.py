"""Module sinh Smart Narrative động và khuyến nghị hành động.

Cài đặt cơ chế Rule-based NLG dựa trên bộ lọc dữ liệu BĐS TP.HCM,
tách biệt khỏi giao diện Streamlit để dễ mở rộng và kiểm thử.
"""

import pandas as pd

ACTIONS_BY_TYPE = {
    "Tất cả": [
        (
            "<b>Người mua ở thực (&le; 10 tỷ):</b> Ưu tiên Bình Tân, "
            "Quận 12, Nhà Bè, Quận 9 và Quận Thủ Đức (đơn giá "
            "~102&ndash;123 tr/m&sup2;) hoặc Quận 4/11 nếu chấp nhận "
            "diện tích gọn 45&ndash;60 m&sup2; để ở sát lõi trung tâm."
        ),
        (
            "<b>Hiệu quả tách TP. Thủ Đức (&eta;&sup2; tăng 18.81% "
            "&rarr; 21.99%):</b> Quận 2 đạt <b>219.3 tr/m&sup2;</b> "
            "(trung vị 30.0 tỷ &mdash; thuộc nhóm cao cấp), cao gần "
            "gấp đôi Quận 9 (<b>119.3 tr/m&sup2;</b>) và Quận Thủ Đức "
            "(<b>123.1 tr/m&sup2;</b>)."
        ),
        (
            "<b>Nhà đầu tư / Môi giới:</b> Luôn đối chiếu đồng thời "
            "<i>Tổng giá</i> và <i>Đơn giá (tr/m&sup2;)</i> để tránh "
            "hiểu nhầm khu vực diện tích nhỏ (Quận 4, Phú Nhuận) "
            "là 'giá rẻ'."
        ),
    ],
    "Nhà riêng": [
        (
            "<b>Phân khúc phổ thông chủ lực:</b> 91.6% nhà riêng nằm "
            "dưới 20 tỷ (trung vị 7.6 tỷ, 64 m&sup2;) &mdash; phù hợp "
            "làm nhóm mục tiêu chính cho người mua ở thực."
        ),
        (
            "<b>Tối ưu ngân sách 6&ndash;8 tỷ:</b> Quận Thủ Đức "
            "(77 tin, 96.6 tr/m&sup2;), Quận 9 (35 tin, 97.0 "
            "tr/m&sup2;), Quận 12, Bình Tân và Nhà Bè có nguồn cung "
            "dồi dào và mặt bằng đơn giá ổn định quanh "
            "97&ndash;101 tr/m&sup2;."
        ),
        (
            "<b>So sánh lõi vs cận lõi:</b> Quận Phú Nhuận &amp; "
            "Quận 4 có tổng giá khá dễ tiếp cận (5.5&ndash;8.5 tỷ) "
            "nhờ diện tích nhỏ (45&ndash;51 m&sup2;) dù đơn giá ở "
            "mức cao (140&ndash;184 tr/m&sup2;)."
        ),
    ],
    "Nhà mặt phố": [
        (
            "<b>Phân khúc vốn lớn &amp; biên độ rộng:</b> Trung vị "
            "23.9 tỷ nhưng 9.6% căn vượt 100 tỷ (lõi Q.1, Q.3, Q.10 "
            "đạt 403&ndash;446 tr/m&sup2;) &rarr; khi định giá cần "
            "kiểm soát mạnh sai số đuôi phải."
        ),
        (
            "<b>Phân tầng rõ tại khu Đông:</b> Nhà mặt phố Quận 2 "
            "đạt <b>219.7 tr/m&sup2;</b> (40.0 tỷ), cao hơn rõ rệt "
            "Quận Thủ Đức (<b>150.7 tr/m&sup2;</b>, 54 tin) và hơn "
            "gấp đôi Quận 9 (<b>101.6 tr/m&sup2;</b>, 24 tin)."
        ),
        (
            "<b>Kiểm tra kỹ thông số thương mại:</b> Với nhà mặt "
            "phố, cần bổ sung mặt tiền, đường vào và hợp đồng thuê "
            "(HĐT) vào form định giá động."
        ),
    ],
    "Biệt thự liền kề": [
        (
            "<b>Tập trung nguồn cung cực mạnh:</b> Riêng Quận 9 "
            "(100 tin), Quận 2 (88 tin), Quận 7 (41 tin) và Quận "
            "Thủ Đức (28 tin) chiếm 71.8% toàn bộ phân khúc biệt "
            "thự &mdash; trọng tâm là các khu compound lớn."
        ),
        (
            "<b>Chênh lệch gấp đôi giữa Q.2 và Q.9:</b> Biệt thự "
            "Quận 2 đạt <b>258.4 tr/m&sup2;</b> (trung vị 35.7 tỷ), "
            "gấp gần 2&times; Quận 9 (<b>131.9 tr/m&sup2;</b>, "
            "trung vị 18.0 tỷ) và cao hơn hẳn Quận Thủ Đức "
            "(<b>143.8 tr/m&sup2;</b>)."
        ),
        (
            "<b>Giải thích nghịch lý EDA:</b> Đa số tin 'Hợp đồng "
            "mua bán' và 'Nhà thô' nằm ở phân khúc này nên không "
            "được diễn giải thô rằng chưa có sổ thì đắt hơn có sổ."
        ),
    ],
    "Shophouse": [
        (
            "<b>Thị trường ngách tập trung tại khu Đông:</b> Quận 2 "
            "(14 tin, <b>305.3 tr/m&sup2;</b>, 29.0 tỷ), Quận 9 "
            "(13 tin, <b>171.4 tr/m&sup2;</b>, 11.2 tỷ) và Quận "
            "Thủ Đức (5 tin, <b>260.0 tr/m&sup2;</b>) chiếm 74.4% "
            "toàn bộ tin đăng Shophouse."
        ),
        (
            "<b>Cảnh báo độ tin cậy mẫu:</b> Nhiều quận chỉ có 1 "
            "tin đăng nên cần bật lọc <code>Quận &ge; 3 tin</code> "
            "khi so sánh mặt bằng giá liên quận."
        ),
        (
            "<b>Khuyến nghị định giá:</b> Nên đối chiếu Shophouse "
            "cùng dự án/tuyến phố (KNN bán kính gần) thay vì dùng "
            "trung bình toàn quận."
        ),
    ],
}


def format_vn_number(value, decimals=1):
    """Định dạng số thực theo chuẩn dấu chấm hàng nghìn kiểu Việt."""
    formatted = f"{float(value):,.{decimals}f}"
    return (
        formatted.replace(",", "X")
        .replace(".", ",")
        .replace("X", ".")
    )


def format_vn_int(value):
    """Định dạng số nguyên có dấu chấm phân tách hàng nghìn."""
    return f"{int(round(value)):,}".replace(",", ".")


def get_tier_label(median_don_gia):
    """Phân tầng khu vực dựa trên đơn giá trung vị (tr/m²)."""
    if median_don_gia >= 200:
        return "Lõi trung tâm / Cao cấp"
    if median_don_gia >= 120:
        return "Cận trung tâm"
    return "Vành đai / Ngoại thành"


def _detect_area_paradox(df_by_unit, df_by_total, min_count=5):
    """Tìm quận có chênh lệch hạng mạnh giữa đơn giá và tổng giá."""
    total_ranks = {
        row["quan_huyen"]: idx + 1
        for idx, (_, row) in enumerate(df_by_total.iterrows())
    }
    best_paradox = None
    max_rank_diff = -1

    for idx_u, (_, row) in enumerate(df_by_unit.iterrows()):
        rank_u = idx_u + 1
        rank_t = total_ranks.get(row["quan_huyen"], rank_u)
        diff = rank_t - rank_u
        if diff > max_rank_diff and row["count"] >= min_count:
            max_rank_diff = diff
            best_paradox = {
                "row": row,
                "rank_u": rank_u,
                "rank_t": rank_t,
                "diff": diff,
            }

    return best_paradox


def build_geo_narrative(summary, df_districts, bds_type):
    """Sinh danh sách câu Smart Narrative động theo lát cắt lọc.

    Parameters
    ----------
    summary : dict
        Từ điển thống kê tổng hợp của phân khúc đang chọn.
    df_districts : pandas.DataFrame
        Bảng tổng hợp theo quận/huyện sau khi áp bộ lọc cỡ mẫu.
    bds_type : str
        Tên loại hình BĐS đang chọn.

    Returns
    -------
    list[str]
        Danh sách các đoạn HTML ngắn cho khối Smart Narrative.
    """
    if df_districts.empty:
        return ["Không có quận/huyện nào thỏa điều kiện lọc hiện tại."]

    by_unit = df_districts.sort_values(
        by="median_don_gia", ascending=False
    ).reset_index(drop=True)
    by_total = df_districts.sort_values(
        by="median_gia_ty", ascending=False
    ).reset_index(drop=True)
    by_supply = df_districts.sort_values(
        by="count", ascending=False
    ).reset_index(drop=True)

    top_s = by_supply.iloc[0]
    share_s = format_vn_number((top_s["count"] / summary["count"]) * 100, 1)
    paradox = _detect_area_paradox(by_unit, by_total, min_count=5)

    items = [
        (
            f"Phân khúc <b>{bds_type}</b> "
            f"({format_vn_int(summary['count'])} tin) có mặt bằng "
            f"trung vị <span class='num-blue'>"
            f"{format_vn_number(summary['median_don_gia_tr_m2'], 1)} "
            f"tr/m&sup2;</span> và tổng giá <span class='num-orange'>"
            f"{format_vn_number(summary['median_gia_ty'], 2)} tỷ</span> "
            f"(diện tích trung vị <b>"
            f"{format_vn_number(summary['median_dien_tich_m2'], 0)} "
            f"m&sup2;</b>)."
        )
    ]

    if len(by_unit) >= 2:
        top_u = by_unit.iloc[0]
        bot_u = by_unit.iloc[-1]
        mult = format_vn_number(
            top_u["median_don_gia"] / bot_u["median_don_gia"], 1
        )
        items.append(
            f"<b>Phân hóa địa lý rõ nét:</b> "
            f"<b>{top_u['quan_huyen']}</b> dẫn đầu đơn giá "
            f"(<span class='num-blue'>"
            f"{format_vn_number(top_u['median_don_gia'], 1)} "
            f"tr/m&sup2;</span>, tổng giá <span class='num-orange'>"
            f"{format_vn_number(top_u['median_gia_ty'], 1)} tỷ</span>), "
            f"cao gấp <b>{mult}&times;</b> so với "
            f"<b>{bot_u['quan_huyen']}</b> "
            f"({format_vn_number(bot_u['median_don_gia'], 1)} "
            f"tr/m&sup2;)."
        )

    if paradox is not None and paradox["diff"] >= 4:
        p_row = paradox["row"]
        items.append(
            f"<b>Nghịch lý Tổng giá vs Đơn giá:</b> "
            f"<b>{p_row['quan_huyen']}</b> xếp hạng "
            f"<b>#{paradox['rank_u']}</b> về đơn giá "
            f"(<span class='num-blue'>"
            f"{format_vn_number(p_row['median_don_gia'], 1)} "
            f"tr/m&sup2;</span>) nhưng tụt xuống hạng "
            f"<b>#{paradox['rank_t']}</b> về tổng giá "
            f"(<span class='num-orange'>"
            f"{format_vn_number(p_row['median_gia_ty'], 2)} tỷ</span>) "
            f"do diện tích trung vị nhỏ (<b>"
            f"{format_vn_number(p_row['median_dien_tich'], 0)} "
            f"m&sup2;</b>)."
        )
        items.append(
            f"<b>Tập trung nguồn cung:</b> "
            f"<b>{top_s['quan_huyen']}</b> chiếm "
            f"<span class='num-teal'>{share_s}%</span> "
            f"({format_vn_int(top_s['count'])} tin), tổng giá trung "
            f"vị <span class='num-orange'>"
            f"{format_vn_number(top_s['median_gia_ty'], 1)} tỷ</span> "
            f"trên diện tích rộng <b>"
            f"{format_vn_number(top_s['median_dien_tich'], 0)} "
            f"m&sup2;</b>."
        )
    else:
        items.append(
            f"<b>Thủ phủ nguồn cung:</b> "
            f"<b>{top_s['quan_huyen']}</b> áp đảo với "
            f"<span class='num-teal'>{format_vn_int(top_s['count'])} "
            f"tin ({share_s}%)</span>, tổng giá trung vị "
            f"<span class='num-orange'>"
            f"{format_vn_number(top_s['median_gia_ty'], 1)} tỷ</span> "
            f"và diện tích <b>"
            f"{format_vn_number(top_s['median_dien_tich'], 0)} "
            f"m&sup2;</b>."
        )

    return items


def build_sample_warning(bds_type, min3, hidden_count, df_districts):
    """Tạo thông báo cảnh báo khi ẩn hoặc hiển thị quận cỡ mẫu nhỏ."""
    if min3 and hidden_count > 0:
        return (
            f"⚠ Đang ẩn <b>{hidden_count} quận/huyện</b> có dưới 3 tin "
            f"đăng trong phân khúc <b>{bds_type}</b> để tránh nhiễu "
            f"thống kê. Bỏ chọn <i>'Quận &ge; 3 tin'</i> nếu muốn xem "
            f"đầy đủ."
        )

    small_n = int((df_districts["count"] < 3).sum())
    if not min3 and small_n > 0:
        return (
            f"⚠ Đang hiển thị <b>{small_n} quận/huyện</b> có cỡ mẫu "
            f"rất nhỏ (n &lt; 3, làm mờ + ký hiệu *) &mdash; chỉ mang "
            f"tính tham khảo."
        )

    return None


def get_actions_by_type(bds_type):
    """Trả về danh sách khuyến nghị hành động theo loại BĐS."""
    return ACTIONS_BY_TYPE.get(bds_type, ACTIONS_BY_TYPE["Tất cả"])

