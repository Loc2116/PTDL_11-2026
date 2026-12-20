"""Module sinh Smart Narrative động theo bộ lọc dữ liệu.

Cài đặt cơ chế Rule-based NLG dựa trên lát cắt dữ liệu BĐS TP.HCM,
tách biệt hoàn toàn khỏi giao diện Streamlit và tầng dữ liệu.
"""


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
