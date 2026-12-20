"""Sinh kết luận định giá và khuyến nghị hành động cho tab Overprice."""

from Nangcao_dashboard.smart_narrative import format_vn_number


def classify_verdict(diff_pct):
    """Phân loại trạng thái định giá theo ngưỡng +/- 15%."""
    if diff_pct > 30.0:
        return (
            "OVERPRICED MẠNH",
            "red",
            "Giá rao cao hơn định giá thị trường trên 30% — rủi ro "
            "mua hớ cao.",
        )
    if diff_pct > 15.0:
        return (
            "OVERPRICED",
            "orange",
            "Giá rao đang cao hơn định giá thị trường từ 15%–30% — "
            "cần thương lượng giảm.",
        )
    if diff_pct < -15.0:
        return (
            "UNDERPRICED / GIÁ HỜI",
            "blue",
            "Giá rao thấp hơn định giá thị trường > 15% — hấp dẫn, "
            "nên kiểm tra thêm pháp lý & hiện trạng.",
        )
    return (
        "HỢP LÝ (KHỚP THỊ TRƯỜNG)",
        "green",
        "Giá rao nằm trong vùng ±15% quanh mức ước lượng hợp lý của "
        "mô hình.",
    )


def build_overprice_decisions(
    asking_ty,
    fair_ty,
    diff_ty,
    diff_pct,
    ask_unit,
    fair_unit,
    peer_unit_med,
    peer_pct_rank,
    meta,
    preds,
    selected_model,
):
    """Sinh các khuyến nghị hành động cụ thể sau khi định giá."""
    sign_str = "+" if diff_ty >= 0 else ""
    items = [
        (
            f"<b>So với định giá {selected_model}:</b> Giá rao "
            f"<span class='num-orange'>{format_vn_number(asking_ty, 2)} "
            f"tỷ</span> chênh <span class='num-blue'>{sign_str}"
            f"{format_vn_number(diff_ty, 2)} tỷ ({sign_str}"
            f"{format_vn_number(diff_pct, 1)}%)</span> so với giá ước "
            f"tính mô hình <b>{format_vn_number(fair_ty, 2)} tỷ</b>."
        ),
        (
            f"<b>Quy đổi đơn giá:</b> Căn nhà đang rao "
            f"<b>{format_vn_number(ask_unit, 1)} tr/m&sup2;</b> vs "
            f"mô hình ước tính <b>{format_vn_number(fair_unit, 1)} "
            f"tr/m&sup2;</b> (trung vị phân khúc tham chiếu: "
            f"<b>{format_vn_number(peer_unit_med, 1)} tr/m&sup2;</b>; "
            f"cao hơn {format_vn_number(peer_pct_rank, 0)}% số căn "
            "tương đồng)."
        ),
    ]

    trad = preds.get("OLS")
    if trad is not None:
        cv_r2_str = format_vn_number(trad["cv_r2_log"], 3)
        items.append(
            f"<b>Kiểm chứng chéo Truyền thống (OLS FS4):</b> "
            f"Ước tính <b>{format_vn_number(trad['pred_ty'], 2)} tỷ</b> "
            f"(CV5 R&sup2; log = {cv_r2_str}) giúp đối chiếu độ ổn định "
            "với nhóm mô hình cây tăng cường."
        )

    items.append(
        f"<b>Định tuyến theo mức thông tin nhập ({meta['input_level']}):</b> "
        f"Gói mô hình đề xuất tự động là <b>{meta['routed_model']}</b>."
    )

    neg_lo = fair_ty * 0.95
    neg_hi = fair_ty * 1.05
    if diff_pct > 15.0:
        items.append(
            f"<b>Khuyến nghị tư vấn thương lượng:</b> Đề xuất khách "
            f"trả giá mục tiêu quanh vùng <span class='num-teal'>"
            f"{format_vn_number(neg_lo, 2)} &ndash; "
            f"{format_vn_number(neg_hi, 2)} tỷ</span> hoặc trao đổi "
            f"chủ nhà điều chỉnh; nếu vượt ngưỡng +15%, nên xoay "
            f"sang căn thay thế."
        )
    elif diff_pct < -15.0:
        items.append(
            "<b>Khuyến nghị tư vấn kiểm tra thực địa:</b> Giá rao "
            "thấp hơn mặt bằng dự báo &mdash; chuyên viên nên ưu "
            "tiên rà soát sổ đỏ, lộ giới, hẻm/ngập trước khi tư vấn "
            "khách đặt cọc."
        )
    else:
        items.append(
            f"<b>Khuyến nghị tư vấn chốt giao dịch:</b> Giá rao sát "
            f"mặt bằng thị trường; có thể tư vấn khách chốt quanh "
            f"<span class='num-teal'>{format_vn_number(neg_lo, 2)} "
            f"&ndash; {format_vn_number(neg_hi, 2)} tỷ</span>."
        )

    if len(meta["filled_notes"]) >= 3:
        items.append(
            f"<b>Lưu ý thu thập thông số:</b> Đang thiếu "
            f"<b>{len(meta['filled_notes'])} thông số</b> nên hệ "
            f"thống tự suy theo phân khúc &mdash; chuyên viên nên "
            f"hỏi thêm chủ nhà về mặt tiền, đường vào, số phòng ngủ, "
            f"số WC và số tầng để thẩm định sát hơn."
        )

    return items

