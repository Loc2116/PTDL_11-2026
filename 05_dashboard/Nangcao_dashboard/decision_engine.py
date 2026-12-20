"""Module hỗ trợ ra quyết định (Decision Support) theo ngân sách.

Lọc tập bất động sản khả thi theo tiêu chí người dùng và chấm điểm
đa tiêu chí (MCDM) theo mục tiêu để đề xuất Top khu vực hành động.
"""

import pandas as pd

from Nangcao_dashboard.smart_narrative import (
    format_vn_int,
    format_vn_number,
)

GOAL_WEIGHTS = {
    "Ở thực tối ưu diện tích": {
        "supply": 0.40,
        "area": 0.40,
        "headroom": 0.20,
        "unit_price": 0.00,
    },
    "Tối ưu ngân sách (Giá hời)": {
        "supply": 0.35,
        "area": 0.20,
        "headroom": 0.45,
        "unit_price": 0.00,
    },
    "Vị trí trung tâm / Giữ giá": {
        "supply": 0.25,
        "area": 0.20,
        "headroom": 0.00,
        "unit_price": 0.55,
    },
}


def _minmax_norm(series):
    """Chuẩn hóa Min-Max về [0, 1]; trả về 1.0 nếu mọi giá trị bằng nhau."""
    min_val = float(series.min())
    max_val = float(series.max())
    if max_val - min_val <= 1e-12:
        return pd.Series(1.0, index=series.index, dtype=float)
    return (series - min_val) / (max_val - min_val)


def evaluate_budget_decisions(
    df,
    budget_ty,
    min_area_m2,
    bds_type="Tất cả",
    require_so_do=False,
    goal_mode="Ở thực tối ưu diện tích",
    min_matches=3,
):
    """Lọc phương án khả thi và xếp hạng quận đề xuất theo ngân sách.

    Parameters
    ----------
    df : pandas.DataFrame
        Dữ liệu BĐS sạch đã có cột don_gia_tr_m2.
    budget_ty : float
        Ngân sách tối đa (tỷ VNĐ).
    min_area_m2 : float
        Diện tích tối thiểu mong muốn (m²).
    bds_type : str
        Loại hình BĐS hoặc "Tất cả".
    require_so_do : bool
        True nếu chỉ xét các tin có pháp lý Sổ đỏ/Sổ hồng.
    goal_mode : str
        Chiến lược ưu tiên thuộc GOAL_WEIGHTS.
    min_matches : int
        Ngưỡng số tin khớp tối thiểu để xếp hạng chính thức.

    Returns
    -------
    dict
        Gồm ranked_df, low_sample_df, feasible_count, total_segment,
        min_budget_hint và narrative_items.
    """
    seg_df = df if bds_type == "Tất cả" else df[df["loai_bds"] == bds_type]
    if require_so_do:
        seg_df = seg_df[seg_df["phap_ly_nhom"] == "Sổ đỏ/Sổ hồng"]

    area_df = seg_df[seg_df["dien_tich_m2"] >= float(min_area_m2)]
    min_budget_hint = (
        float(area_df["gia_ty"].quantile(0.25))
        if not area_df.empty
        else None
    )

    feasible_df = area_df[area_df["gia_ty"] <= float(budget_ty)].copy()
    total_by_qh = seg_df.groupby("quan_huyen")["gia_ty"].count().to_dict()

    if feasible_df.empty:
        return {
            "ranked_df": pd.DataFrame(),
            "low_sample_df": pd.DataFrame(),
            "feasible_count": 0,
            "total_segment": int(len(seg_df)),
            "min_budget_hint": min_budget_hint,
            "narrative_items": _build_empty_narrative(
                budget_ty, min_area_m2, bds_type, min_budget_hint
            ),
        }

    grouped = feasible_df.groupby("quan_huyen", as_index=False).agg(
        match_count=("gia_ty", "count"),
        median_gia_ty=("gia_ty", "median"),
        q1_gia_ty=("gia_ty", lambda s: s.quantile(0.25)),
        q3_gia_ty=("gia_ty", lambda s: s.quantile(0.75)),
        median_dien_tich=("dien_tich_m2", "median"),
        median_don_gia=("don_gia_tr_m2", "median"),
    )
    grouped["total_in_district"] = (
        grouped["quan_huyen"].map(total_by_qh).fillna(0).astype(int)
    )
    grouped["match_rate_pct"] = (
        grouped["match_count"] / grouped["total_in_district"].clip(lower=1)
    ) * 100.0
    grouped["headroom_pct"] = (
        (float(budget_ty) - grouped["median_gia_ty"]) / max(budget_ty, 0.1)
    ) * 100.0

    reliable = grouped[grouped["match_count"] >= int(min_matches)].copy()
    low_sample = grouped[grouped["match_count"] < int(min_matches)].copy()

    if reliable.empty:
        return {
            "ranked_df": pd.DataFrame(),
            "low_sample_df": low_sample.sort_values(
                by="match_count", ascending=False
            ),
            "feasible_count": int(len(feasible_df)),
            "total_segment": int(len(seg_df)),
            "min_budget_hint": min_budget_hint,
            "narrative_items": _build_low_sample_narrative(
                budget_ty,
                min_area_m2,
                bds_type,
                len(feasible_df),
                min_matches,
                low_sample,
            ),
        }

    weights = GOAL_WEIGHTS.get(
        goal_mode, GOAL_WEIGHTS["Ở thực tối ưu diện tích"]
    )
    # Làm mượt tỷ lệ khớp theo cỡ mẫu để tránh quận có 3/3 tin đạt 100%
    conf_weight = reliable["match_count"] / (reliable["match_count"] + 10.0)
    adj_match_rate = reliable["match_rate_pct"] * conf_weight
    supply_raw = (
        0.65 * _minmax_norm(reliable["match_count"])
        + 0.35 * _minmax_norm(adj_match_rate)
    )
    area_raw = _minmax_norm(reliable["median_dien_tich"].clip(upper=150.0))
    headroom_raw = _minmax_norm(reliable["headroom_pct"] * conf_weight)
    unit_raw = _minmax_norm(reliable["median_don_gia"])

    score_01 = (
        weights["supply"] * supply_raw
        + weights["area"] * area_raw
        + weights["headroom"] * headroom_raw
        + weights["unit_price"] * unit_raw
    )
    reliable["decision_score"] = (score_01 * 100.0).round(1)
    reliable = reliable.sort_values(
        by=["decision_score", "match_count"], ascending=[False, False]
    ).reset_index(drop=True)

    narrative = _build_decision_narrative(
        reliable,
        low_sample,
        budget_ty,
        min_area_m2,
        bds_type,
        goal_mode,
        len(feasible_df),
        len(seg_df),
    )

    return {
        "ranked_df": reliable,
        "low_sample_df": low_sample.sort_values(
            by="match_count", ascending=False
        ),
        "feasible_count": int(len(feasible_df)),
        "total_segment": int(len(seg_df)),
        "min_budget_hint": min_budget_hint,
        "narrative_items": narrative,
    }


def _build_empty_narrative(budget_ty, min_area_m2, bds_type, hint_ty):
    """Sinh khuyến nghị điều chỉnh khi không có tin nào khớp tiêu chí."""
    items = [
        (
            f"<b>Không có bất động sản khớp</b> ngưỡng ngân sách "
            f"<span class='num-orange'>&le; {format_vn_number(budget_ty, 1)}"
            f" tỷ</span> và diện tích <b>&ge; "
            f"{format_vn_number(min_area_m2, 0)} m&sup2;</b> trong "
            f"phân khúc <b>{bds_type}</b>."
        )
    ]
    if hint_ty is not None:
        items.append(
            f"<b>Đề xuất điều chỉnh:</b> Để giữ diện tích tối thiểu "
            f"{format_vn_number(min_area_m2, 0)} m&sup2;, mức ngân sách "
            f"khởi điểm (Q1) của phân khúc này hiện từ <span class='num-blue'>"
            f"{format_vn_number(hint_ty, 1)} tỷ</span> trở lên &mdash; "
            f"hoặc cân nhắc giảm yêu cầu diện tích / chuyển sang <i>Nhà "
            f"riêng</i>."
        )
    return items


def _build_low_sample_narrative(
    budget_ty, min_area_m2, bds_type, feasible_count, min_matches, low_df
):
    """Sinh cảnh báo khi số lượng tin khớp ở mỗi quận còn quá ít."""
    top_q = low_df.sort_values(by="match_count", ascending=False).iloc[0]
    return [
        (
            f"Chỉ tìm thấy <b>{format_vn_int(feasible_count)} tin</b> "
            f"khớp ngân sách &le; {format_vn_number(budget_ty, 1)} tỷ "
            f"(&ge; {format_vn_number(min_area_m2, 0)} m&sup2;, "
            f"<b>{bds_type}</b>) &mdash; chưa có quận nào đạt ngưỡng "
            f"tối thiểu <b>{min_matches} tin</b>."
        ),
        (
            f"<b>Khu vực tiệm cận nhất:</b> <b>{top_q['quan_huyen']}</b> "
            f"({int(top_q['match_count'])} tin khớp, trung vị "
            f"{format_vn_number(top_q['median_gia_ty'], 1)} tỷ). Nên "
            f"nới nhẹ ngân sách hoặc giảm diện tích tối thiểu để mở "
            f"rộng lựa chọn an toàn."
        ),
    ]


def _build_decision_narrative(
    ranked_df,
    low_sample,
    budget_ty,
    min_area_m2,
    bds_type,
    goal_mode,
    feasible_count,
    total_segment,
):
    """Sinh khối kết luận và hành động cụ thể từ Top quận xếp hạng."""
    share_pct = format_vn_number(
        (feasible_count / max(total_segment, 1)) * 100.0, 1
    )
    top1 = ranked_df.iloc[0]

    items = [
        (
            f"<b>Độ mở rổ hàng tư vấn:</b> Với ngân sách khách "
            f"<span class='num-orange'>&le; "
            f"{format_vn_number(budget_ty, 1)} tỷ</span> và diện tích "
            f"<b>&ge; {format_vn_number(min_area_m2, 0)} m&sup2;</b>, có "
            f"<span class='num-teal'>{format_vn_int(feasible_count)}/"
            f"{format_vn_int(total_segment)} tin ({share_pct}%)</span> "
            f"khả thi trên <b>{len(ranked_df)} quận/huyện</b> đủ độ tin cậy."
        ),
        (
            f"<b>Phương án gợi ý #1 ({goal_mode}):</b> "
            f"<b>{top1['quan_huyen']}</b> đạt <span class='num-blue'>"
            f"{format_vn_number(top1['decision_score'], 1)}/100 "
            f"điểm</span> với <b>{int(top1['match_count'])} tin khớp</b> "
            f"({format_vn_number(top1['match_rate_pct'], 0)}% nguồn cung "
            f"quận), giá trung vị <span class='num-orange'>"
            f"{format_vn_number(top1['median_gia_ty'], 1)} tỷ</span> "
            f"và diện tích trung vị <b>"
            f"{format_vn_number(top1['median_dien_tich'], 0)} m&sup2;</b>."
        ),
    ]

    if len(ranked_df) >= 2:
        top2 = ranked_df.iloc[1]
        s2 = format_vn_number(top2["decision_score"], 1)
        backup_txt = f"<b>{top2['quan_huyen']}</b> ({s2}đ)"
        if len(ranked_df) >= 3:
            top3 = ranked_df.iloc[2]
            s3 = format_vn_number(top3["decision_score"], 1)
            backup_txt += f" và <b>{top3['quan_huyen']}</b> ({s3}đ)"
        items.append(
            f"<b>Phương án dự phòng dẫn khách:</b> Có thể ghép lịch "
            f"khảo sát sang {backup_txt} để đối chiếu trước khi chốt."
        )

    if not low_sample.empty:
        items.append(
            f"<b>Lọc nhiễu an toàn:</b> Đã tách riêng "
            f"<b>{len(low_sample)} quận</b> có dưới 3 tin khớp xuống bảng "
            f"tham khảo để tránh chọn nhầm điểm giá đơn lẻ."
        )

    return items
