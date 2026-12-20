"""Tab 2: Decision Support — gợi ý quận/huyện theo ngân sách khách."""

import plotly.graph_objects as go
import streamlit as st

from Nangcao_dashboard.decision_engine import (
    GOAL_WEIGHTS,
    evaluate_budget_decisions,
)
from Nangcao_dashboard.smart_narrative import (
    format_vn_int,
    format_vn_number,
)
from data_service import BDS_TYPES
from ui_theme import _shorten_district


BUDGET_PRESETS = {
    "6 tỷ": 6.0,
    "10 tỷ": 10.0,
    "15 tỷ": 15.0,
    "25 tỷ": 25.0,
    "50 tỷ": 50.0,
}


def _make_decision_figure(ranked_df):
    """Vẽ biểu đồ xếp hạng Decision Score theo quận được đề xuất."""
    ordered = ranked_df.head(12).iloc[::-1].reset_index(drop=True)
    y_labels = [
        f"{r['quan_huyen']}  (n={int(r['match_count'])})"
        for _, r in ordered.iterrows()
    ]
    n_rows = len(ordered)
    colors = [
        "#15803D" if idx >= n_rows - 3 else "#3B82F6"
        for idx in range(n_rows)
    ]
    hover_texts = [
        (
            f"<b>{r['quan_huyen']}</b><br>"
            f"• Decision Score: <b>"
            f"{format_vn_number(r['decision_score'], 1)}/100</b><br>"
            f"• Số tin khớp: <b>{int(r['match_count'])}/"
            f"{int(r['total_in_district'])}</b> "
            f"({format_vn_number(r['match_rate_pct'], 1)}%)<br>"
            f"• Tổng giá trung vị: <b>"
            f"{format_vn_number(r['median_gia_ty'], 2)} tỷ</b> "
            f"(Q1–Q3: {format_vn_number(r['q1_gia_ty'], 1)}–"
            f"{format_vn_number(r['q3_gia_ty'], 1)})<br>"
            f"• Diện tích trung vị: <b>"
            f"{format_vn_number(r['median_dien_tich'], 0)} m²</b> | "
            f"Đơn giá: <b>"
            f"{format_vn_number(r['median_don_gia'], 1)} tr/m²</b>"
        )
        for _, r in ordered.iterrows()
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                orientation="h",
                y=y_labels,
                x=ordered["decision_score"],
                marker={"color": colors, "line": {"width": 0}},
                text=[
                    format_vn_number(v, 1)
                    for v in ordered["decision_score"]
                ],
                textposition="outside",
                cliponaxis=False,
                customdata=hover_texts,
                hovertemplate="%{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=max(340, n_rows * 34 + 80),
        margin={"l": 16, "r": 42, "t": 20, "b": 42},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={
            "family": "Be Vietnam Pro, sans-serif",
            "color": "#0F172A",
            "size": 12,
        },
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "bordercolor": "#CBD5E1",
            "font": {"size": 12, "color": "#0F172A"},
        },
        xaxis={
            "title": "Điểm phù hợp đa tiêu chí (Decision Score / 100)",
            "range": [0, 108],
            "tickvals": [0, 20, 40, 60, 80, 100],
            "gridcolor": "#E2E8F0",
        },
        yaxis={"automargin": True, "gridcolor": "#F1F5F9"},
    )
    return fig


def _on_budget_preset_change():
    """Đồng bộ slider ngân sách khi bấm chọn preset nhanh."""
    chosen = st.session_state.get("dec_budget_preset")
    if chosen in BUDGET_PRESETS:
        st.session_state["dec_budget"] = BUDGET_PRESETS[chosen]


def _render_decision_tab(df):
    """Hiển thị tab Decision Support gợi ý quận theo ngân sách."""
    st.markdown(
        """
        <div class="gmk-badges">
          <span class="badge badge-goal">
            <b>Goal:</b> Gợi ý quận &amp; rổ hàng theo ngân sách khách hàng
          </span>
          <span class="badge badge-metric">
            <b>Metric:</b> Decision Score (0&ndash;100) &amp; Tỷ lệ khớp
          </span>
          <span class="badge badge-kr">
            <b>KR:</b> Đề xuất Top 3 quận tin cậy (n khớp &ge; 3)
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "dec_budget" not in st.session_state:
        st.session_state["dec_budget"] = 10.0

    with st.container(border=True):
        r1_pre, r1_bud, r1_area = st.columns([1.4, 1.4, 1.3])
        with r1_pre:
            st.pills(
                "Mức ngân sách phổ thông (chọn nhanh)",
                options=list(BUDGET_PRESETS.keys()),
                default="10 tỷ",
                selection_mode="single",
                key="dec_budget_preset",
                on_change=_on_budget_preset_change,
            )
        with r1_bud:
            budget_ty = st.slider(
                "Ngân sách tối đa (tỷ VNĐ)",
                min_value=2.0,
                max_value=100.0,
                step=0.5,
                key="dec_budget",
            )
        with r1_area:
            min_area_m2 = st.slider(
                "Diện tích tối thiểu (m²)",
                min_value=20,
                max_value=250,
                value=50,
                step=5,
                key="dec_area",
            )

        r2_type, r2_goal, r2_sd = st.columns([1.3, 1.6, 1.1])
        with r2_type:
            dec_type = st.selectbox(
                "Loại BĐS mục tiêu",
                options=BDS_TYPES,
                key="dec_type",
            )
        with r2_goal:
            goal_mode = st.selectbox(
                "Mục tiêu ưu tiên",
                options=list(GOAL_WEIGHTS.keys()),
                key="dec_goal",
            )
        with r2_sd:
            st.markdown(
                "<div style='height:26px;'></div>",
                unsafe_allow_html=True,
            )
            require_so_do = st.checkbox(
                "Chỉ xét Sổ đỏ/Sổ hồng",
                value=True,
                key="dec_sodo",
            )

    res = evaluate_budget_decisions(
        df=df,
        budget_ty=budget_ty,
        min_area_m2=min_area_m2,
        bds_type=dec_type,
        require_so_do=require_so_do,
        goal_mode=goal_mode,
        min_matches=3,
    )
    ranked_df = res["ranked_df"]
    low_df = res["low_sample_df"]

    cards_html = []
    if not ranked_df.empty:
        accents = ["", "teal", "orange"]
        for idx, (_, row) in enumerate(ranked_df.head(3).iterrows()):
            cls = accents[idx] if idx < len(accents) else ""
            cards_html.append(
                f"<div class='kpi-card {cls}'>"
                f"<div class='kpi-label'>Đề xuất #{idx + 1}</div>"
                f"<div class='kpi-value'>"
                f"{_shorten_district(row['quan_huyen'])}</div>"
                f"<div class='kpi-sub'>"
                f"Điểm: <b>{format_vn_number(row['decision_score'], 1)}"
                f"/100</b> &bull; Khớp <b>{int(row['match_count'])} tin</b> "
                f"({format_vn_number(row['match_rate_pct'], 0)}%)<br>"
                f"TV: <b>{format_vn_number(row['median_gia_ty'], 1)} tỷ</b>"
                f" &bull; <b>"
                f"{format_vn_number(row['median_dien_tich'], 0)} m&sup2;</b>"
                f"</div></div>"
            )
    summary_card = (
        f"<div class='kpi-card violet'>"
        f"<div class='kpi-label'>Tổng lựa chọn khả thi</div>"
        f"<div class='kpi-value'>"
        f"{format_vn_int(res['feasible_count'])} tin</div>"
        f"<div class='kpi-sub'>Trên <b>{len(ranked_df)} quận</b> "
        f"đủ mẫu tin cậy (&ge; 3 tin khớp)</div></div>"
    )
    st.markdown(
        f"<div class='kpi-grid'>{''.join(cards_html)}{summary_card}</div>",
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.85, 1.0], gap="medium")
    with col_left:
        if ranked_df.empty:
            st.warning(
                "Chưa có quận nào đạt ngưỡng tối thiểu 3 tin khớp theo "
                "bộ tiêu chí hiện tại. Xem gợi ý điều chỉnh bên phải."
            )
        else:
            with st.container(border=True):
                st.markdown(
                    "<div class='chart-head-row'><div>"
                    "<div style='font-size:15.5px;font-weight:700;"
                    "color:#0F172A;'>Xếp hạng Quận/Huyện Đề Xuất</div>"
                    "<div style='font-size:12px;color:#64748B;"
                    "margin-top:2px;'>Chấm điểm đa tiêu chí có làm mượt "
                    "cỡ mẫu (xanh lá = Top 3 hành động)</div></div></div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    _make_decision_figure(ranked_df),
                    width="stretch",
                    theme=None,
                    config={"displaylogo": False},
                )

        if not ranked_df.empty or not low_df.empty:
            with st.expander(
                "Xem bảng số liệu xếp hạng & quận ít tin (< 3 tin)"
            ):
                if not ranked_df.empty:
                    show_cols = [
                        "quan_huyen",
                        "decision_score",
                        "match_count",
                        "match_rate_pct",
                        "q1_gia_ty",
                        "median_gia_ty",
                        "q3_gia_ty",
                        "median_dien_tich",
                        "median_don_gia",
                    ]
                    disp_df = ranked_df[show_cols].round(2).rename(
                        columns={
                            "quan_huyen": "Quận/Huyện",
                            "decision_score": "Điểm (/100)",
                            "match_count": "Tin khớp",
                            "match_rate_pct": "Tỷ lệ khớp (%)",
                            "q1_gia_ty": "Q1 giá (tỷ)",
                            "median_gia_ty": "TV giá (tỷ)",
                            "q3_gia_ty": "Q3 giá (tỷ)",
                            "median_dien_tich": "TV DT (m²)",
                            "median_don_gia": "TV Đơn giá (tr/m²)",
                        }
                    )
                    st.dataframe(disp_df, width="stretch", hide_index=True)
                if not low_df.empty:
                    st.caption(
                        "Nhóm quận có < 3 tin khớp (chỉ mang tính tham "
                        "khảo, không xếp hạng Top 3):"
                    )
                    low_cols = [
                        "quan_huyen",
                        "match_count",
                        "median_gia_ty",
                        "median_dien_tich",
                        "median_don_gia",
                    ]
                    disp_low = low_df[low_cols].round(2).rename(
                        columns={
                            "quan_huyen": "Quận/Huyện",
                            "match_count": "Tin khớp",
                            "median_gia_ty": "TV giá (tỷ)",
                            "median_dien_tich": "TV DT (m²)",
                            "median_don_gia": "TV Đơn giá (tr/m²)",
                        }
                    )
                    st.dataframe(disp_low, width="stretch", hide_index=True)

    with col_right:
        nar_li = "".join(f"<li>{s}</li>" for s in res["narrative_items"])
        st.markdown(
            f"""
            <div class="action-card">
              <div class="section-tag green">
                &#9733; Kết Luận &amp; Hành Động Đề Xuất (Decision)
              </div>
              <ul class="action-list">{nar_li}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

