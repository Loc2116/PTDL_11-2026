"""Tab 1: Phân tầng Địa lý Giá BĐS và Smart Narrative."""

import streamlit as st

from Nangcao_dashboard.action_rules import get_actions_by_type
from Nangcao_dashboard.smart_narrative import (
    build_geo_narrative,
    build_sample_warning,
    format_vn_int,
    format_vn_number,
)
from data_service import (
    BDS_TYPES,
    SORT_OPTIONS,
    compute_segment_stats,
)
from geo_charts import make_bubble_figure, make_combo_figure
from ui_theme import _shorten_district


def render_kpi_strip(summary, df_filtered, df_all_districts):
    """Hiển thị hàng 4 thẻ KPI tổng quan theo phân khúc đang lọc."""
    unit_val = f"{format_vn_number(summary['median_don_gia_tr_m2'], 1)} tr/m²"
    unit_sub = (
        f"Q1&ndash;Q3: <b>{format_vn_number(summary['q1_don_gia_tr_m2'], 0)}"
        f" &ndash; {format_vn_number(summary['q3_don_gia_tr_m2'], 0)}</b> "
        f"tr/m&sup2; &bull; DT tv: <b>"
        f"{format_vn_number(summary['median_dien_tich_m2'], 0)} m&sup2;</b>"
    )

    total_val = f"{format_vn_number(summary['median_gia_ty'], 2)} tỷ"
    ratio_mean = format_vn_number(
        summary["mean_gia_ty"] / max(summary["median_gia_ty"], 0.01), 2
    )
    total_sub = (
        f"vs Mean <b>{format_vn_number(summary['mean_gia_ty'], 2)} tỷ</b> "
        f"(gấp {ratio_mean}&times;) &bull; &le;20 tỷ: "
        f"<b>{format_vn_number(summary['pct_le_20'], 1)}%</b>"
    )

    by_unit = df_filtered.sort_values(
        by="median_don_gia", ascending=False
    ).reset_index(drop=True)
    if len(by_unit) >= 2:
        top_u = by_unit.iloc[0]
        bot_u = by_unit.iloc[-1]
        mult = format_vn_number(
            top_u["median_don_gia"] / bot_u["median_don_gia"], 1
        )
        spread_val = _shorten_district(top_u["quan_huyen"])
        spread_sub = (
            f"<b>{format_vn_number(top_u['median_don_gia'], 1)} "
            f"tr/m&sup2;</b> &bull; gấp <b>{mult}&times;</b> "
            f"{_shorten_district(bot_u['quan_huyen'])} "
            f"({format_vn_number(bot_u['median_don_gia'], 1)})"
        )
    elif len(by_unit) == 1:
        spread_val = _shorten_district(by_unit.iloc[0]["quan_huyen"])
        spread_sub = (
            f"<b>{format_vn_number(by_unit.iloc[0]['median_don_gia'], 1)}"
            f" tr/m&sup2;</b>"
        )
    else:
        spread_val = "—"
        spread_sub = "Không có dữ liệu"

    leader = df_all_districts.sort_values(
        by="count", ascending=False
    ).iloc[0]
    share = format_vn_number((leader["count"] / summary["count"]) * 100, 1)
    supply_val = f"{format_vn_int(summary['count'])} tin"
    supply_sub = (
        f"Dẫn đầu: <b>{_shorten_district(leader['quan_huyen'])}</b> "
        f"({format_vn_int(leader['count'])} tin &mdash; <b>{share}%</b>)"
    )

    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Đơn giá trung vị phân khúc</div>
            <div class="kpi-value">{unit_val}</div>
            <div class="kpi-sub">{unit_sub}</div>
          </div>
          <div class="kpi-card orange">
            <div class="kpi-label">Tổng giá trung vị phân khúc</div>
            <div class="kpi-value">{total_val}</div>
            <div class="kpi-sub">{total_sub}</div>
          </div>
          <div class="kpi-card violet">
            <div class="kpi-label">Đỉnh đơn giá &amp; độ phân hóa</div>
            <div class="kpi-value">{spread_val}</div>
            <div class="kpi-sub">{spread_sub}</div>
          </div>
          <div class="kpi-card teal">
            <div class="kpi-label">Quy mô mẫu &amp; thủ phủ nguồn cung</div>
            <div class="kpi-value">{supply_val}</div>
            <div class="kpi-sub">{supply_sub}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _on_type_change():
    """Tắt lọc >= 3 tin ở Shophouse và khôi phục lại ở loại khác."""
    st.session_state["chk_min3"] = (
        st.session_state.get("selected_type") != "Shophouse"
    )


def _render_geo_tab(df, type_counts):
    """Hiển thị tab phân tầng địa lý Giá BĐS và Smart Narrative."""
    st.markdown(
        """
        <div class="gmk-badges">
          <span class="badge badge-goal">
            <b>Goal:</b> Định vị mặt bằng giá &amp; chênh lệch vùng để tư vấn
          </span>
          <span class="badge badge-metric">
            <b>Metric:</b> Median (tr/m&sup2; &amp; tỷ VNĐ)
          </span>
          <span class="badge badge-kr">
            <b>KR:</b> ANOVA &eta;&sup2;: đơn giá 39,67% | giá log 21,99%
            (p &lt; 0,0001)
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "chk_min3" not in st.session_state:
        st.session_state["chk_min3"] = True

    with st.container(border=True):
        selected_type = st.pills(
            "Loại hình bất động sản",
            options=BDS_TYPES,
            default="Tất cả",
            selection_mode="single",
            required=True,
            key="selected_type",
            on_change=_on_type_change,
            format_func=lambda t: (
                f"{t} ({format_vn_int(type_counts.get(t, 0))})"
            ),
        )
        c_view, c_sort, c_opt = st.columns([1.4, 1.5, 1.2])
        with c_view:
            view_mode = st.segmented_control(
                "Chế độ biểu đồ",
                options=["Combo Ngang", "4 Góc phần tư"],
                default="Combo Ngang",
                selection_mode="single",
                required=True,
                key="geo_view_mode",
            )
        with c_sort:
            if view_mode == "Combo Ngang":
                sort_label = st.segmented_control(
                    "Sắp xếp theo",
                    options=list(SORT_OPTIONS.keys()),
                    default="Đơn giá",
                    selection_mode="single",
                    required=True,
                    key="geo_sort_label",
                )
            else:
                sort_label = "Đơn giá"
                st.caption("Trục X: Đơn giá • Trục Y: Tổng giá")
        with c_opt:
            min3 = st.checkbox("Quận ≥ 3 tin", key="chk_min3")
            if view_mode == "Combo Ngang":
                show_iqr = st.checkbox("Hiện Q1–Q3", value=False)
                show_all_labels = False
            else:
                show_iqr = False
                show_all_labels = st.checkbox(
                    "Hiện đủ 24 tên quận", value=False
                )

    summary, df_all_districts = compute_segment_stats(df, selected_type)
    hidden_count = int((df_all_districts["count"] < 3).sum())
    df_filtered = (
        df_all_districts[df_all_districts["count"] >= 3].copy()
        if min3
        else df_all_districts.copy()
    )
    sort_col = SORT_OPTIONS[sort_label]
    df_filtered = df_filtered.sort_values(
        by=sort_col, ascending=False
    ).reset_index(drop=True)

    render_kpi_strip(summary, df_filtered, df_all_districts)

    col_chart, col_insight = st.columns([2.1, 1.0], gap="medium")
    with col_chart:
        if view_mode == "Combo Ngang":
            chart_title = (
                "Mặt bằng Đơn giá (cột xanh) & Tổng giá trung vị "
                f"(điểm cam) — {selected_type}"
            )
            chart_sub = (
                f"Hiển thị {len(df_filtered)} quận/huyện • Đường nét "
                "đứt = Trung vị toàn phân khúc "
                f"({format_vn_number(summary['median_don_gia_tr_m2'], 1)}"
                " tr/m²)"
            )
            legend_html = (
                "<div class='inline-legend'>"
                "<span><i class='dot blue'></i>Đơn giá (tr/m²)</span>"
                "<span><i class='dot orange'></i>Tổng giá (tỷ)</span>"
                "</div>"
            )
            fig = make_combo_figure(df_filtered, summary, show_iqr)
        else:
            chart_title = (
                "Bản đồ Phân vị 4 Góc: Đơn giá vs Tổng giá — "
                f"{selected_type}"
            )
            chart_sub = (
                "Kích thước bong bóng = √Số tin • Màu sắc = Diện tích "
                "trung vị (m²) • Hai đường đứt = Trung vị phân khúc"
            )
            legend_html = ""
            fig = make_bubble_figure(
                df_filtered, summary, show_all_labels=show_all_labels
            )

        with st.container(border=True):
            st.markdown(
                f"<div class='chart-head-row'><div>"
                f"<div style='font-size:15.5px;font-weight:700;"
                f"color:#0F172A;'>{chart_title}</div>"
                f"<div style='font-size:12px;color:#64748B;"
                f"margin-top:2px;'>{chart_sub}</div></div>"
                f"{legend_html}</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                fig,
                width="stretch",
                theme=None,
                config={
                    "displaylogo": False,
                    "modeBarButtonsToRemove": [
                        "lasso2d",
                        "select2d",
                        "autoScale2d",
                    ],
                },
            )
            if view_mode == "4 Góc phần tư":
                st.markdown(
                    """
                    <div class="quad-strip">
                      <div class="quad-pill">
                        <b style="color:#1D4ED8;">↗ CAO / CAO:</b>
                        Lõi trung tâm &amp; Biệt thự (Q.1, Q.3, Q.2)
                      </div>
                      <div class="quad-pill">
                        <b style="color:#6D28D9;">↖ THẤP / CAO:</b>
                        Diện tích lớn vùng cận/ngoại thành
                      </div>
                      <div class="quad-pill">
                        <b style="color:#B45309;">↘ CAO / THẤP:</b>
                        Đơn giá cao, diện tích gọn (Q.4, Phú Nhuận)
                      </div>
                      <div class="quad-pill">
                        <b style="color:#0F766E;">↙ THẤP / THẤP:</b>
                        Vùng đệm ở thực (Q.12, Bình Tân, Nhà Bè)
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            ratio_seg = format_vn_number(
                summary["mean_gia_ty"] / max(summary["median_gia_ty"], 0.01),
                2,
            )
            st.markdown(
                f"""
                <div class="chart-footnote">
                  <span>
                    <b>Nguồn:</b>
                    <code>data_clean_notImpute.csv</code>
                    ({format_vn_int(summary['count'])} tin phân khúc
                    <b>{selected_type}</b> trên
                    {len(df_filtered)} quận/huyện).
                  </span>
                  <span class="median-pill">
                    ℹ Phân khúc này: Mean <b>
                    {format_vn_number(summary['mean_gia_ty'], 2)} tỷ</b>
                    gấp <b>{ratio_seg}&times;</b> Median <b>
                    {format_vn_number(summary['median_gia_ty'], 2)} tỷ</b>.
                  </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_insight:
        narratives = build_geo_narrative(summary, df_filtered, selected_type)
        warning_msg = build_sample_warning(
            selected_type, min3, hidden_count, df_filtered
        )
        narrative_li = "".join(f"<li>{item}</li>" for item in narratives)
        warn_html = (
            f"<div class='warn-note'>{warning_msg}</div>"
            if warning_msg
            else ""
        )
        st.markdown(
            f"""
            <div class="narrative-card">
              <div class="section-tag blue">&#10022; Smart Narrative Động</div>
              <ul class="narrative-list">{narrative_li}</ul>
              {warn_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        actions = get_actions_by_type(selected_type)
        action_li = "".join(f"<li>{item}</li>" for item in actions)
        st.markdown(
            f"""
            <div class="action-card">
              <div class="section-tag green">
                &#9733; Key Result &amp; Khuyến nghị Hành động
              </div>
              <ul class="action-list">{action_li}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

