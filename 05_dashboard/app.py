"""Ứng dụng Streamlit Demo Dashboard BĐS TP.HCM (mô phỏng demo_chart.html).

Đóng vai trò Presentation / UI Layer, nhận dữ liệu từ data_service.py
và các module phân tích/quyết định từ gói Nangcao_dashboard/.
"""

import math

import numpy as np
import plotly.graph_objects as go
from scipy.stats import gaussian_kde
import streamlit as st

from Nangcao_dashboard.action_rules import get_actions_by_type
from Nangcao_dashboard.decision_engine import (
    GOAL_WEIGHTS,
    evaluate_budget_decisions,
)
from Nangcao_dashboard.overprice_engine import (
    COMPARE_MODEL_NAMES,
    NOI_THAT_OPTIONS,
    PHAP_LY_OPTIONS,
    PRIMARY_MODEL_NAME,
    ROAD_TIERS,
    evaluate_overprice,
    load_valuation_artifacts as _load_raw_valuation_artifacts,
)
from Nangcao_dashboard.smart_narrative import (
    build_geo_narrative,
    build_sample_warning,
    format_vn_int,
    format_vn_number,
    get_tier_label,
)
from data_service import (
    BDS_TYPES,
    SORT_OPTIONS,
    compute_segment_stats,
    load_clean_data as _load_raw_clean_data,
)

OVERPRICE_LOAI_OPTIONS = (
    "Chưa rõ (tự suy)",
    "Nhà riêng",
    "Nhà mặt phố",
    "Biệt thự liền kề",
    "Shophouse",
)
BUDGET_PRESETS = {
    "6 tỷ": 6.0,
    "10 tỷ": 10.0,
    "15 tỷ": 15.0,
    "25 tỷ": 25.0,
    "50 tỷ": 50.0,
}
OVERPRICE_PRESETS = {
    "vd1": {
        "ov_price": 16.5,
        "ov_qh": "Quận Bình Thạnh",
        "ov_type": "Nhà riêng",
        "ov_area": 72.0,
        "ov_mt": 4.2,
        "ov_dv": 5.0,
        "ov_pn": 4,
        "ov_tang": 4,
        "ov_pl": "Sổ đỏ/Sổ hồng",
        "ov_nt": "Đầy đủ",
        "ov_road": "Hẻm/Nội bộ (service/unclassified)",
        "ov_vh": "Không",
        "ov_hxh": "Có",
    },
    "vd2": {
        "ov_price": 23.0,
        "ov_qh": "Quận 7",
        "ov_type": "Nhà mặt phố",
        "ov_area": 105.0,
        "ov_mt": 5.0,
        "ov_dv": 12.0,
        "ov_pn": 4,
        "ov_tang": 4,
        "ov_pl": "Sổ đỏ/Sổ hồng",
        "ov_nt": "Cơ bản",
        "ov_road": "Khu dân cư (residential)",
        "ov_vh": "Có",
        "ov_hxh": "Có",
    },
    "vd3": {
        "ov_price": 4.6,
        "ov_qh": "Huyện Nhà Bè",
        "ov_type": "Nhà riêng",
        "ov_area": 68.0,
        "ov_mt": None,
        "ov_dv": None,
        "ov_pn": 3,
        "ov_tang": 2,
        "ov_pl": "Sổ đỏ/Sổ hồng",
        "ov_nt": "Đầy đủ",
        "ov_road": "Không rõ (tự suy theo khu vực)",
        "ov_vh": "Không rõ",
        "ov_hxh": "Có",
    },
    "reset": {
        "ov_price": 14.5,
        "ov_qh": "Huyện Bình Chánh",
        "ov_type": "Nhà riêng",
        "ov_area": 75.0,
        "ov_mt": None,
        "ov_dv": None,
        "ov_pn": None,
        "ov_tang": None,
        "ov_pl": "Sổ đỏ/Sổ hồng",
        "ov_nt": "Chưa rõ",
        "ov_road": "Không rõ (tự suy theo khu vực)",
        "ov_vh": "Không rõ",
        "ov_hxh": "Không rõ",
        "ov_model": PRIMARY_MODEL_NAME,
    },
}

st.set_page_config(
    page_title="DS111 Dashboard — Trợ lý Dữ liệu Chuyên viên Tư vấn BĐS TP.HCM",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_clean_data():
    """Cache dữ liệu sạch đọc từ tầng data_service."""
    return _load_raw_clean_data()


@st.cache_resource
def load_valuation_artifacts():
    """Cache mô hình hồi quy và tập tham chiếu từ model_registry."""
    return _load_raw_valuation_artifacts()


def _shorten_district(name):
    """Rút gọn tên quận/huyện để hiển thị gọn trên KPI và biểu đồ."""
    return (
        str(name)
        .replace("Thành phố ", "TP. ")
        .replace("Quận ", "Q.")
        .replace("Huyện ", "H.")
    )


def inject_custom_css():
    """Chèn CSS đồng bộ giao diện sáng và responsive của bản HTML mẫu."""
    st.markdown(
        """
        <style>
          @import url(
            'https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:'
            'wght@400;500;600;700&display=swap'
          );
          :root { color-scheme: light; }
          html, body, [class*="css"] {
            font-family: 'Be Vietnam Pro', -apple-system, sans-serif;
          }
          .stApp {
            background-color: #F4F6FA;
            color: #0F172A;
          }
          .block-container {
            max-width: 1440px;
            padding-top: 1.0rem;
            padding-bottom: 1.8rem;
          }
          .dash-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 8px;
          }
          .eyebrow {
            font-size: 11.5px;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #1D4ED8;
            text-transform: uppercase;
            margin-bottom: 3px;
          }
          .dash-title {
            font-size: 21px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #0F172A;
            margin: 0;
            line-height: 1.3;
          }
          .gmk-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 10px;
          }
          .badge {
            font-size: 12px;
            padding: 5px 10px;
            border-radius: 999px;
            border: 1px solid #E2E8F0;
            background: #FFFFFF;
            color: #475569;
            white-space: nowrap;
          }
          .badge b { color: #0F172A; }
          .badge-goal { border-color: #BFDBFE; background: #EFF6FF; }
          .badge-metric { border-color: #FED7AA; background: #FFF7ED; }
          .badge-kr { border-color: #BBF7D0; background: #F0FDF4; }
          .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin-bottom: 12px;
          }
          .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #1D4ED8;
            border-radius: 12px;
            padding: 13px 16px;
            min-height: 114px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05),
                        0 4px 12px rgba(15, 23, 42, 0.03);
            transition: transform 150ms ease, box-shadow 150ms ease;
          }
          .kpi-card:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.07);
          }
          .kpi-card.orange { border-top-color: #EA580C; }
          .kpi-card.violet { border-top-color: #6D28D9; }
          .kpi-card.teal { border-top-color: #0F766E; }
          .kpi-label {
            font-size: 11.5px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475569;
            margin-bottom: 4px;
          }
          .kpi-value {
            font-size: 23px;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            color: #0F172A;
            line-height: 1.25;
          }
          .kpi-sub {
            font-size: 12px;
            color: #64748B;
            margin-top: 4px;
            font-variant-numeric: tabular-nums;
          }
          .kpi-sub b { color: #475569; }
          div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
          }
          div[data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 6px;
          }
          button[data-baseweb="tab"] {
            font-weight: 600;
            font-size: 13.5px;
            padding: 8px 14px;
          }
          .chart-head-row {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 6px;
          }
          .inline-legend {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            font-size: 12px;
            color: #475569;
            font-weight: 500;
          }
          .inline-legend span {
            display: inline-flex;
            align-items: center;
            gap: 6px;
          }
          .dot {
            width: 10px;
            height: 10px;
            border-radius: 3px;
            display: inline-block;
          }
          .dot.blue { background: #1D4ED8; }
          .dot.orange {
            background: #EA580C;
            border-radius: 50%;
            border: 2px solid #FFFFFF;
            box-shadow: 0 0 0 1px #EA580C;
          }
          .quad-strip {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 6px;
            margin: 6px 0 8px;
          }
          .quad-pill {
            font-size: 11.5px;
            padding: 5px 9px;
            border-radius: 8px;
            border: 1px solid #E2E8F0;
            background: #F8FAFC;
            color: #334155;
          }
          .narrative-card {
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 4px solid #3B82F6;
            border-radius: 12px;
            padding: 15px 16px;
            margin-bottom: 14px;
          }
          .action-card {
            background: #F0FDF4;
            border: 1px solid #BBF7D0;
            border-left: 4px solid #16A34A;
            border-radius: 12px;
            padding: 15px 16px;
          }
          .section-tag {
            font-size: 11.5px;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 10px;
          }
          .section-tag.blue { color: #1D4ED8; }
          .section-tag.green { color: #15803D; }
          .narrative-list {
            list-style: none;
            padding: 0;
            margin: 0;
            display: flex;
            flex-direction: column;
            gap: 9px;
            font-size: 13px;
            line-height: 1.55;
            color: #0F172A;
          }
          .narrative-list li {
            background: rgba(255, 255, 255, 0.8);
            border: 1px solid rgba(191, 219, 254, 0.9);
            border-radius: 8px;
            padding: 9px 11px;
          }
          .num-blue {
            color: #1D4ED8;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
          }
          .num-orange {
            color: #EA580C;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
          }
          .num-teal {
            color: #0F766E;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
          }
          .warn-note {
            margin-top: 10px;
            font-size: 12px;
            color: #B45309;
            background: #FEF3C7;
            border: 1px solid #FDE68A;
            border-radius: 8px;
            padding: 7px 10px;
          }
          .action-list {
            list-style: none;
            padding: 0;
            margin: 0;
            display: flex;
            flex-direction: column;
            gap: 8px;
            font-size: 12.8px;
            line-height: 1.5;
            color: #0F172A;
          }
          .action-list li {
            padding-left: 15px;
            position: relative;
          }
          .action-list li::before {
            content: "▸";
            position: absolute;
            left: 0;
            color: #16A34A;
            font-weight: 700;
          }
          .chart-footnote {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
            font-size: 11.5px;
            color: #64748B;
            padding-top: 8px;
            border-top: 1px solid #E2E8F0;
          }
          .median-pill {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 999px;
            padding: 3px 10px;
            color: #475569;
          }
          @media (max-width: 1120px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
          }
          @media (max-width: 640px) {
            .kpi-grid { grid-template-columns: 1fr; }
            .quad-strip { grid-template-columns: 1fr; }
            .block-container { padding-left: 0.9rem; padding-right: 0.9rem; }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    """Hiển thị tiêu đề chung gọn gàng (GMK badges hiển thị theo từng tab)."""
    st.markdown(
        """
        <div class="dash-header">
          <div>
            <div class="eyebrow">
              DS111 &bull; Hệ thống Hỗ trợ Chuyên viên Tư vấn BĐS TP.HCM &bull;
              Streamlit Interactive Dashboard
            </div>
            <h1 class="dash-title">
              Trợ lý Phân tích Mặt bằng Giá, Sàng lọc Rổ hàng &amp;
              Thẩm định Giá BĐS TP.HCM
            </h1>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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


def _build_hover_texts(df_ordered, total_count):
    """Tạo chuỗi HTML tooltip chi tiết cho từng quận/huyện."""
    texts = []
    for _, row in df_ordered.iterrows():
        share = format_vn_number((row["count"] / total_count) * 100, 1)
        tier = get_tier_label(row["median_don_gia"])
        warn = ""
        if row["count"] < 10:
            warn = (
                f"<br><span style='color:#D97706'>⚠ Mẫu nhỏ "
                f"(n={int(row['count'])}), cân nhắc khi so sánh</span>"
            )
        texts.append(
            f"<b>{row['quan_huyen']}</b> • <i>{tier}</i><br>"
            f"• Đơn giá trung vị: <b>"
            f"{format_vn_number(row['median_don_gia'], 1)} tr/m²</b> "
            f"(Q1–Q3: {format_vn_number(row['q1_don_gia'], 0)}–"
            f"{format_vn_number(row['q3_don_gia'], 0)})<br>"
            f"• Tổng giá trung vị: <b>"
            f"{format_vn_number(row['median_gia_ty'], 2)} tỷ VNĐ</b> "
            f"(Q1–Q3: {format_vn_number(row['q1_gia_ty'], 1)}–"
            f"{format_vn_number(row['q3_gia_ty'], 1)})<br>"
            f"• Diện tích trung vị: <b>"
            f"{format_vn_number(row['median_dien_tich'], 1)} m²</b> | "
            f"Số tin: <b>{int(row['count'])}</b> ({share}%)" + warn
        )
    return texts


def make_combo_figure(df_filtered, summary, show_iqr):
    """Tạo biểu đồ kết hợp cột ngang (đơn giá) và điểm (tổng giá)."""
    ordered = df_filtered.iloc[::-1].reset_index(drop=True)
    y_labels = [
        (
            f"{r['quan_huyen']}  (n={int(r['count'])})"
            f"{'*' if r['count'] < 10 else ''}"
        )
        for _, r in ordered.iterrows()
    ]
    unit_vals = ordered["median_don_gia"].tolist()
    q3_vals = ordered["q3_don_gia"].tolist()
    total_vals = ordered["median_gia_ty"].tolist()

    bar_colors = []
    n_rows = len(ordered)
    for idx, (_, row) in enumerate(ordered.iterrows()):
        if row["count"] < 3:
            bar_colors.append("rgba(148, 163, 184, 0.55)")
        elif row["count"] < 10:
            bar_colors.append("rgba(59, 130, 246, 0.55)")
        elif idx >= n_rows - 3:
            bar_colors.append("#1D4ED8")
        else:
            bar_colors.append("#3B82F6")

    hover_texts = _build_hover_texts(ordered, summary["count"])
    error_x = None
    if show_iqr:
        error_x = {
            "type": "data",
            "symmetric": False,
            "array": [
                max(0.0, r["q3_don_gia"] - r["median_don_gia"])
                for _, r in ordered.iterrows()
            ],
            "arrayminus": [
                max(0.0, r["median_don_gia"] - r["q1_don_gia"])
                for _, r in ordered.iterrows()
            ],
            "color": "rgba(15, 23, 42, 0.42)",
            "thickness": 1.5,
            "width": 3,
        }
        max_unit = (
            max(max(q3_vals, default=0), summary["median_don_gia_tr_m2"])
            * 1.15
        )
    else:
        max_unit = (
            max(max(unit_vals, default=0), summary["median_don_gia_tr_m2"])
            * 1.18
        )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            orientation="h",
            name="Đơn giá trung vị (tr/m²)",
            y=y_labels,
            x=unit_vals,
            xaxis="x",
            marker={"color": bar_colors, "line": {"width": 0}},
            text=(
                None
                if show_iqr
                else [format_vn_number(v, 0) for v in unit_vals]
            ),
            textposition="none" if show_iqr else "outside",
            textfont={"size": 11, "color": "#1E3A8A"},
            cliponaxis=False,
            error_x=error_x,
            customdata=hover_texts,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )
    if show_iqr:
        text_xs = [
            max(u, q3) + max_unit * 0.014
            for u, q3 in zip(unit_vals, q3_vals)
        ]
        fig.add_trace(
            go.Scatter(
                mode="text",
                y=y_labels,
                x=text_xs,
                xaxis="x",
                text=[format_vn_number(v, 0) for v in unit_vals],
                textposition="middle right",
                textfont={"size": 10.5, "color": "#1E3A8A"},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Scatter(
            mode="markers",
            name="Tổng giá trung vị (tỷ VNĐ)",
            y=y_labels,
            x=total_vals,
            xaxis="x2",
            marker={
                "color": "#EA580C",
                "size": 11,
                "symbol": "circle",
                "line": {"color": "#FFFFFF", "width": 2},
            },
            customdata=hover_texts,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )

    max_total = (
        max(max(total_vals, default=0), summary["median_gia_ty"]) * 1.18
    )
    chart_height = max(460, n_rows * 29 + 120)

    fig.update_layout(
        height=chart_height,
        margin={"l": 16, "r": 50, "t": 54, "b": 48},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={
            "family": "Be Vietnam Pro, sans-serif",
            "color": "#0F172A",
            "size": 12,
        },
        showlegend=False,
        bargap=0.28,
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "bordercolor": "#CBD5E1",
            "font": {"size": 12, "color": "#0F172A"},
        },
        yaxis={
            "automargin": True,
            "tickfont": {"size": 11.5, "color": "#1E293B"},
            "gridcolor": "#F1F5F9",
            "zeroline": False,
        },
        xaxis={
            "title": {
                "text": "Đơn giá trung vị (triệu VNĐ / m²)",
                "font": {"size": 12, "color": "#1D4ED8"},
                "standoff": 8,
            },
            "range": [0, max_unit],
            "gridcolor": "#E2E8F0",
            "zerolinecolor": "#CBD5E1",
            "tickfont": {"size": 11, "color": "#475569"},
        },
        xaxis2={
            "title": {
                "text": "Tổng giá trung vị (tỷ VNĐ)",
                "font": {"size": 12, "color": "#EA580C"},
                "standoff": 6,
            },
            "overlaying": "x",
            "side": "top",
            "range": [0, max_total],
            "showgrid": False,
            "zeroline": False,
            "tickfont": {"size": 11, "color": "#C2410C"},
        },
        shapes=[
            {
                "type": "line",
                "xref": "x",
                "yref": "paper",
                "x0": summary["median_don_gia_tr_m2"],
                "x1": summary["median_don_gia_tr_m2"],
                "y0": 0,
                "y1": 1,
                "line": {"color": "#64748B", "width": 1.5, "dash": "dash"},
            }
        ],
        annotations=[
            {
                "xref": "x",
                "yref": "paper",
                "x": summary["median_don_gia_tr_m2"],
                "y": 0.99,
                "xanchor": "left",
                "yanchor": "top",
                "xshift": 5,
                "text": (
                    "Trung vị: "
                    f"{format_vn_number(summary['median_don_gia_tr_m2'], 1)}"
                    " tr/m²"
                ),
                "showarrow": False,
                "font": {"size": 11, "color": "#475569"},
                "bgcolor": "rgba(255,255,255,0.92)",
                "borderpad": 3,
            }
        ],
    )
    return fig


def _select_bubble_labels(df_filtered, show_all=False):
    """Chỉ gắn nhãn các điểm nổi bật để tránh đè chữ ở cụm trung tâm."""
    all_qhs = df_filtered["quan_huyen"].tolist()
    if show_all or len(df_filtered) <= 10:
        return [_shorten_district(q) for q in all_qhs]

    keep = set()
    keep.update(df_filtered.nlargest(3, "median_don_gia")["quan_huyen"])
    keep.update(df_filtered.nsmallest(2, "median_don_gia")["quan_huyen"])
    keep.update(df_filtered.nlargest(3, "median_gia_ty")["quan_huyen"])
    keep.update(df_filtered.nlargest(2, "count")["quan_huyen"])
    keep.update(["Quận 4", "Quận Phú Nhuận", "Huyện Củ Chi", "Huyện Cần Giờ"])

    return [
        _shorten_district(q) if q in keep else ""
        for q in all_qhs
    ]


def make_bubble_figure(df_filtered, summary, show_all_labels=False):
    """Tạo biểu đồ phân vị 4 góc phần tư Đơn giá vs Tổng giá."""
    sizes = [max(12.0, math.sqrt(c) * 3.1) for c in df_filtered["count"]]
    labels = _select_bubble_labels(df_filtered, show_all=show_all_labels)
    hover_texts = _build_hover_texts(df_filtered, summary["count"])

    x_vals = df_filtered["median_don_gia"]
    y_vals = df_filtered["median_gia_ty"]
    max_x = max(float(x_vals.max()), summary["median_don_gia_tr_m2"])
    max_y = max(float(y_vals.max()), summary["median_gia_ty"])

    fig = go.Figure(
        data=[
            go.Scatter(
                mode="markers+text",
                x=x_vals,
                y=y_vals,
                text=labels,
                textposition="top center",
                textfont={"size": 10.5, "color": "#1E293B"},
                marker={
                    "size": sizes,
                    "color": df_filtered["median_dien_tich"],
                    "colorscale": [
                        [0, "#93C5FD"],
                        [0.45, "#2563EB"],
                        [1, "#EA580C"],
                    ],
                    "showscale": True,
                    "colorbar": {
                        "title": {
                            "text": "DT trung vị (m²)",
                            "font": {"size": 11},
                        },
                        "thickness": 12,
                        "len": 0.72,
                    },
                    "opacity": 0.86,
                    "line": {"color": "#FFFFFF", "width": 1.5},
                },
                customdata=hover_texts,
                hovertemplate="%{customdata}<extra></extra>",
            )
        ]
    )

    fig.update_layout(
        height=520,
        margin={"l": 64, "r": 28, "t": 24, "b": 54},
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
            "title": {
                "text": "Đơn giá trung vị (triệu VNĐ / m²)",
                "font": {"size": 12, "color": "#1D4ED8"},
            },
            "range": [-max_x * 0.04, max_x * 1.12],
            "gridcolor": "#E2E8F0",
            "zeroline": False,
        },
        yaxis={
            "title": {
                "text": "Tổng giá trung vị (tỷ VNĐ)",
                "font": {"size": 12, "color": "#EA580C"},
            },
            "range": [-max_y * 0.05, max_y * 1.15],
            "gridcolor": "#E2E8F0",
            "zeroline": False,
        },
        shapes=[
            {
                "type": "line",
                "xref": "x",
                "yref": "paper",
                "x0": summary["median_don_gia_tr_m2"],
                "x1": summary["median_don_gia_tr_m2"],
                "y0": 0,
                "y1": 1,
                "line": {"color": "#94A3B8", "width": 1.4, "dash": "dash"},
            },
            {
                "type": "line",
                "xref": "paper",
                "yref": "y",
                "x0": 0,
                "x1": 1,
                "y0": summary["median_gia_ty"],
                "y1": summary["median_gia_ty"],
                "line": {"color": "#94A3B8", "width": 1.4, "dash": "dash"},
            },
        ],
    )
    return fig


def _on_type_change():
    """Tắt lọc >= 3 tin ở Shophouse và khôi phục lại ở các phân khúc khác."""
    st.session_state["chk_min3"] = (
        st.session_state.get("selected_type") != "Shophouse"
    )


def _render_geo_tab(df, type_counts):
    """Hiển thị tab phân tầng địa lý Giá BĐS và Smart Narrative."""
    st.markdown(
        """
        <div class="gmk-badges">
          <span class="badge badge-goal">
            <b>Goal:</b> Định vị mặt bằng giá &amp; chênh lệch vùng để tư vấn khách
          </span>
          <span class="badge badge-metric">
            <b>Metric:</b> Median (tr/m&sup2; &amp; tỷ VNĐ)
          </span>
          <span class="badge badge-kr">
            <b>KR:</b> ANOVA &eta;&sup2;: đơn giá 39,67% | giá log 21,99% (p &lt; 0,0001)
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
                "Xem bảng số liệu xếp hạng & quận ít tin tham khảo (< 3 tin)"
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


def _apply_overprice_preset(preset_key):
    """Nạp nhanh thông số ví dụ mẫu hoặc đặt lại mặc định cho Tab 3."""
    for field, val in OVERPRICE_PRESETS[preset_key].items():
        st.session_state[field] = val


def _make_overprice_figure(res):
    """Vẽ biểu đồ so sánh giá rao bán với ước lượng của các mô hình."""
    labels = ["Giá rao bán (Nhập)"]
    values = [res["asking_ty"]]
    colors = ["#EA580C"]
    hover_texts = [
        f"<b>Giá rao bán nhập vào</b><br>"
        f"• Mức giá: <b>{format_vn_number(res['asking_ty'], 2)} tỷ</b><br>"
        f"• Đơn giá: <b>{format_vn_number(res['ask_unit'], 1)} tr/m²</b>"
    ]

    order_models = [
        ("LGBM_Tweedie", "LGBM Tweedie (FS4)"),
        ("XGB", "XGBoost (FS4)"),
        ("OLS", "OLS (FS4)"),
        ("Poly", "Poly3 Ridge (FS3)"),
        ("Simple", "Simple Linear (FS1)"),
    ]
    for m_key, m_label in order_models:
        if m_key not in res["preds"]:
            continue
        info = res["preds"][m_key]
        tag = " ★" if m_key == res["selected_model"] else ""
        labels.append(f"{m_label}{tag}")
        values.append(info["pred_ty"])
        colors.append(
            "#1D4ED8" if m_key == res["selected_model"] else "#60A5FA"
        )
        diff_m = (
            (res["asking_ty"] - info["pred_ty"])
            / max(info["pred_ty"], 0.05)
        ) * 100.0
        sign_m = "+" if diff_m >= 0 else ""
        hover_texts.append(
            f"<b>{m_key}</b> ({info['group']})<br>"
            f"• Giá ước lượng: <b>{format_vn_number(info['pred_ty'], 2)} "
            f"tỷ</b><br>"
            f"• Khoảng tham chiếu 90% (OOF log): <b>"
            f"{format_vn_number(info['band_lo'], 2)} – "
            f"{format_vn_number(info['band_hi'], 2)} tỷ</b><br>"
            f"• Chênh giá rao: <b>{sign_m}{format_vn_number(diff_m, 1)}%</b>"
            f" | Test R²(log): <b>"
            f"{format_vn_number(info['test_r2_log'], 3)}</b>"
        )

    fair_ty = res["fair_ty"]
    max_x = max(max(values), fair_ty * 1.2) * 1.20
    x_anchor = "left" if fair_ty < max_x * 0.25 else "center"

    fig = go.Figure(
        data=[
            go.Bar(
                orientation="h",
                y=labels[::-1],
                x=values[::-1],
                marker={"color": colors[::-1], "line": {"width": 0}},
                text=[f"{format_vn_number(v, 2)} tỷ" for v in values[::-1]],
                textposition="outside",
                cliponaxis=False,
                customdata=hover_texts[::-1],
                hovertemplate="%{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=315,
        margin={"l": 16, "r": 65, "t": 44, "b": 42},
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
            "title": "Giá bất động sản (tỷ VNĐ)",
            "range": [0, max_x],
            "gridcolor": "#E2E8F0",
        },
        yaxis={"automargin": True, "gridcolor": "#F1F5F9"},
        shapes=[
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": fair_ty * 0.85,
                "x1": fair_ty * 1.15,
                "y0": 0,
                "y1": 1,
                "fillcolor": "rgba(22, 163, 74, 0.12)",
                "line": {"width": 0},
                "layer": "below",
            },
            {
                "type": "line",
                "xref": "x",
                "yref": "paper",
                "x0": fair_ty,
                "x1": fair_ty,
                "y0": 0,
                "y1": 1,
                "line": {"color": "#16A34A", "width": 1.8, "dash": "dash"},
            },
        ],
        annotations=[
            {
                "xref": "x",
                "yref": "paper",
                "x": fair_ty,
                "y": 1.03,
                "xanchor": x_anchor,
                "yanchor": "bottom",
                "text": (
                    f"Vùng hợp lý ±15% "
                    f"({format_vn_number(fair_ty * 0.85, 1)}–"
                    f"{format_vn_number(fair_ty * 1.15, 1)} tỷ)"
                ),
                "showarrow": False,
                "font": {"size": 11, "color": "#15803D"},
            }
        ],
    )
    return fig


def _make_distribution_figure(test_preds_df, selected_model):
    """Vẽ Distribution Plot (y thực vs y_hat) trên tập Hold-out Test."""
    col_map = {
        "LGBM_Tweedie": "pred_log_LGBM_Tweedie",
        "XGB": "pred_log_XGB",
        "OLS": "pred_log_OLS",
        "Poly": "pred_log_Poly",
        "Simple": "pred_log_Simple",
    }
    y_true = np.log1p(test_preds_df["gia_ty"].to_numpy(dtype=float))
    x_grid = np.linspace(
        float(y_true.min()) - 0.3, float(y_true.max()) + 0.3, 220
    )

    fig = go.Figure()
    series_list = [("Actual y (Test 364 mẫu)", y_true, "#0F172A", "solid")]
    p_col = col_map.get(selected_model, col_map["LGBM_Tweedie"])
    if p_col in test_preds_df.columns:
        series_list.append(
            (
                f"Predicted {selected_model}",
                test_preds_df[p_col].to_numpy(dtype=float),
                "#1D4ED8",
                "solid",
            )
        )
    if selected_model != "OLS":
        trad_col = col_map["OLS"]
        if trad_col in test_preds_df.columns:
            series_list.append(
                (
                    "Predicted OLS FS4 (TT)",
                    test_preds_df[trad_col].to_numpy(dtype=float),
                    "#EA580C",
                    "dash",
                )
            )

    for label, vals, color, dash in series_list:
        kde = gaussian_kde(vals)
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=kde(x_grid),
                mode="lines",
                name=label,
                line={"color": color, "width": 2.2, "dash": dash},
            )
        )

    fig.update_layout(
        height=310,
        margin={"l": 52, "r": 20, "t": 32, "b": 44},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={
            "family": "Be Vietnam Pro, sans-serif",
            "color": "#0F172A",
            "size": 12,
        },
        legend={"orientation": "h", "y": 1.12, "x": 0},
        xaxis={"title": "log1p(gia_ty)", "gridcolor": "#E2E8F0"},
        yaxis={"title": "Mật độ (Density)", "gridcolor": "#E2E8F0"},
    )
    return fig


def _render_overprice_tab(df):
    """Hiển thị tab định giá hồi quy và kiểm tra căn nhà có bị overprice."""
    artifacts = load_valuation_artifacts()
    districts = sorted(df["quan_huyen"].dropna().unique().tolist())

    for field, val in OVERPRICE_PRESETS["reset"].items():
        if field not in st.session_state:
            st.session_state[field] = val
    active_model = st.session_state["ov_model"]
    active_m_row = artifacts["metrics"][
        artifacts["metrics"]["model"] == active_model
    ].iloc[0]
    r2_badge = format_vn_number(active_m_row["test_r2_log"], 3)

    st.markdown(
        f"""
        <div class="gmk-badges">
          <span class="badge badge-goal">
            <b>Goal:</b> Thẩm định giá rao bán &amp; hỗ trợ đàm phán (Overprice)
          </span>
          <span class="badge badge-metric">
            <b>Metric:</b> Chênh lệch % vs {active_model}
            (Test R&sup2; = {r2_badge})
          </span>
          <span class="badge badge-kr">
            <b>KR:</b> Ngưỡng hợp lý &plusmn;15% &amp; đối chứng Truyền thống
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        p1, p2, p3, p4 = st.columns([1.2, 1.2, 1.2, 1.0])
        p1.button(
            "VD 1: Nhà riêng Bình Thạnh",
            width="stretch",
            on_click=_apply_overprice_preset,
            args=("vd1",),
        )
        p2.button(
            "VD 2: Nhà phố Quận 7",
            width="stretch",
            on_click=_apply_overprice_preset,
            args=("vd2",),
        )
        p3.button(
            "VD 3: Nhà riêng Nhà Bè",
            width="stretch",
            on_click=_apply_overprice_preset,
            args=("vd3",),
        )
        p4.button(
            "Đặt lại mặc định",
            width="stretch",
            on_click=_apply_overprice_preset,
            args=("reset",),
        )

        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.15, 1.15])
        with c1:
            asking_price = st.number_input(
                "Giá rao bán (tỷ VNĐ) *",
                min_value=0.5,
                max_value=1500.0,
                step=0.5,
                help="Bắt buộc nhập giá rao bán cần kiểm tra.",
                key="ov_price",
            )
            quan_huyen = st.selectbox(
                "Quận / Huyện",
                options=["Chưa chọn (dùng nền chung)"] + districts,
                help="Có thể bỏ qua để dùng mặt bằng nền chung.",
                key="ov_qh",
            )
            loai_bds = st.selectbox(
                "Loại hình BĐS",
                options=OVERPRICE_LOAI_OPTIONS,
                key="ov_type",
            )
        with c2:
            dien_tich = st.number_input(
                "Diện tích đất (m²)",
                min_value=10.0,
                max_value=5000.0,
                step=1.0,
                placeholder="Trống = trung vị",
                help="Xóa trống ô này để tự điền trung vị khu vực.",
                key="ov_area",
            )
            mat_tien = st.number_input(
                "Mặt tiền (m)",
                min_value=1.0,
                max_value=100.0,
                step=0.5,
                placeholder="Trống = trung vị",
                key="ov_mt",
            )
            duong_vao = st.number_input(
                "Đường vào (m)",
                min_value=1.0,
                max_value=100.0,
                step=0.5,
                placeholder="Trống = trung vị",
                key="ov_dv",
            )
        with c3:
            so_phong_ngu = st.number_input(
                "Số phòng ngủ",
                min_value=1,
                max_value=50,
                step=1,
                placeholder="Trống = trung vị",
                key="ov_pn",
            )
            so_tang = st.number_input(
                "Số tầng",
                min_value=1,
                max_value=30,
                step=1,
                placeholder="Trống = trung vị",
                key="ov_tang",
            )
            road_tier = st.selectbox(
                "Vị trí đường (OSM)",
                options=ROAD_TIERS,
                key="ov_road",
            )
        with c4:
            phap_ly = st.selectbox(
                "Pháp lý",
                options=PHAP_LY_OPTIONS,
                key="ov_pl",
            )
            noi_that = st.selectbox(
                "Nội thất",
                options=NOI_THAT_OPTIONS,
                key="ov_nt",
            )
            selected_model = st.selectbox(
                "Mô hình định giá chính",
                options=list(COMPARE_MODEL_NAMES),
                key="ov_model",
            )

        c_flag1, c_flag2, c_note = st.columns([1.3, 1.3, 2.0])
        with c_flag1:
            co_via_he = st.radio(
                "Có vỉa hè?",
                options=["Không rõ", "Có", "Không"],
                horizontal=True,
                key="ov_vh",
            )
        with c_flag2:
            hem_xe_hoi = st.radio(
                "Hẻm xe hơi / ô tô?",
                options=["Không rõ", "Có", "Không"],
                horizontal=True,
                key="ov_hxh",
            )
        with c_note:
            st.caption(
                "Mọi thông số trừ Giá rao bán đều có thể để trống; "
                "5 thông số kiến trúc bỏ trống được suy qua IterativeImputer "
                "(các biến phụ/GIS lấy theo phân khúc hoặc GPS gần nhất) "
                "và bật cờ _missing."
            )

    if asking_price is None or asking_price <= 0:
        st.info(
            "Vui lòng nhập **Giá rao bán (tỷ VNĐ) > 0** hoặc bấm một "
            "**Ví dụ nhanh** ở trên để kiểm tra Overprice."
        )
        return

    user_input = {
        "quan_huyen": quan_huyen,
        "loai_bds": loai_bds,
        "dien_tich_m2": dien_tich,
        "mat_tien_m": mat_tien,
        "duong_vao_m": duong_vao,
        "so_phong_ngu": so_phong_ngu,
        "so_tang": so_tang,
        "phap_ly_nhom": phap_ly,
        "noi_that_nhom": noi_that,
        "osm_road_tier": road_tier,
        "co_via_he": co_via_he,
        "hem_xe_hoi": hem_xe_hoi,
    }
    res = evaluate_overprice(
        artifacts=artifacts,
        user_input=user_input,
        asking_price_ty=asking_price,
        df_market=df,
        selected_model=selected_model,
    )

    if res["meta"]["pair_warning"]:
        st.warning(res["meta"]["pair_warning"])
    if res["meta"]["filled_notes"]:
        st.caption(
            "Thông số tự điền/mặc định: "
            + " • ".join(res["meta"]["filled_notes"])
        )

    sign_str = "+" if res["diff_ty"] >= 0 else ""
    primary_info = res["preds"][res["selected_model"]]
    verdict_color = {
        "red": "#DC2626",
        "orange": "#EA580C",
        "blue": "#1D4ED8",
        "green": "#15803D",
    }[res["tone"]]

    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card orange">
            <div class="kpi-label">Giá rao bán nhập vào</div>
            <div class="kpi-value">
              {format_vn_number(res['asking_ty'], 2)} tỷ
            </div>
            <div class="kpi-sub">
              Đơn giá: <b>{format_vn_number(res['ask_unit'], 1)} tr/m²</b>
              &bull; DT: <b>
              {format_vn_number(res['meta']['area_m2'], 0)} m²</b>
            </div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">
              Định giá ({res['selected_model']})
            </div>
            <div class="kpi-value">
              {format_vn_number(res['fair_ty'], 2)} tỷ
            </div>
            <div class="kpi-sub">
              Đơn giá: <b>{format_vn_number(res['fair_unit'], 1)} tr/m²</b>
              &bull; Test R²: <b>
              {format_vn_number(primary_info['test_r2_log'], 3)}</b>
            </div>
          </div>
          <div class="kpi-card violet">
            <div class="kpi-label">Chênh lệch vs thị trường</div>
            <div class="kpi-value">
              {sign_str}{format_vn_number(res['diff_pct'], 1)}%
            </div>
            <div class="kpi-sub">
              Chênh: <b>{sign_str}{format_vn_number(res['diff_ty'], 2)}
              tỷ</b> &bull; TV nhóm: <b>
              {format_vn_number(res['peer_med_ty'], 1)} tỷ</b>
            </div>
          </div>
          <div class="kpi-card teal">
            <div class="kpi-label">Kết luận định giá (Decision)</div>
            <div class="kpi-value" style="color:{verdict_color};
                 font-size:18px;">
              {res['verdict']}
            </div>
            <div class="kpi-sub">{res['verdict_desc']}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.75, 1.0], gap="medium")
    with col_left:
        with st.container(border=True):
            st.markdown(
                "<div style='font-size:15.5px;font-weight:700;"
                "color:#0F172A;'>Đối chiếu Giá Rao Bán vs Dự Báo 5 Họ Mô "
                "Hình (kaggle_final)</div>"
                "<div style='font-size:12px;color:#64748B;"
                "margin-top:2px;margin-bottom:4px;'>Vùng xanh lá là "
                "biên độ hợp lý ±15% • Di chuột xem khoảng tham chiếu "
                "90% ngoài fold</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                _make_overprice_figure(res),
                width="stretch",
                theme=None,
                config={"displaylogo": False},
            )
            st.markdown(
                "<div class='chart-footnote'>"
                "<span><b>Nguồn mô hình chính thức:</b> Nạp 5 mô hình "
                "<code>kaggle_final/delivery/</code> (refit 1.818 mẫu), "
                "định tuyến tự động theo mức thông tin nhập (đầy đủ → "
                "<code>LGBM_Tweedie FS4</code>, Test MAE = 5,94 tỷ, "
                "R² log = 0,9189).</span></div>",
                unsafe_allow_html=True,
            )

        with st.expander("Bảng đối chiếu 5 mô hình & khoảng sai số 90%"):
            comp_rows = [
                {
                    "Mô hình": m_name,
                    "Bộ biến": info["feature_set"],
                    "Nhóm": info["group"],
                    "Dự đoán (tỷ)": round(info["pred_ty"], 2),
                    "Khoảng 90% OOF (tỷ)": (
                        f"{format_vn_number(info['band_lo'], 1)} – "
                        f"{format_vn_number(info['band_hi'], 1)}"
                    ),
                    "Test R² (log)": round(info["test_r2_log"], 4),
                    "Test R² (tỷ)": round(info["test_r2_raw"], 4),
                    "CV5 R² (log)": round(info["cv_r2_log"], 4),
                    "Test MAE (tỷ)": round(info["test_mae_raw"], 2),
                }
                for m_name, info in res["preds"].items()
            ]
            st.dataframe(comp_rows, width="stretch", hide_index=True)

        if artifacts.get("test_preds") is not None:
            with st.expander(
                "Kiểm định Mô hình: Distribution Plot (y vs ŷ) & Phương pháp"
            ):
                st.plotly_chart(
                    _make_distribution_figure(
                        artifacts["test_preds"], selected_model
                    ),
                    width="stretch",
                    theme=None,
                    config={"displaylogo": False},
                )
                st.caption(
                    "• MSE lấy chuẩn theo đường hồi quy; R² lấy chuẩn theo "
                    "đường trung bình. Độ trùng khớp cao giữa hai đường "
                    "KDE cho thấy mô hình không underfit. Encoding: "
                    "OrdinalEncoder (Loại tin) & OneHotEncoder (Loại BĐS, "
                    "Pháp lý, Nội thất, Đường OSM, 24 Quận)."
                )

    with col_right:
        dec_li = "".join(f"<li>{item}</li>" for item in res["decisions"])
        st.markdown(
            f"""
            <div class="narrative-card">
              <div class="section-tag blue">
                &#10022; Phân Tích &amp; Decision Định Giá
              </div>
              <ul class="narrative-list">{dec_li}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main():
    """Điểm khởi chạy chính của ứng dụng Streamlit."""
    inject_custom_css()
    df = load_clean_data()
    render_header()

    type_counts = {"Tất cả": len(df)}
    type_counts.update(df["loai_bds"].value_counts().to_dict())

    tab_geo, tab_dec, tab_over = st.tabs(
        [
            "📊 Phân tầng Địa lý & Smart Narrative",
            "🎯 Decision Support — Gợi ý theo Ngân sách",
            "🏷️ Định giá & Kiểm tra Overprice",
        ]
    )
    with tab_geo:
        _render_geo_tab(df, type_counts)
    with tab_dec:
        _render_decision_tab(df)
    with tab_over:
        _render_overprice_tab(df)


if __name__ == "__main__":
    main()
