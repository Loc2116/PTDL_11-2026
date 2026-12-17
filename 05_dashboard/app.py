"""Ứng dụng Streamlit Demo Dashboard BĐS TP.HCM (mô phỏng demo_chart.html).

Đọc trực tiếp dữ liệu sạch từ data/processed/data_clean_notImpute.csv
và gọi module Nangcao_dashboard.smart_narrative để sinh nhận xét động.
"""

from pathlib import Path
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from Nangcao_dashboard.smart_narrative import (
    build_geo_narrative,
    build_sample_warning,
    format_vn_int,
    format_vn_number,
    get_actions_by_type,
    get_tier_label,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = (
    BASE_DIR.parent / "data" / "processed" / "data_clean_notImpute.csv"
)
BDS_TYPES = [
    "Tất cả",
    "Nhà riêng",
    "Nhà mặt phố",
    "Biệt thự liền kề",
    "Shophouse",
]
SORT_OPTIONS = {
    "Đơn giá": "median_don_gia",
    "Tổng giá": "median_gia_ty",
    "Số tin": "count",
}

st.set_page_config(
    page_title="DS111 Dashboard — Phân tầng Địa lý Giá BĐS TP.HCM",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_clean_data():
    """Nạp bộ dữ liệu sạch trước điền khuyết và tính đơn giá."""
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df["don_gia_tr_m2"] = (df["gia_ty"] * 1000.0) / df["dien_tich_m2"]
    return df


def compute_segment_stats(df, bds_type):
    """Tổng hợp chỉ số toàn phân khúc và bảng thống kê từng quận."""
    sub = df if bds_type == "Tất cả" else df[df["loai_bds"] == bds_type]
    summary = {
        "count": int(len(sub)),
        "median_gia_ty": float(sub["gia_ty"].median()),
        "mean_gia_ty": float(sub["gia_ty"].mean()),
        "q1_gia_ty": float(sub["gia_ty"].quantile(0.25)),
        "q3_gia_ty": float(sub["gia_ty"].quantile(0.75)),
        "median_don_gia_tr_m2": float(sub["don_gia_tr_m2"].median()),
        "q1_don_gia_tr_m2": float(sub["don_gia_tr_m2"].quantile(0.25)),
        "q3_don_gia_tr_m2": float(sub["don_gia_tr_m2"].quantile(0.75)),
        "median_dien_tich_m2": float(sub["dien_tich_m2"].median()),
        "pct_le_20": float((sub["gia_ty"] <= 20).mean() * 100),
        "pct_gt_100": float((sub["gia_ty"] > 100).mean() * 100),
    }

    grouped = sub.groupby("quan_huyen", as_index=False).agg(
        count=("gia_ty", "count"),
        median_gia_ty=("gia_ty", "median"),
        q1_gia_ty=("gia_ty", lambda s: s.quantile(0.25)),
        q3_gia_ty=("gia_ty", lambda s: s.quantile(0.75)),
        median_don_gia=("don_gia_tr_m2", "median"),
        q1_don_gia=("don_gia_tr_m2", lambda s: s.quantile(0.25)),
        q3_don_gia=("don_gia_tr_m2", lambda s: s.quantile(0.75)),
        median_dien_tich=("dien_tich_m2", "median"),
    )
    return summary, grouped


def inject_custom_css():
    """Chèn CSS đồng bộ giao diện sáng của bản HTML mẫu."""
    st.markdown(
        """
        <style>
          @import url(
            'https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:'
            'wght@400;500;600;700&display=swap'
          );
          html, body, [class*="css"] {
            font-family: 'Be Vietnam Pro', -apple-system, sans-serif;
          }
          .stApp {
            background-color: #F4F6FA;
            color: #0F172A;
          }
          .block-container {
            max-width: 1440px;
            padding-top: 1.1rem;
            padding-bottom: 1.8rem;
          }
          .dash-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 12px;
            margin-bottom: 12px;
          }
          .eyebrow {
            font-size: 11.5px;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #1D4ED8;
            text-transform: uppercase;
            margin-bottom: 4px;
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
          }
          .badge {
            font-size: 12px;
            padding: 5px 10px;
            border-radius: 999px;
            border: 1px solid #E2E8F0;
            background: #FFFFFF;
            color: #475569;
          }
          .badge b { color: #0F172A; }
          .badge-goal { border-color: #BFDBFE; background: #EFF6FF; }
          .badge-metric { border-color: #FED7AA; background: #FFF7ED; }
          .badge-kr { border-color: #BBF7D0; background: #F0FDF4; }
          .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 12px;
            margin-bottom: 12px;
          }
          .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #1D4ED8;
            border-radius: 12px;
            padding: 13px 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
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
            font-size: 24px;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.25;
          }
          .kpi-sub {
            font-size: 12px;
            color: #64748B;
            margin-top: 4px;
          }
          .kpi-sub b { color: #475569; }
          div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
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
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid rgba(191, 219, 254, 0.9);
            border-radius: 8px;
            padding: 9px 11px;
          }
          .num-blue { color: #1D4ED8; font-weight: 700; }
          .num-orange { color: #EA580C; font-weight: 700; }
          .num-teal { color: #0F766E; font-weight: 700; }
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
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    """Hiển thị phần tiêu đề và bộ ba Goal - Metric - Key Result."""
    st.markdown(
        """
        <div class="dash-header">
          <div>
            <div class="eyebrow">
              DS111 &bull; Đồ án Phân tích Dữ liệu BĐS TP.HCM &bull;
              Streamlit Demo
            </div>
            <h1 class="dash-title">
              Phân tầng Địa lý Giá BĐS TP.HCM: Tổng giá vs Đơn giá theo
              Quận/Huyện
            </h1>
          </div>
          <div class="gmk-badges">
            <span class="badge badge-goal">
              <b>Goal:</b> Định vị mặt bằng giá &amp; chênh lệch vùng
            </span>
            <span class="badge badge-metric">
              <b>Metric:</b> Median (tr/m&sup2; &amp; tỷ VNĐ)
            </span>
            <span class="badge badge-kr">
              <b>KR:</b> ANOVA &eta;&sup2; = 21.99% (p &lt; 0.0001)
            </span>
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
        summary["mean_gia_ty"] / summary["median_gia_ty"], 2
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
        short_name = (
            top_u["quan_huyen"]
            .replace("Quận ", "Q.")
            .replace("Thành phố ", "TP. ")
            .replace("Huyện ", "H.")
        )
        spread_val = short_name
        spread_sub = (
            f"<b>{format_vn_number(top_u['median_don_gia'], 1)} "
            f"tr/m&sup2;</b> &bull; gấp <b>{mult}&times;</b> "
            f"{bot_u['quan_huyen']} "
            f"({format_vn_number(bot_u['median_don_gia'], 1)})"
        )
    elif len(by_unit) == 1:
        spread_val = by_unit.iloc[0]["quan_huyen"]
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
        f"Dẫn đầu: <b>{leader['quan_huyen']}</b> "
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
            "color": "rgba(15, 23, 42, 0.35)",
            "thickness": 1.4,
            "width": 3,
        }

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            orientation="h",
            name="Đơn giá trung vị (tr/m²)",
            y=y_labels,
            x=unit_vals,
            xaxis="x",
            marker={"color": bar_colors, "line": {"width": 0}},
            text=[format_vn_number(v, 0) for v in unit_vals],
            textposition="outside",
            textfont={"size": 11, "color": "#1E3A8A"},
            cliponaxis=False,
            error_x=error_x,
            customdata=hover_texts,
            hovertemplate="%{customdata}<extra></extra>",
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

    max_unit = max(
        max(unit_vals, default=0), summary["median_don_gia_tr_m2"]
    ) * (1.35 if show_iqr else 1.18)
    max_total = (
        max(max(total_vals, default=0), summary["median_gia_ty"]) * 1.18
    )
    chart_height = max(460, n_rows * 29 + 115)

    fig.update_layout(
        height=chart_height,
        margin={"l": 175, "r": 44, "t": 54, "b": 48},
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
            "automargin": False,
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
                "y": 0.01,
                "xanchor": "left",
                "yanchor": "bottom",
                "xshift": 5,
                "text": (
                    "Trung vị: "
                    f"{format_vn_number(summary['median_don_gia_tr_m2'], 1)}"
                    " tr/m²"
                ),
                "showarrow": False,
                "font": {"size": 11, "color": "#475569"},
                "bgcolor": "rgba(255,255,255,0.88)",
                "borderpad": 3,
            }
        ],
    )
    return fig


def make_bubble_figure(df_filtered, summary):
    """Tạo biểu đồ phân vị 4 góc phần tư Đơn giá vs Tổng giá."""
    sizes = [max(12.0, math.sqrt(c) * 3.1) for c in df_filtered["count"]]
    labels = [
        q.replace("Thành phố ", "TP. ")
        .replace("Quận ", "Q.")
        .replace("Huyện ", "H.")
        for q in df_filtered["quan_huyen"]
    ]
    hover_texts = _build_hover_texts(df_filtered, summary["count"])

    fig = go.Figure(
        data=[
            go.Scatter(
                mode="markers+text",
                x=df_filtered["median_don_gia"],
                y=df_filtered["median_gia_ty"],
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
        height=550,
        margin={"l": 64, "r": 28, "t": 32, "b": 56},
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
            "gridcolor": "#E2E8F0",
            "zeroline": False,
        },
        yaxis={
            "title": {
                "text": "Tổng giá trung vị (tỷ VNĐ)",
                "font": {"size": 12, "color": "#EA580C"},
            },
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
        annotations=[
            {
                "xref": "paper",
                "yref": "paper",
                "x": 0.99,
                "y": 0.98,
                "xanchor": "right",
                "yanchor": "top",
                "text": (
                    "↗ Đơn giá CAO • Tổng giá CAO "
                    "(Lõi trung tâm / Biệt thự)"
                ),
                "showarrow": False,
                "font": {"size": 11, "color": "#1D4ED8"},
                "bgcolor": "rgba(239,246,255,0.85)",
                "borderpad": 4,
            },
            {
                "xref": "paper",
                "yref": "paper",
                "x": 0.99,
                "y": 0.02,
                "xanchor": "right",
                "yanchor": "bottom",
                "text": (
                    "↘ Đơn giá CAO • Tổng giá THẤP "
                    "(Diện tích nhỏ: Q.4, Phú Nhuận)"
                ),
                "showarrow": False,
                "font": {"size": 11, "color": "#B45309"},
                "bgcolor": "rgba(254,243,199,0.85)",
                "borderpad": 4,
            },
            {
                "xref": "paper",
                "yref": "paper",
                "x": 0.01,
                "y": 0.02,
                "xanchor": "left",
                "yanchor": "bottom",
                "text": "↙ Đơn giá THẤP • Tổng giá THẤP (Vùng đệm ở thực)",
                "showarrow": False,
                "font": {"size": 11, "color": "#0F766E"},
                "bgcolor": "rgba(204,251,241,0.85)",
                "borderpad": 4,
            },
        ],
    )
    return fig


def _on_type_change():
    """Tự động tắt lọc >= 3 tin khi chuyển sang phân khúc Shophouse."""
    if st.session_state.get("selected_type") == "Shophouse":
        st.session_state["chk_min3"] = False


def main():
    """Điểm khởi chạy chính của ứng dụng Streamlit."""
    inject_custom_css()
    df = load_clean_data()
    render_header()

    if "chk_min3" not in st.session_state:
        st.session_state["chk_min3"] = True

    type_counts = {"Tất cả": len(df)}
    type_counts.update(df["loai_bds"].value_counts().to_dict())

    # Thanh điều khiển bộ lọc và chế độ biểu đồ
    c_type, c_view, c_sort, c_opt = st.columns([2.3, 1.3, 1.3, 1.1])
    with c_type:
        selected_type = st.selectbox(
            "Loại BĐS",
            options=BDS_TYPES,
            key="selected_type",
            on_change=_on_type_change,
            format_func=lambda t: (
                f"{t} ({format_vn_int(type_counts.get(t, 0))})"
            ),
        )
    with c_view:
        view_mode = st.radio(
            "Chế độ biểu đồ",
            options=["Combo Ngang", "4 Góc phần tư"],
            horizontal=True,
        )
    with c_sort:
        sort_label = st.radio(
            "Sắp xếp theo",
            options=list(SORT_OPTIONS.keys()),
            horizontal=True,
            disabled=(view_mode != "Combo Ngang"),
        )
    with c_opt:
        min3 = st.checkbox("Quận ≥ 3 tin", key="chk_min3")
        show_iqr = st.checkbox(
            "Hiện Q1–Q3",
            value=False,
            disabled=(view_mode != "Combo Ngang"),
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

    # Không gian chính: Biểu đồ (trái) + Smart Narrative & Khuyến nghị (phải)
    col_chart, col_insight = st.columns([2.15, 1.0], gap="medium")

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
            fig = make_combo_figure(df_filtered, summary, show_iqr)
        else:
            chart_title = (
                "Bản đồ Phân vị 4 Góc: Đơn giá vs Tổng giá — "
                f"{selected_type}"
            )
            chart_sub = (
                "Kích thước bong bóng = Số tin đăng • Màu sắc = Diện "
                "tích trung vị (m²) • Hai đường nét đứt = Trung vị "
                "toàn phân khúc"
            )
            fig = make_bubble_figure(df_filtered, summary)

        with st.container(border=True):
            st.markdown(
                f"<div style='font-size:15.5px;font-weight:700;"
                f"color:#0F172A;'>{chart_title}</div>"
                f"<div style='font-size:12px;color:#64748B;"
                f"margin-top:2px;margin-bottom:6px;'>{chart_sub}</div>",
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
            st.markdown(
                """
                <div class="chart-footnote">
                  <span>
                    <b>Nguồn dữ liệu thật:</b>
                    <code>data/processed/data_clean_notImpute.csv</code>
                    (1.839 bản ghi sạch trước điền khuyết, 24 quận/huyện).
                  </span>
                  <span class="median-pill">
                    ℹ Dùng <b>Trung vị (Median)</b> vì giá BĐS lệch phải
                    mạnh (Skewness = +9.87; Mean 27,66 tỷ gấp 2,05&times;
                    Median 13,50 tỷ).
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


if __name__ == "__main__":
    main()
