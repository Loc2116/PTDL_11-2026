"""Biểu đồ Plotly phân tầng địa lý cho Tab 1 của Dashboard."""

import math

import plotly.graph_objects as go

from Nangcao_dashboard.smart_narrative import (
    format_vn_number,
    get_tier_label,
)
from ui_theme import _shorten_district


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
    """Chỉ gắn nhãn điểm nổi bật để tránh đè chữ ở cụm trung tâm."""
    all_qhs = df_filtered["quan_huyen"].tolist()
    if show_all or len(df_filtered) <= 10:
        return [_shorten_district(q) for q in all_qhs]

    keep = set()
    keep.update(df_filtered.nlargest(3, "median_don_gia")["quan_huyen"])
    keep.update(df_filtered.nsmallest(2, "median_don_gia")["quan_huyen"])
    keep.update(df_filtered.nlargest(3, "median_gia_ty")["quan_huyen"])
    keep.update(df_filtered.nlargest(2, "count")["quan_huyen"])
    keep.update(["Quận 4", "Quận Phú Nhuận", "Huyện Củ Chi", "Huyện Cần Giờ"])

    return [_shorten_district(q) if q in keep else "" for q in all_qhs]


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

