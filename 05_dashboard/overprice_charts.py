"""Biểu đồ Plotly so sánh mô hình và phân phối lỗi cho Tab 3."""

import numpy as np
import plotly.graph_objects as go
from scipy.stats import gaussian_kde

from Nangcao_dashboard.smart_narrative import format_vn_number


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

