"""Ứng dụng Streamlit Demo Dashboard BĐS TP.HCM (mô phỏng demo_chart.html).

Đóng vai trò Presentation / UI Layer, nhận dữ liệu từ data_service.py,
các bộ máy quyết định từ Nangcao_dashboard/ và giao diện theo từng tab.
"""

import streamlit as st

from Nangcao_dashboard.overprice_engine import (
    load_valuation_artifacts as _load_raw_valuation_artifacts,
)
from data_service import load_clean_data as _load_raw_clean_data
from geo_charts import (  # noqa: F401
    _build_hover_texts,
    _select_bubble_labels,
    make_bubble_figure,
    make_combo_figure,
)
from overprice_charts import (  # noqa: F401
    _make_distribution_figure,
    _make_overprice_figure,
)
from tab_decision import (  # noqa: F401
    BUDGET_PRESETS,
    _make_decision_figure,
    _on_budget_preset_change,
    _render_decision_tab,
)
from tab_geo import (  # noqa: F401
    _on_type_change,
    _render_geo_tab,
    render_kpi_strip,
)
from tab_overprice import (  # noqa: F401
    OVERPRICE_LOAI_OPTIONS,
    OVERPRICE_PRESETS,
    _apply_overprice_preset,
    _render_overprice_tab,
)
from ui_theme import (  # noqa: F401
    _shorten_district,
    inject_custom_css,
    render_header,
)


st.set_page_config(
    page_title=(
        "DS111 Dashboard — Trợ lý Dữ liệu Chuyên viên Tư vấn BĐS TP.HCM"
    ),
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
        _render_overprice_tab(df, load_valuation_artifacts())


if __name__ == "__main__":
    main()
