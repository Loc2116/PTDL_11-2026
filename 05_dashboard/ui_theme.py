"""Giao diện CSS sáng, tiêu đề và tiện ích định dạng cho dashboard."""

import streamlit as st


def _shorten_district(name):
    """Rút gọn tên quận/huyện để hiển thị gọn trên KPI và biểu đồ."""
    return (
        str(name)
        .replace("Thành phố ", "TP. ")
        .replace("Quận ", "Q.")
        .replace("Huyện ", "H.")
    )


def inject_custom_css():
    """Chèn CSS đồng bộ giao diện sáng, responsive bản HTML mẫu."""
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
    """Hiển thị tiêu đề chung (GMK badges hiển thị theo từng tab)."""
    st.markdown(
        """
        <div class="dash-header">
          <div>
            <div class="eyebrow">
              DS111 &bull; Hệ thống Hỗ trợ Chuyên viên Tư vấn BĐS TP.HCM
              &bull; Streamlit Interactive Dashboard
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

