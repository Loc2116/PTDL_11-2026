"""Tab 3: Định giá hồi quy và kiểm tra tài sản bị overprice."""

import streamlit as st

from Nangcao_dashboard.overprice_engine import (
    COMPARE_MODEL_NAMES,
    NOI_THAT_OPTIONS,
    PHAP_LY_OPTIONS,
    PRIMARY_MODEL_NAME,
    ROAD_TIERS,
    evaluate_overprice,
)
from Nangcao_dashboard.smart_narrative import format_vn_number
from overprice_charts import (
    _make_distribution_figure,
    _make_overprice_figure,
)


OVERPRICE_LOAI_OPTIONS = (
    "Chưa rõ (tự suy)",
    "Nhà riêng",
    "Nhà mặt phố",
    "Biệt thự liền kề",
    "Shophouse",
)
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


def _apply_overprice_preset(preset_key):
    """Nạp nhanh thông số ví dụ mẫu hoặc đặt lại mặc định cho Tab 3."""
    for field, val in OVERPRICE_PRESETS[preset_key].items():
        st.session_state[field] = val


def _render_overprice_tab(df, artifacts=None):
    """Hiển thị tab định giá hồi quy và kiểm tra giá bị overprice."""
    if artifacts is None:
        from Nangcao_dashboard.overprice_engine import (
            load_valuation_artifacts,
        )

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
            <b>Goal:</b> Thẩm định giá rao bán &amp; đàm phán (Overprice)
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
                "5 thông số kiến trúc bỏ trống suy qua IterativeImputer "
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
                "Kiểm định Mô hình: Distribution Plot (y vs ŷ)"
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

