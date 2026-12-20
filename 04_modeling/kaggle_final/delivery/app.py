"""Dashboard Streamlit độc lập cho kết quả Kaggle."""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictor import Registry, predict
from engine import ROOT, Q, A, B, Y, ID, FIELDS, GPS

st.set_page_config(page_title="DS111 · Giá nhà TP.HCM", layout="wide")
st.title("Giá nhà TP.HCM")
out = ROOT / "results"


def table(name):
    return pd.read_csv(out / (name + ".csv"))


info = Registry().load().info
one, two, three = st.tabs(["Phân rã giá", "So sánh mô hình", "Dự đoán"])
with one:
    df = pd.read_csv(ROOT / "rows.csv")
    df["Triệu/m²"] = 1000 * df[Y] / df[A]
    df["Diện tích"] = pd.cut(df[A], [0, 50, 100, 200, float("inf")]).astype(
        str
    )
    measure = st.selectbox("Trung vị", [Y, "Triệu/m²"])
    order = st.multiselect(
        "Cấp phân rã theo thứ tự chọn",
        [Q, B, "Diện tích", "so_tang", "so_phong_ngu"],
        default=[Q, B, "Diện tích"],
    )
    floor = st.slider("Số tin tối thiểu mỗi nhánh", 1, 30, 5)
    st.write(f"Gốc · {len(df)} tin · trung vị {df[measure].median():,.2f}")

    def branch(d, depth):
        if depth == len(order):
            return
        field = order[depth]
        labels = d[field].astype("string").fillna("Thiếu")
        summary = (
            d.groupby(labels)[measure]
            .agg(["median", "size"])
            .query("size>=@floor")
            .sort_values("median", ascending=False)
        )
        if summary.empty:
            st.caption("Không đủ mẫu cho cấp tiếp theo.")
            return
        summary["Δ %"] = 100 * (summary["median"] / d[measure].median() - 1)
        st.markdown("↳ **" + field + "**")
        st.dataframe(summary)
        st.caption(
            f"Trong các nhóm đủ mẫu, {summary.index[0]} có trung vị cao nhất ({summary.iloc[0,0]:.2f}), chênh {summary.iloc[0,2]:+.1f}% so với cấp cha. Đây là thống kê mô tả."
        )
        if depth + 1 < len(order):
            key = st.selectbox(
                "Mở nhánh " + field, summary.index.tolist(), key=f"node{depth}"
            )
            branch(d[labels == key], depth + 1)

    branch(df, 0)
with two:
    st.subheader("Năm họ mô hình · bốn tập biến")
    st.dataframe(table("comparison_20"))
    st.image(str(out / "curve.png"))
    st.image(str(out / "distribution.png"))
    st.subheader("Ảnh hưởng hoán vị OOF · Tree Ensemble")
    st.bar_chart(table("influencers").head(10).set_index("feature"))
    errors = table("sample_errors")
    chosen = st.selectbox("Phân tích mã tin", errors[ID].unique().tolist())
    st.dataframe(errors[errors[ID] == chosen])
    st.dataframe(table("input_quality"))
with three:
    with st.form("estimate"):
        selected = st.selectbox("Mô hình", ["auto", *info["models"]])
        u = {A: st.number_input("Diện tích (m²)", min_value=1.0, value=80.0)}
        for k in [Q, B]:
            u[k] = st.selectbox(k, [""] + info["levels"][k])
        for k in [*FIELDS, *GPS, "Địa chỉ", "Mô tả"]:
            u[k] = st.text_input(k)
        submitted = st.form_submit_button("Ước tính")
    if submitted:
        try:
            ans = predict(u, selected)
            st.metric("Giá dự đoán", f"{ans['price']:.2f} tỷ đồng")
            st.write(
                f"Khoảng tham khảo 90% · {ans['lower']:.2f} – {ans['upper']:.2f} tỷ · {ans['model']}"
            )
            st.caption("Trường bổ sung tự động · " + ", ".join(ans["imputed"]))
            st.caption(
                "Khoảng ước lượng từ sai số ngoài fold cho nhóm input gần nhất. Củ Chi thiếu mẫu test."
            )
        except ValueError as err:
            st.error(str(err))
