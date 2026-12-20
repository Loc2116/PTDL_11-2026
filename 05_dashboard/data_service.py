"""Tầng dữ liệu và tổng hợp chỉ số cho Dashboard BĐS TP.HCM."""

from pathlib import Path

import pandas as pd

DASHBOARD_DIR = Path(__file__).resolve().parent
DATA_PATH = (
    DASHBOARD_DIR.parent
    / "data"
    / "processed"
    / "data_clean_notImpute.csv"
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


def load_clean_data(csv_path=DATA_PATH):
    """Đọc dữ liệu sạch trước điền khuyết và tính cột đơn giá."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["don_gia_tr_m2"] = (df["gia_ty"] * 1000.0) / df["dien_tich_m2"]
    return df


def compute_segment_stats(df, bds_type):
    """Tính thống kê toàn phân khúc và bảng tổng hợp theo quận."""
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

