"""Đối chiếu trực tiếp kết quả benchmark v1 (22 quận) vs v2 (24 quận)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
V1_PATH = BASE_DIR.parent / "results" / "benchmark_metrics.csv"
V2_PATH = BASE_DIR / "results" / "benchmark_metrics.csv"

FS_GROUP_MAP = {
    "1_var_LogArea": "1_var_LogArea",
    "FS1_32_CleanVIF": "FS1_CleanVIF",
    "FS2_53_WithQH": "FS2_WithQH",
    "FS2_55_WithQH": "FS2_WithQH",
    "FS3_65_SpatialExt": "FS3_SpatialExt",
    "FS3_67_SpatialExt": "FS3_SpatialExt",
}


def build_comparison():
    """Ghép cặp từng mô hình giữa v1 và v2, xuất CSV và biểu đồ."""
    sys.stdout.reconfigure(encoding="utf-8")
    v1 = pd.read_csv(V1_PATH, encoding="utf-8-sig")
    v2 = pd.read_csv(V2_PATH, encoding="utf-8-sig")

    v1["fs_key"] = v1["feature_set"].map(FS_GROUP_MAP)
    v2["fs_key"] = v2["feature_set"].map(FS_GROUP_MAP)

    keep_cols = [
        "group",
        "model",
        "fs_key",
        "n_features",
        "cv_r2_log",
        "test_r2_log",
        "test_rmse_log",
        "test_mae_log",
        "test_r2_raw",
        "test_rmse_raw",
        "test_mae_raw",
    ]
    merged = pd.merge(
        v1[keep_cols],
        v2[keep_cols],
        on=["group", "model", "fs_key"],
        suffixes=("_v1", "_v2"),
    )
    merged["delta_cv_r2_log"] = merged["cv_r2_log_v2"] - merged["cv_r2_log_v1"]
    merged["delta_test_r2_log"] = (
        merged["test_r2_log_v2"] - merged["test_r2_log_v1"]
    )
    merged["delta_test_r2_raw"] = (
        merged["test_r2_raw_v2"] - merged["test_r2_raw_v1"]
    )
    merged["delta_test_mae_raw"] = (
        merged["test_mae_raw_v2"] - merged["test_mae_raw_v1"]
    )
    merged = merged.sort_values(
        "test_r2_log_v2", ascending=False
    ).reset_index(drop=True)

    out_csv = BASE_DIR / "results" / "comparison_v1_vs_v2.csv"
    merged.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Vẽ biểu đồ so sánh Test R2(log) v1 vs v2 theo từng cấu hình
    plot_df = merged[merged["fs_key"] != "1_var_LogArea"].copy()
    plot_df["label"] = plot_df["model"] + " | " + plot_df["fs_key"]
    plot_df = plot_df.set_index("label")[
        ["test_r2_log_v1", "test_r2_log_v2"]
    ].iloc[::-1]

    plot_df.plot(
        kind="barh",
        figsize=(11, 8.5),
        color=["#94A3B8", "#1D4ED8"],
    )
    plt.title("So sánh Test R2 (log1p): v1 (22 quận+Median) vs v2 (24 quận+Iter)")
    plt.xlabel("Test R2 (log1p)")
    plt.ylabel("Mô hình & Bộ đặc trưng")
    plt.xlim(0.84, 0.915)
    plt.legend(["v1 (22 quận + Median)", "v2 (24 quận + IterativeImputer)"])
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "figures" / "05_v1_vs_v2_comparison.png", dpi=150)
    plt.close()

    n_up_r2 = int((merged["delta_test_r2_log"] > 0).sum())
    n_up_cv = int((merged["delta_cv_r2_log"] > 0).sum())
    n_up_raw = int((merged["delta_test_r2_raw"] > 0).sum())
    print(f"Tổng số cặp so sánh: {len(merged)}")
    print(f"Số mô hình tăng Test R2(log): {n_up_r2}/{len(merged)}")
    print(f"Số mô hình tăng CV5 R2(log) : {n_up_cv}/{len(merged)}")
    print(f"Số mô hình tăng Test R2(tỷ) : {n_up_raw}/{len(merged)}")
    show_cols = [
        "model",
        "fs_key",
        "test_r2_log_v1",
        "test_r2_log_v2",
        "delta_test_r2_log",
        "test_r2_raw_v1",
        "test_r2_raw_v2",
        "test_mae_raw_v1",
        "test_mae_raw_v2",
    ]
    print("\nTop bảng so sánh:")
    print(merged[show_cols].round(4).to_string(index=False))


if __name__ == "__main__":
    build_comparison()

