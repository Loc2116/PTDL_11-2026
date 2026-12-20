"""Sinh 4 biểu đồ chuẩn báo cáo kỹ thuật DS111 (Chương 3 & Chương 4)."""

import sys

from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from report_fig_eda import (  # noqa: F401
    plot_fig2_eda_core,
    plot_fig3_corr_anova,
)
from report_fig_style import (  # noqa: F401
    C_AMBER,
    C_DARK,
    C_GRAY,
    C_GREEN,
    C_LIGHT_AMBER,
    C_LIGHT_BLUE,
    C_LIGHT_GRAY,
    C_LIGHT_GREEN,
    C_PRIMARY,
    C_RED,
    OUT_DIR,
    REPO_ROOT,
    _arrow,
    apply_report_theme,
    build_bds_median_df,
    draw_arrow,
    draw_box,
    run_masked_cv,
    vn_formatter,
    vn_num,
)

apply_report_theme()
_draw_box = draw_box


def plot_fig1_pipeline():
    """Hình 1: Sơ đồ quy trình thực hiện đồ án (2 nhánh tách bạch)."""
    fig, ax = plt.subplots(figsize=(12.2, 6.0))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 6.85)
    ax.axis("off")

    ax.text(
        7.0,
        6.48,
        "QUY TRÌNH THỰC HIỆN ĐỒ ÁN PHÂN TÍCH & DỰ ĐOÁN GIÁ BĐS TP.HCM",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color=C_PRIMARY,
    )
    ax.text(
        7.0,
        6.08,
        "Tách bạch nhánh EDA (chưa điền khuyết ML) và nhánh Học máy "
        "(IterativeImputer chỉ fit trên Train)",
        ha="center",
        va="center",
        fontsize=10.1,
        color=C_GRAY,
    )

    draw_box(
        ax, 0.22, 2.25, 2.38, 2.55,
        "1. THU THẬP DỮ LIỆU",
        "Batdongsan.com.vn\n(14/09 – 08/11/2026)\n\n"
        "• Scrapling / Parsel\n• Lưu trữ Parquet\n• Chống trùng URL\n\n"
        "Đầu ra: 2.000 × 21",
        fc=C_LIGHT_BLUE, ec=C_PRIMARY, title_fc=C_PRIMARY,
        fs_title=9.8, fs_body=8.9, header_h=0.52,
    )
    draw_box(
        ax, 3.00, 2.25, 2.86, 2.55,
        "2. GIAI ĐOẠN A: LÀM SẠCH",
        "• Bỏ 128 lỗi tải, 3 trùng Mã tin\n• Bỏ 30 tin 'Thỏa thuận'\n"
        "• Bỏ Hướng nhà / ban công\n• Chuẩn hóa 24 quận/huyện\n"
        "• Regex khôi phục 847 ô\n\n"
        "1.839 × 54 (Chưa điền ML)",
        fc=C_LIGHT_BLUE, ec=C_PRIMARY, title_fc=C_DARK,
        fs_title=9.7, fs_body=8.85, header_h=0.52,
    )
    draw_box(
        ax, 6.38, 3.74, 4.30, 1.92,
        "3A. NHÁNH EDA & KIỂM ĐỊNH (KHÔNG ĐIỀN ML)",
        "data_clean_notImpute.csv (1.839 mẫu)\n"
        "• Đơn/đa biến (Trung vị, IQR, 24 quận)\n"
        "• Tương quan gốc vs log1p–log1p & Spearman\n"
        "• Welch ANOVA, Kruskal–Wallis, η² & χ² MNAR",
        fc=C_LIGHT_GREEN, ec=C_GREEN, title_fc=C_GREEN,
        fs_title=9.7, fs_body=8.8, header_h=0.49,
    )
    draw_box(
        ax, 6.38, 1.18, 4.30, 2.22,
        "3B. GIAI ĐOẠN B: ĐIỀN KHUYẾT & MÔ HÌNH ML",
        "• 5-fold masked CV vs BDS_Median (1.839 mẫu)\n"
        "• Lọc 21 lệch tọa độ → 1.818 (1.454 / 364)\n"
        "• IterativeImputer (BayesianRidge) fit trên Train\n"
        "• 20 cấu hình (5 họ) | FS1–FS4 (86 biến)\n"
        "• LGBM_Tweedie dẫn đầu | Refit 1.818 mẫu",
        fc=C_LIGHT_AMBER, ec=C_AMBER, title_fc=C_AMBER,
        fs_title=9.6, fs_body=8.65, header_h=0.49,
    )
    draw_box(
        ax, 11.18, 1.96, 2.60, 3.10,
        "4. DASHBOARD GMK",
        "Ứng dụng Streamlit\n3 phân hệ nghiệp vụ:\n\n"
        "• Tab 1: Định vị giá\n  24 quận (1.839 mẫu)\n"
        "• Tab 2: Gợi ý quận\n  MCDM (1.839 mẫu)\n"
        "• Tab 3: Thẩm định giá\n  5 mô hình (định tuyến)\n\n"
        "Chuyên viên tư vấn BĐS",
        fc=C_LIGHT_BLUE, ec=C_PRIMARY, title_fc=C_PRIMARY,
        fs_title=9.8, fs_body=8.75, header_h=0.52,
    )

    draw_arrow(ax, (2.64, 3.52), (2.96, 3.52), color=C_PRIMARY)
    draw_arrow(ax, (5.90, 3.92), (6.34, 4.66), color=C_GREEN)
    draw_arrow(ax, (5.90, 3.06), (6.34, 2.28), color=C_AMBER)
    draw_arrow(ax, (10.72, 4.62), (11.14, 3.96), color=C_GREEN)
    draw_arrow(ax, (10.72, 2.34), (11.14, 3.02), color=C_AMBER)
    ax.text(5.96, 4.64, "EDA", fontsize=8.8, color=C_GREEN, fontweight="bold")
    ax.text(5.97, 2.24, "ML", fontsize=8.8, color=C_AMBER, fontweight="bold")

    strip = FancyBboxPatch(
        (0.22, 0.22), 13.56, 0.68,
        boxstyle="round,pad=0.03,rounding_size=0.1",
        facecolor=C_LIGHT_GRAY, edgecolor="#CBD5E1", linewidth=1.1, zorder=1,
    )
    ax.add_patch(strip)
    steps = [
        ("2.000 thô", C_DARK),
        ("→", C_GRAY),
        ("1.869 (bỏ lỗi & trùng)", C_DARK),
        ("→", C_GRAY),
        ("1.839 (EDA, CV Impute & Tab 1–2)", C_GREEN),
        ("→", C_GRAY),
        ("1.818 (1.454 Train / 364 Test)", C_AMBER),
    ]
    for (label, col), xp in zip(
        steps, [1.05, 1.88, 3.52, 5.18, 7.62, 10.08, 11.98]
    ):
        ax.text(
            xp, 0.56, label,
            ha="center", va="center", fontsize=9.1,
            fontweight="bold" if label != "→" else "normal",
            color=col, zorder=3,
        )

    plt.tight_layout()
    out_path = OUT_DIR / "fig1_pipeline_workflow.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print("Saved:", out_path)


def plot_fig4_impute_quality(df_raw, df_imp, cv_df):
    """Hình 4: So sánh phân phối điền khuyết và R² trên 5-fold CV."""
    df_med = build_bds_median_df(df_raw)
    fig, axes = plt.subplots(
        1, 3, figsize=(12.8, 5.2),
        gridspec_kw={"width_ratios": [1.06, 0.98, 1.08]},
    )
    fig.suptitle(
        "Đánh giá chất lượng điền khuyết: IterativeImputer vs BDS_Median "
        "(n = 1.839 mẫu)",
        fontsize=13.2, fontweight="bold", color=C_PRIMARY, y=1.01,
    )

    ax = axes[0]
    bins_dv = np.arange(0, 42, 2)
    obs_dv = df_raw["duong_vao_m"].dropna()
    ax.hist(
        obs_dv[obs_dv <= 40], bins=bins_dv, density=True,
        color=C_DARK, alpha=0.22, edgecolor=C_DARK, linewidth=0.7,
        label="Gốc quan sát (n = 1.123)",
    )
    ax.hist(
        df_med["duong_vao_m"].clip(upper=40), bins=bins_dv, density=True,
        histtype="step", color=C_AMBER, linewidth=2.1, linestyle="--",
        label="BDS_Median (n = 1.839)",
    )
    ax.hist(
        df_imp["duong_vao_m"].clip(upper=40), bins=bins_dv, density=True,
        histtype="step", color=C_GREEN, linewidth=2.2,
        label="IterativeImputer (n = 1.839)",
    )
    ax.set_ylim(0, 0.155)
    ax.yaxis.set_major_formatter(vn_formatter(2))
    ax.tick_params(labelsize=9.0)
    ax.annotate(
        "Đỉnh nhọn giả (bin 6–8 m)\n"
        "Riêng mốc 6,0 m: 401 dòng\n(+251 so với gốc)",
        xy=(7.1, 0.125), xytext=(18.2, 0.088),
        fontsize=8.2, color="#92400E", fontweight="bold", linespacing=1.28,
        arrowprops={"arrowstyle": "->", "color": C_AMBER, "lw": 1.4},
        bbox={
            "boxstyle": "round,pad=0.26",
            "fc": C_LIGHT_AMBER,
            "ec": C_AMBER,
            "lw": 0.9,
        },
    )
    ax.set_title(
        "(a) duong_vao_m (khuyết 38,93%)",
        fontsize=10.8, fontweight="bold", color=C_DARK,
    )
    ax.set_xlabel("Độ rộng đường vào (m, ≤ 40 m)", fontsize=9.6)
    ax.set_ylabel("Mật độ phân phối", fontsize=9.6)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[1]
    bins_mt = np.arange(1, 25, 1.5)
    obs_mt = df_raw["mat_tien_m"].dropna()
    ks_iter = ks_2samp(obs_mt, df_imp["mat_tien_m"])
    ks_med = ks_2samp(obs_mt, df_med["mat_tien_m"])
    ax.hist(
        obs_mt[obs_mt <= 24], bins=bins_mt, density=True,
        color=C_DARK, alpha=0.22, edgecolor=C_DARK, linewidth=0.7,
        label="Gốc quan sát (n = 1.664)",
    )
    ax.hist(
        df_med["mat_tien_m"].clip(upper=24), bins=bins_mt, density=True,
        histtype="step", color=C_AMBER, linewidth=2.1, linestyle="--",
        label=f"BDS_Median (KS = {vn_num(ks_med.statistic, 3)})",
    )
    ax.hist(
        df_imp["mat_tien_m"].clip(upper=24), bins=bins_mt, density=True,
        histtype="step", color=C_GREEN, linewidth=2.2,
        label=f"Iterative (KS = {vn_num(ks_iter.statistic, 3)})",
    )
    ax.yaxis.set_major_formatter(vn_formatter(2))
    ax.tick_params(labelsize=9.0)
    ax.text(
        0.96, 0.56,
        f"Chẩn đoán KS với gốc:\n"
        f"• Iterative: p = {vn_num(ks_iter.pvalue, 3)}\n"
        f"• BDS_Median: p = {vn_num(ks_med.pvalue, 3)}",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.4,
        color=C_DARK, linespacing=1.32,
        bbox={
            "boxstyle": "round,pad=0.26",
            "fc": "white",
            "ec": C_GREEN,
            "lw": 0.9,
        },
    )
    ax.set_title(
        "(b) mat_tien_m (khuyết 9,52%)",
        fontsize=10.8, fontweight="bold", color=C_DARK,
    )
    ax.set_xlabel("Chiều rộng mặt tiền (m, ≤ 24 m)", fontsize=9.6)
    ax.set_ylabel("")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[2]
    name_map = {
        "so_wc": "so_wc\n(n = 1.290)",
        "so_phong_ngu": "so_phong_ngu\n(n = 1.384)",
        "mat_tien_m": "mat_tien_m\n(n = 1.664)",
        "duong_vao_m": "duong_vao_m\n(n = 1.123)",
        "so_tang": "so_tang\n(n = 1.750)",
    }
    cv_plot = cv_df.sort_values("iter_r2", ascending=True).reset_index(
        drop=True
    )
    y = np.arange(len(cv_plot))
    h = 0.34
    ax.barh(
        y - h / 2, cv_plot["med_r2"], height=h, color=C_AMBER,
        label="BDS_Median",
    )
    ax.barh(
        y + h / 2, cv_plot["iter_r2"], height=h, color=C_GREEN,
        label="IterativeImputer",
    )
    ax.axvline(0, color=C_DARK, lw=1.0)
    for i, row in cv_plot.iterrows():
        val_i, val_m = row["iter_r2"], row["med_r2"]
        ax.text(
            val_i + 0.018, i + h / 2, vn_num(val_i, 2),
            va="center", ha="left", fontsize=8.7,
            fontweight="bold", color=C_GREEN,
        )
        x_m = val_m + 0.018 if val_m >= 0 else val_m - 0.018
        ha_m = "left" if val_m >= 0 else "right"
        lbl_m = (
            f"{vn_num(val_m, 3)}*"
            if -0.005 < val_m < 0
            else vn_num(val_m, 2)
        )
        ax.text(
            x_m, i - h / 2, lbl_m,
            va="center", ha=ha_m, fontsize=8.4,
            fontweight="bold", color="#92400E",
        )
    ax.set_yticks(y)
    ax.set_yticklabels([name_map[f] for f in cv_plot["feature"]], fontsize=9.0)
    ax.set_xlim(-0.28, 1.13)
    ax.xaxis.set_major_formatter(vn_formatter(1))
    ax.tick_params(axis="x", labelsize=9.0)
    ax.set_title(
        "(c) Sai số 5-fold masked CV (chỉ số R²)",
        fontsize=10.8, fontweight="bold", color=C_DARK,
    )
    ax.set_xlabel(
        "R² trên ô che thử   |* so_wc lấy 3 chữ số để tránh -0,00|",
        fontsize=8.8,
    )
    ax.legend(
        loc="lower right", fontsize=8.5, frameon=True, facecolor="white"
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_path = OUT_DIR / "fig4_impute_quality.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print("Saved:", out_path)


def main():
    """Đọc dữ liệu sạch, chạy kiểm chứng 5-fold CV và xuất 4 biểu đồ."""
    sys.stdout.reconfigure(encoding="utf-8")
    df_raw = pd.read_csv(
        REPO_ROOT / "data" / "processed" / "data_clean_notImpute.csv",
        encoding="utf-8-sig",
    )
    df_imp = pd.read_csv(
        REPO_ROOT / "data" / "processed" / "data_clean_imputed.csv",
        encoding="utf-8-sig",
    )
    cv_df = run_masked_cv(df_raw)
    print("\nBảng 5-fold masked CV:")
    print(cv_df.round(4).to_string(index=False))

    plot_fig1_pipeline()
    plot_fig2_eda_core(df_raw)
    plot_fig3_corr_anova(df_raw)
    plot_fig4_impute_quality(df_raw, df_imp, cv_df)


if __name__ == "__main__":
    main()
