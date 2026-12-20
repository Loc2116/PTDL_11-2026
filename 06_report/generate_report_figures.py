"""Sinh 4 biểu đồ chuẩn báo cáo kỹ thuật DS111 (Chương 3 & Chương 4)."""

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from scipy.stats import ks_2samp
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "02_preprocessing"))
import Impute_Iterative as ii  # noqa: E402

OUT_DIR = REPO_ROOT / "06_report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Cấu hình font hỗ trợ đầy đủ dấu tiếng Việt và bảng màu thống nhất
plt.rcParams.update({
    "font.family": "Arial",
    "axes.unicode_minus": False,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

C_PRIMARY = "#1F4E79"
C_DARK = "#2C3E50"
C_GREEN = "#047857"
C_AMBER = "#D97706"
C_RED = "#B91C1C"
C_GRAY = "#64748B"
C_LIGHT_BLUE = "#EAF2F8"
C_LIGHT_GREEN = "#ECFDF5"
C_LIGHT_AMBER = "#FFFBEB"
C_LIGHT_GRAY = "#F8FAFC"


def vn_num(val, decimals=1):
    """Định dạng số theo quy ước tiếng Việt (phẩy thập phân, chấm nghìn)."""
    fmt = f"{val:,.{decimals}f}"
    return fmt.replace(",", "_").replace(".", ",").replace("_", ".")


def vn_formatter(decimals=1):
    """Tạo FuncFormatter định dạng nhãn trục theo quy ước tiếng Việt."""
    return FuncFormatter(lambda x, pos: vn_num(x, decimals))


def build_bds_median_df(df_raw):
    """Điền khuyết đối chứng bằng trung vị theo từng loại BĐS."""
    df_med = df_raw.copy()
    for col in ii.TARGET_IMPUTE_COLS:
        bds_med = df_raw.groupby("loai_bds")[col].median()
        global_med = df_raw[col].median()
        na_mask = df_med[col].isna()
        df_med.loc[na_mask, col] = (
            df_med.loc[na_mask, "loai_bds"].map(bds_med).fillna(global_med)
        )
    return df_med


def run_masked_cv(df_raw):
    """Chạy 5-fold masked CV so sánh IterativeImputer với BDS_Median."""
    rows = []
    for col in ii.TARGET_IMPUTE_COLS:
        obs_idx = df_raw.index[df_raw[col].notna()].to_numpy()
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        y_true_all, pred_iter_all, pred_med_all = [], [], []
        for _, val_pos in kf.split(obs_idx):
            val_idx = obs_idx[val_pos]
            df_masked = df_raw.copy()
            y_val = df_masked.loc[val_idx, col].to_numpy(dtype=float)
            df_masked.loc[val_idx, col] = np.nan

            fitted = ii.fit_iterative_imputer(
                df_masked, max_iter=25, random_state=42
            )
            df_iter = ii.transform_iterative_imputer(
                df_masked, fitted, add_flags=False
            )
            p_iter = df_iter.loc[val_idx, col].to_numpy(dtype=float)

            bds_med = df_masked.groupby("loai_bds")[col].median()
            global_med = df_masked[col].median()
            p_med = (
                df_masked.loc[val_idx, "loai_bds"]
                .map(bds_med)
                .fillna(global_med)
                .to_numpy(dtype=float)
            )

            y_true_all.append(y_val)
            pred_iter_all.append(p_iter)
            pred_med_all.append(p_med)

        y_t = np.concatenate(y_true_all)
        p_i = np.concatenate(pred_iter_all)
        p_m = np.concatenate(pred_med_all)
        rows.append({
            "feature": col,
            "n_eval": len(y_t),
            "iter_mae": mean_absolute_error(y_t, p_i),
            "med_mae": mean_absolute_error(y_t, p_m),
            "iter_rmse": np.sqrt(mean_squared_error(y_t, p_i)),
            "med_rmse": np.sqrt(mean_squared_error(y_t, p_m)),
            "iter_r2": r2_score(y_t, p_i),
            "med_r2": r2_score(y_t, p_m),
        })
    return pd.DataFrame(rows)


def _draw_box(
    ax, x, y, w, h, title, body, fc, ec, title_fc=None, lw=1.7,
    fs_title=10.3, fs_body=9.0, header_h=0.56,
):
    """Vẽ hộp quy trình bo góc với dải tiêu đề màu nổi bật."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(box)
    if title_fc:
        hdr = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=title_fc, edgecolor=ec, linewidth=lw * 0.8, zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2, y + h - header_h / 2 + 0.01, title,
            ha="center", va="center", fontsize=fs_title,
            fontweight="bold", color="white", zorder=4,
        )
        ax.text(
            x + w / 2, y + (h - header_h) / 2 - 0.01, body,
            ha="center", va="center", fontsize=fs_body,
            color=C_DARK, linespacing=1.38, zorder=4,
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, f"{title}\n{body}",
            ha="center", va="center", fontsize=fs_body,
            color=C_DARK, fontweight="bold", zorder=4,
        )


def _arrow(ax, p1, p2, color=C_DARK, lw=1.9, rad=0.0):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=7.0,head_width=4.3",
        color=color, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}", zorder=1,
    )
    ax.add_patch(arr)


def plot_fig1_pipeline():
    """Hình 1: Sơ đồ quy trình thực hiện đồ án (2 nhánh tách bạch)."""
    fig, ax = plt.subplots(figsize=(12.2, 6.0))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 6.85)
    ax.axis("off")

    ax.text(
        7.0, 6.48,
        "QUY TRÌNH THỰC HIỆN ĐỒ ÁN PHÂN TÍCH & DỰ ĐOÁN GIÁ BĐS TP.HCM",
        ha="center", va="center", fontsize=13.5, fontweight="bold",
        color=C_PRIMARY,
    )
    ax.text(
        7.0, 6.08,
        "Tách bạch nhánh EDA (chưa điền khuyết ML) và nhánh Học máy "
        "(IterativeImputer chỉ fit trên Train)",
        ha="center", va="center", fontsize=10.1, color=C_GRAY,
    )

    # Bước 1: Thu thập dữ liệu
    _draw_box(
        ax, 0.22, 2.25, 2.38, 2.55,
        "1. THU THẬP DỮ LIỆU",
        "Batdongsan.com.vn\n(14/09 – 08/11/2026)\n\n"
        "• Scrapling / Parsel\n• Lưu trữ Parquet\n• Chống trùng URL\n\n"
        "Đầu ra: 2.000 × 21",
        fc=C_LIGHT_BLUE, ec=C_PRIMARY, title_fc=C_PRIMARY,
        fs_title=9.8, fs_body=8.9, header_h=0.52,
    )

    # Bước 2: Giai đoạn A
    _draw_box(
        ax, 3.00, 2.25, 2.86, 2.55,
        "2. GIAI ĐOẠN A: LÀM SẠCH",
        "• Bỏ 128 lỗi tải, 3 trùng Mã tin\n• Bỏ 30 tin 'Thỏa thuận'\n"
        "• Bỏ Hướng nhà / ban công\n• Chuẩn hóa 24 quận/huyện\n"
        "• Regex khôi phục 847 ô\n\n"
        "1.839 × 54 (Chưa điền ML)",
        fc=C_LIGHT_BLUE, ec=C_PRIMARY, title_fc=C_DARK,
        fs_title=9.7, fs_body=8.85, header_h=0.52,
    )

    # Nhánh trên: EDA & Kiểm định
    _draw_box(
        ax, 6.38, 3.74, 4.30, 1.92,
        "3A. NHÁNH EDA & KIỂM ĐỊNH (KHÔNG ĐIỀN ML)",
        "data_clean_notImpute.csv (1.839 mẫu)\n"
        "• Đơn/đa biến (Trung vị, IQR, 24 quận)\n"
        "• Tương quan gốc vs log1p–log1p & Spearman\n"
        "• Welch ANOVA, Kruskal–Wallis, η² & χ² MNAR",
        fc=C_LIGHT_GREEN, ec=C_GREEN, title_fc=C_GREEN,
        fs_title=9.7, fs_body=8.8, header_h=0.49,
    )

    # Nhánh dưới: Giai đoạn B + Mô hình ML
    _draw_box(
        ax, 6.38, 1.18, 4.30, 2.22,
        "3B. GIAI ĐOẠN B: ĐIỀN KHUYẾT & MÔ HÌNH ML",
        "• 5-fold masked CV vs BDS_Median (1.839 mẫu)\n"
        "• Lọc 21 lệch tọa độ → 1.818 (1.454 / 364)\n"
        "• IterativeImputer (BayesianRidge) fit trên Train\n"
        "• 23 cấu hình (11 TT + 12 BB) | FS1 / FS2 / FS3\n"
        "• Đánh giá kép log1p & tỷ VNĐ + KDE Plot",
        fc=C_LIGHT_AMBER, ec=C_AMBER, title_fc=C_AMBER,
        fs_title=9.6, fs_body=8.65, header_h=0.49,
    )

    # Bước 4: Dashboard Streamlit
    _draw_box(
        ax, 11.18, 1.96, 2.60, 3.10,
        "4. DASHBOARD GMK",
        "Ứng dụng Streamlit\n3 phân hệ nghiệp vụ:\n\n"
        "• Tab 1: Định vị giá\n  24 quận (1.839 mẫu)\n"
        "• Tab 2: Gợi ý quận\n  MCDM (1.839 mẫu)\n"
        "• Tab 3: Thẩm định giá\n  FS2_55 (4 mô hình)\n\n"
        "Chuyên viên tư vấn BĐS",
        fc=C_LIGHT_BLUE, ec=C_PRIMARY, title_fc=C_PRIMARY,
        fs_title=9.8, fs_body=8.75, header_h=0.52,
    )

    # Mũi tên nối các khối
    _arrow(ax, (2.64, 3.52), (2.96, 3.52), color=C_PRIMARY)
    _arrow(ax, (5.90, 3.92), (6.34, 4.66), color=C_GREEN)
    _arrow(ax, (5.90, 3.06), (6.34, 2.28), color=C_AMBER)
    _arrow(ax, (10.72, 4.62), (11.14, 3.96), color=C_GREEN)
    _arrow(ax, (10.72, 2.34), (11.14, 3.02), color=C_AMBER)

    ax.text(5.96, 4.64, "EDA", fontsize=8.8, color=C_GREEN, fontweight="bold")
    ax.text(5.97, 2.24, "ML", fontsize=8.8, color=C_AMBER, fontweight="bold")

    # Dải phễu quy mô mẫu phía dưới cùng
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
    xs = [1.05, 1.88, 3.52, 5.18, 7.62, 10.08, 11.98]
    for (label, col), xp in zip(steps, xs):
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


def plot_fig2_eda_core(df):
    """Hình 2: Biểu đồ tổng hợp 2×2 đơn biến & đa biến cốt lõi."""
    df_work = df.copy()
    df_work["log_gia_ty"] = np.log1p(df_work["gia_ty"])
    df_work["don_gia"] = (df_work["gia_ty"] * 1000.0) / df_work["dien_tich_m2"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.9))
    fig.suptitle(
        "Phân tích đơn biến và đa biến các đặc trưng cốt lõi "
        "(n = 1.839 mẫu, chưa điền khuyết ML)",
        fontsize=13.5, fontweight="bold", color=C_PRIMARY, y=0.985,
    )

    # (a) Phân phối gia_ty gốc (zoom 0-120 tỷ) + inset log1p(gia_ty)
    ax = axes[0, 0]
    gia_zoom = df_work.loc[df_work["gia_ty"] <= 120, "gia_ty"]
    gia_zoom.plot.hist(
        bins=36, color=C_PRIMARY, alpha=0.80, edgecolor="white",
        linewidth=0.5, ax=ax,
    )
    ax.axvline(df_work["gia_ty"].median(), color=C_GREEN, lw=2.1, ls="--",
               label=f"Trung vị: {vn_num(df_work['gia_ty'].median())} tỷ")
    ax.axvline(df_work["gia_ty"].mean(), color=C_AMBER, lw=2.1, ls="-.",
               label=f"Trung bình: {vn_num(df_work['gia_ty'].mean())} tỷ")
    ax.set_ylim(0, 450)
    ax.set_title("(a) Phân phối giá rao bán gốc (lệch phải, skew = 9,87)",
                 fontsize=11.2, fontweight="bold", color=C_DARK)
    ax.set_xlabel("Giá rao bán (tỷ VNĐ, hiển thị ≤ 120 tỷ; max = 1.200 tỷ)",
                  fontsize=9.8)
    ax.set_ylabel("Số lượng tin đăng", fontsize=9.8)
    ax.tick_params(labelsize=9.2)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=9.0,
              frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Inset: log1p(gia_ty) — tách rõ khỏi legend
    ax_in = ax.inset_axes([0.42, 0.21, 0.54, 0.41])
    sns.histplot(
        df_work["log_gia_ty"], bins=26, kde=True, color=C_GREEN,
        alpha=0.55, edgecolor="white", linewidth=0.4, ax=ax_in,
    )
    ax_in.set_title("Sau log1p (skew = 0,83)", fontsize=9.4,
                    fontweight="bold", color=C_GREEN, pad=5)
    ax_in.set_xlabel("log1p(gia_ty)", fontsize=8.8)
    ax_in.set_ylabel("")
    ax_in.tick_params(labelsize=8.4)
    ax_in.grid(axis="y", linestyle=":", alpha=0.4)

    # (b) Số lượng tin theo 4 loại BĐS
    ax = axes[0, 1]
    order_bds = [
        "Nhà riêng", "Nhà mặt phố", "Biệt thự liền kề", "Shophouse"
    ]
    counts = df_work["loai_bds"].value_counts().reindex(order_bds)
    colors_bds = [C_PRIMARY, C_GREEN, C_AMBER, C_GRAY]
    bars = ax.bar(range(len(order_bds)), counts.values, color=colors_bds,
                  edgecolor="white", width=0.60)
    ax.set_xticks(range(len(order_bds)))
    ax.set_xticklabels(
        ["Nhà riêng", "Nhà mặt phố", "Biệt thự\nliền kề", "Shophouse"],
        fontsize=9.8,
    )
    ax.set_yticks([0, 200, 400, 600, 800, 1000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: vn_num(x, 0)))
    ax.tick_params(axis="y", labelsize=9.2)
    for bar, cnt in zip(bars, counts.values):
        pct = 100.0 * cnt / len(df_work)
        ax.text(
            bar.get_x() + bar.get_width() / 2, cnt + 18,
            f"{cnt}\n({vn_num(pct)}%)",
            ha="center", va="bottom", fontsize=9.6, fontweight="bold",
            color=C_DARK,
        )
    ax.set_ylim(0, 1090)
    ax.set_title("(b) Cơ cấu nguồn cung theo 4 loại hình BĐS",
                 fontsize=11.2, fontweight="bold", color=C_DARK)
    ax.set_xlabel("Loại hình bất động sản", fontsize=9.8)
    ax.set_ylabel("Số lượng tin đăng", fontsize=9.8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # (c) Boxplot log1p(gia_ty) theo 4 loại BĐS — nhãn trung vị lệch phải sạch
    ax = axes[1, 0]
    order_med = (
        df_work.groupby("loai_bds")["log_gia_ty"]
        .median()
        .sort_values()
        .index.tolist()
    )
    sns.boxplot(
        data=df_work, x="loai_bds", y="log_gia_ty", order=order_med,
        palette=[C_PRIMARY, C_GREEN, C_GRAY, C_AMBER],
        hue="loai_bds", legend=False, width=0.34, fliersize=2.8, ax=ax,
    )
    tick_gia = [2, 5, 10, 20, 50, 100, 300, 1000]
    ax.set_yticks([np.log1p(v) for v in tick_gia])
    ax.set_yticklabels([f"{vn_num(v, 0)} tỷ" for v in tick_gia], fontsize=9.2)
    short_labels = {
        "Nhà riêng": "Nhà riêng\n(n = 885)",
        "Nhà mặt phố": "Nhà mặt phố\n(n = 553)",
        "Shophouse": "Shophouse\n(n = 43)",
        "Biệt thự liền kề": "Biệt thự liền kề\n(n = 358)",
    }
    ax.set_xticks(range(len(order_med)))
    ax.set_xticklabels([short_labels[k] for k in order_med], fontsize=9.4)
    ax.set_xlim(-0.42, 3.88)
    for idx, k in enumerate(order_med):
        med_val = df_work.loc[df_work["loai_bds"] == k, "gia_ty"].median()
        dec = 2 if abs(med_val * 10 - round(med_val * 10)) > 0.01 else 1
        ax.text(
            idx + 0.21, np.log1p(med_val),
            f"TV:\n{vn_num(med_val, dec)} tỷ",
            ha="left", va="center", fontsize=8.4, fontweight="bold",
            color="white", linespacing=1.15,
            bbox={"boxstyle": "round,pad=0.22", "fc": C_DARK, "ec": "none",
                  "alpha": 0.90},
        )
    ax.set_title("(c) Tổng giá theo loại hình (thang log1p; TV = Trung vị)",
                 fontsize=11.0, fontweight="bold", color=C_DARK)
    ax.set_xlabel("Loại hình bất động sản", fontsize=9.8)
    ax.set_ylabel("Tổng giá rao bán (quy đổi tỷ VNĐ)", fontsize=9.8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # (d) Top 8 & Bottom 4 quận/huyện theo trung vị đơn giá (tr/m²)
    ax = axes[1, 1]
    qh_stats = (
        df_work.groupby("quan_huyen")
        .agg(n=("don_gia", "size"), med_dg=("don_gia", "median"))
        .sort_values("med_dg", ascending=False)
    )
    top8 = qh_stats.head(8)
    bot4 = qh_stats.tail(4)
    sel = pd.concat([bot4, top8]).sort_values("med_dg", ascending=True)
    y_pos = np.arange(len(sel))
    bar_colors = [
        C_AMBER if name in bot4.index else C_PRIMARY for name in sel.index
    ]
    bars = ax.barh(y_pos, sel["med_dg"], color=bar_colors, edgecolor="white",
                   height=0.68)
    labels_qh = [
        f"{name.replace('Quận ', 'Q. ').replace('Huyện ', 'H. ')} "
        f"(n = {int(row['n'])})"
        for name, row in sel.iterrows()
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_qh, fontsize=9.1)
    market_med = df_work["don_gia"].median()
    ax.axvline(market_med, color=C_RED, ls="--", lw=1.7)
    ax.axhline(3.5, color=C_GRAY, ls=":", lw=1.2)
    for bar, val in zip(bars, sel["med_dg"].values):
        ax.text(
            val + 5, bar.get_y() + bar.get_height() / 2,
            vn_num(val, 1), va="center", ha="left",
            fontsize=8.9, fontweight="bold", color=C_DARK,
        )
    ax.set_xlim(0, 448)
    ax.tick_params(axis="x", labelsize=9.2)
    ax.set_title("(d) Top 8 & Bottom 4 quận/huyện theo trung vị đơn giá",
                 fontsize=11.0, fontweight="bold", color=C_DARK)
    ax.set_xlabel("Trung vị đơn giá (triệu VNĐ/m²)", fontsize=9.8)
    ax.legend(
        handles=[
            mpatches.Patch(color=C_PRIMARY, label="Top 8 cao nhất"),
            mpatches.Patch(color=C_AMBER, label="Bottom 4 thấp nhất"),
            plt.Line2D([0], [0], color=C_RED, ls="--", lw=1.7,
                       label=f"TV toàn TP: {vn_num(market_med)} tr/m²"),
        ],
        loc="lower right", fontsize=8.8, frameon=True, facecolor="white",
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = OUT_DIR / "fig2_eda_core_distributions.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print("Saved:", out_path)


def plot_fig3_corr_anova(df):
    """Hình 3: Đối chiếu tương quan gốc/log1p/Spearman và Violin ANOVA."""
    df_work = df.copy()
    df_work["log_gia_ty"] = np.log1p(df_work["gia_ty"])

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.8),
                             gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.suptitle(
        "Tương quan đa biến và kiểm định khác biệt giá theo loại hình BĐS "
        "(n = 1.839, chưa điền khuyết ML)",
        fontsize=13.2, fontweight="bold", color=C_PRIMARY, y=1.01,
    )

    # (a) Grouped horizontal bar chart cho 3 loại tương quan
    ax = axes[0]
    var_labels = [
        ("dien_tich_m2", "Diện tích (n = 1.839)"),
        ("duong_vao_m", "Đường vào (n = 1.123)"),
        ("mat_tien_m", "Mặt tiền (n = 1.664)"),
        ("so_phong_ngu", "Số phòng ngủ (n = 1.384)"),
        ("so_wc", "Số WC (n = 1.290)"),
        ("so_tang", "Số tầng (n = 1.750)"),
        ("Longitude", "Kinh độ* (n = 1.839)"),
        ("Latitude", "Vĩ độ* (n = 1.839)"),
    ]
    records = []
    for col, lbl in var_labels:
        sub = df_work[[col, "gia_ty", "log_gia_ty"]].dropna()
        r_raw = sub[col].corr(sub["gia_ty"], method="pearson")
        x_t = (
            sub[col]
            if col in ["Latitude", "Longitude"]
            else np.log1p(sub[col])
        )
        r_log = x_t.corr(sub["log_gia_ty"], method="pearson")
        rho = sub[col].corr(sub["gia_ty"], method="spearman")
        records.append({
            "label": lbl, "r_raw": r_raw, "r_log": r_log, "rho": rho,
        })

    corr_df = pd.DataFrame(records).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(corr_df))
    h = 0.27
    ax.barh(y - h, corr_df["r_raw"], height=h, color=C_AMBER,
            label="Pearson (gốc – gốc)")
    ax.barh(y, corr_df["r_log"], height=h, color=C_GREEN,
            label="Pearson (log1p – log1p)")
    ax.barh(y + h, corr_df["rho"], height=h, color=C_PRIMARY,
            label="Spearman (hạng)")

    for i, row in corr_df.iterrows():
        for offset, val, col in [
            (-h, row["r_raw"], "#92400E"),
            (0, row["r_log"], C_GREEN),
            (h, row["rho"], C_PRIMARY),
        ]:
            x_txt = val + 0.015 if val >= 0 else val - 0.015
            ha = "left" if val >= 0 else "right"
            ax.text(x_txt, i + offset, vn_num(val, 2), va="center", ha=ha,
                    fontsize=8.2, fontweight="bold", color=col)

    ax.axvline(0, color=C_DARK, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(corr_df["label"], fontsize=9.4)
    ax.set_xlim(-0.22, 0.96)
    ax.xaxis.set_major_formatter(vn_formatter(1))
    ax.tick_params(axis="x", labelsize=9.2)
    ax.set_title("(a) Hiệu quả biến đổi log1p lên tương quan với giá",
                 fontsize=11.0, fontweight="bold", color=C_DARK)
    ax.set_xlabel(
        "Hệ số tương quan (r / ρ)   |* giữ nguyên thang gốc, không log1p|",
        fontsize=9.3,
    )
    ax.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    # (b) Violin + Boxplot log1p(gia_ty) theo Loại BĐS kèm kết quả kiểm định
    ax = axes[1]
    order_med = (
        df_work.groupby("loai_bds")["log_gia_ty"]
        .median()
        .sort_values()
        .index.tolist()
    )
    sns.violinplot(
        data=df_work, x="loai_bds", y="log_gia_ty", order=order_med,
        inner="box", cut=0, linewidth=1.0,
        palette=[C_PRIMARY, C_GREEN, "#94A3B8", C_AMBER],
        hue="loai_bds", legend=False, ax=ax,
    )
    tick_gia = [1, 2, 5, 10, 20, 50, 100, 300, 1000]
    ax.set_yticks([np.log1p(v) for v in tick_gia])
    ax.set_yticklabels([f"{vn_num(v, 0)} tỷ" for v in tick_gia], fontsize=9.1)
    short_labels = {
        "Nhà riêng": "Nhà riêng\n(n = 885)",
        "Nhà mặt phố": "Nhà mặt phố\n(n = 553)",
        "Shophouse": "Shophouse\n(n = 43)",
        "Biệt thự liền kề": "Biệt thự\nliền kề (n = 358)",
    }
    ax.set_xticks(range(len(order_med)))
    ax.set_xticklabels([short_labels[k] for k in order_med], fontsize=9.2)
    ax.set_ylim(0.5, np.log1p(12000))
    ax.set_title("(b) Phân bố log1p(gia_ty) & kiểm định Welch/Kruskal",
                 fontsize=11.0, fontweight="bold", color=C_DARK)
    ax.set_xlabel("Loại hình bất động sản", fontsize=9.6)
    ax.set_ylabel("Tổng giá rao bán (quy đổi tỷ VNĐ)", fontsize=9.6)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    stats_text = (
        "Kiểm định trên log1p(gia_ty):\n"
        "• Loại BĐS: F = 361,02 | H = 753,83 (η² = 36,18%)\n"
        "• Quận/Huyện (24): F = 22,62 | H = 408,37 (η² = 21,99%)\n"
        "• Pháp lý / Nội thất / Loại tin: η² = 2,87% / 1,62% / 1,18%\n"
        "(Tất cả p Welch < 0,001; biến mạnh có p < 0,0001)"
    )
    ax.text(
        0.50, 0.975, stats_text,
        transform=ax.transAxes, va="top", ha="center",
        fontsize=8.35, color=C_DARK, linespacing=1.38,
        bbox={"boxstyle": "round,pad=0.35", "fc": "white",
              "ec": C_PRIMARY, "alpha": 0.97, "lw": 1.0},
    )

    plt.tight_layout()
    out_path = OUT_DIR / "fig3_corr_and_anova.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print("Saved:", out_path)


def plot_fig4_impute_quality(df_raw, df_imp, cv_df):
    """Hình 4: So sánh phân phối điền khuyết và R² trên 5-fold masked CV."""
    df_med = build_bds_median_df(df_raw)

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.2),
                             gridspec_kw={"width_ratios": [1.06, 0.98, 1.08]})
    fig.suptitle(
        "Đánh giá chất lượng điền khuyết: IterativeImputer vs BDS_Median "
        "(n = 1.839 mẫu)",
        fontsize=13.2, fontweight="bold", color=C_PRIMARY, y=1.01,
    )

    # (a) duong_vao_m: làm nổi đỉnh nhọn giả của BDS_Median ở mốc 6,0 m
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
        "Đỉnh nhọn giả (bin 6–8 m)\nRiêng mốc 6,0 m: 401 dòng\n(+251 so với gốc)",
        xy=(7.1, 0.125), xytext=(18.2, 0.088),
        fontsize=8.2, color="#92400E", fontweight="bold", linespacing=1.28,
        arrowprops={"arrowstyle": "->", "color": C_AMBER, "lw": 1.4},
        bbox={"boxstyle": "round,pad=0.26", "fc": C_LIGHT_AMBER,
              "ec": C_AMBER, "lw": 0.9},
    )
    ax.set_title("(a) duong_vao_m (khuyết 38,93%)",
                 fontsize=10.8, fontweight="bold", color=C_DARK)
    ax.set_xlabel("Độ rộng đường vào (m, ≤ 40 m)", fontsize=9.6)
    ax.set_ylabel("Mật độ phân phối", fontsize=9.6)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # (b) mat_tien_m: so sánh độ giữ hình thái phân phối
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
        bbox={"boxstyle": "round,pad=0.26", "fc": "white",
              "ec": C_GREEN, "lw": 0.9},
    )
    ax.set_title("(b) mat_tien_m (khuyết 9,52%)",
                 fontsize=10.8, fontweight="bold", color=C_DARK)
    ax.set_xlabel("Chiều rộng mặt tiền (m, ≤ 24 m)", fontsize=9.6)
    ax.set_ylabel("")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # (c) 5-fold masked CV: R² gốc của IterativeImputer vs BDS_Median
    ax = axes[2]
    name_map = {
        "so_wc": "so_wc\n(n = 1.290)",
        "so_phong_ngu": "so_phong_ngu\n(n = 1.384)",
        "mat_tien_m": "mat_tien_m\n(n = 1.664)",
        "duong_vao_m": "duong_vao_m\n(n = 1.123)",
        "so_tang": "so_tang\n(n = 1.750)",
    }
    cv_plot = cv_df.sort_values("iter_r2", ascending=True).reset_index(drop=True)
    y = np.arange(len(cv_plot))
    h = 0.34
    ax.barh(y - h / 2, cv_plot["med_r2"], height=h, color=C_AMBER,
            label="BDS_Median")
    ax.barh(y + h / 2, cv_plot["iter_r2"], height=h, color=C_GREEN,
            label="IterativeImputer")
    ax.axvline(0, color=C_DARK, lw=1.0)
    for i, row in cv_plot.iterrows():
        val_i = row["iter_r2"]
        val_m = row["med_r2"]
        ax.text(
            val_i + 0.018, i + h / 2, vn_num(val_i, 2),
            va="center", ha="left", fontsize=8.7, fontweight="bold",
            color=C_GREEN,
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
            va="center", ha=ha_m, fontsize=8.4, fontweight="bold",
            color="#92400E",
        )
    ax.set_yticks(y)
    ax.set_yticklabels([name_map[f] for f in cv_plot["feature"]], fontsize=9.0)
    ax.set_xlim(-0.28, 1.13)
    ax.xaxis.set_major_formatter(vn_formatter(1))
    ax.tick_params(axis="x", labelsize=9.0)
    ax.set_title("(c) Sai số 5-fold masked CV (chỉ số R²)",
                 fontsize=10.8, fontweight="bold", color=C_DARK)
    ax.set_xlabel(
        "R² trên ô che thử   |* so_wc lấy 3 chữ số để tránh -0,00|",
        fontsize=8.8,
    )
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_path = OUT_DIR / "fig4_impute_quality.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print("Saved:", out_path)


def main():
    """Đọc dữ liệu sạch, tính kiểm chứng 5-fold CV và xuất 4 biểu đồ."""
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
