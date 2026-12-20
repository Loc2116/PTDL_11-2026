"""Vẽ Hình 2 (đơn/đa biến) và Hình 3 (tương quan/ANOVA) cho báo cáo."""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import seaborn as sns

from report_fig_style import (
    C_AMBER,
    C_DARK,
    C_GRAY,
    C_GREEN,
    C_PRIMARY,
    C_RED,
    OUT_DIR,
    vn_formatter,
    vn_num,
)


def plot_fig2_eda_core(df):
    """Hình 2: Biểu đồ tổng hợp 2x2 đơn biến và đa biến cốt lõi."""
    df_work = df.copy()
    df_work["log_gia_ty"] = np.log1p(df_work["gia_ty"])
    df_work["don_gia"] = (df_work["gia_ty"] * 1000.0) / df_work["dien_tich_m2"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.9))
    fig.suptitle(
        "Phân tích đơn biến và đa biến các đặc trưng cốt lõi "
        "(n = 1.839 mẫu, chưa điền khuyết ML)",
        fontsize=13.5,
        fontweight="bold",
        color=C_PRIMARY,
        y=0.985,
    )

    ax = axes[0, 0]
    gia_zoom = df_work.loc[df_work["gia_ty"] <= 120, "gia_ty"]
    gia_zoom.plot.hist(
        bins=36,
        color=C_PRIMARY,
        alpha=0.80,
        edgecolor="white",
        linewidth=0.5,
        ax=ax,
    )
    ax.axvline(
        df_work["gia_ty"].median(),
        color=C_GREEN,
        lw=2.1,
        ls="--",
        label=f"Trung vị: {vn_num(df_work['gia_ty'].median())} tỷ",
    )
    ax.axvline(
        df_work["gia_ty"].mean(),
        color=C_AMBER,
        lw=2.1,
        ls="-.",
        label=f"Trung bình: {vn_num(df_work['gia_ty'].mean())} tỷ",
    )
    ax.set_ylim(0, 450)
    ax.set_title(
        "(a) Phân phối giá rao bán gốc (lệch phải, skew = 9,87)",
        fontsize=11.2,
        fontweight="bold",
        color=C_DARK,
    )
    ax.set_xlabel(
        "Giá rao bán (tỷ VNĐ, hiển thị ≤ 120 tỷ; max = 1.200 tỷ)",
        fontsize=9.8,
    )
    ax.set_ylabel("Số lượng tin đăng", fontsize=9.8)
    ax.tick_params(labelsize=9.2)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        fontsize=9.0,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax_in = ax.inset_axes([0.42, 0.21, 0.54, 0.41])
    sns.histplot(
        df_work["log_gia_ty"],
        bins=26,
        kde=True,
        color=C_GREEN,
        alpha=0.55,
        edgecolor="white",
        linewidth=0.4,
        ax=ax_in,
    )
    ax_in.set_title(
        "Sau log1p (skew = 0,83)",
        fontsize=9.4,
        fontweight="bold",
        color=C_GREEN,
        pad=5,
    )
    ax_in.set_xlabel("log1p(gia_ty)", fontsize=8.8)
    ax_in.set_ylabel("")
    ax_in.tick_params(labelsize=8.4)
    ax_in.grid(axis="y", linestyle=":", alpha=0.4)

    ax = axes[0, 1]
    order_bds = ["Nhà riêng", "Nhà mặt phố", "Biệt thự liền kề", "Shophouse"]
    counts = df_work["loai_bds"].value_counts().reindex(order_bds)
    bars = ax.bar(
        range(len(order_bds)),
        counts.values,
        color=[C_PRIMARY, C_GREEN, C_AMBER, C_GRAY],
        edgecolor="white",
        width=0.60,
    )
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
            bar.get_x() + bar.get_width() / 2,
            cnt + 18,
            f"{cnt}\n({vn_num(pct)}%)",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color=C_DARK,
        )
    ax.set_ylim(0, 1090)
    ax.set_title(
        "(b) Cơ cấu nguồn cung theo 4 loại hình BĐS",
        fontsize=11.2,
        fontweight="bold",
        color=C_DARK,
    )
    ax.set_xlabel("Loại hình bất động sản", fontsize=9.8)
    ax.set_ylabel("Số lượng tin đăng", fontsize=9.8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[1, 0]
    order_med = (
        df_work.groupby("loai_bds")["log_gia_ty"]
        .median()
        .sort_values()
        .index.tolist()
    )
    sns.boxplot(
        data=df_work,
        x="loai_bds",
        y="log_gia_ty",
        order=order_med,
        palette=[C_PRIMARY, C_GREEN, C_GRAY, C_AMBER],
        hue="loai_bds",
        legend=False,
        width=0.34,
        fliersize=2.8,
        ax=ax,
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
            idx + 0.21,
            np.log1p(med_val),
            f"TV:\n{vn_num(med_val, dec)} tỷ",
            ha="left",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color="white",
            linespacing=1.15,
            bbox={
                "boxstyle": "round,pad=0.22",
                "fc": C_DARK,
                "ec": "none",
                "alpha": 0.90,
            },
        )
    ax.set_title(
        "(c) Tổng giá theo loại hình (thang log1p; TV = Trung vị)",
        fontsize=11.0,
        fontweight="bold",
        color=C_DARK,
    )
    ax.set_xlabel("Loại hình bất động sản", fontsize=9.8)
    ax.set_ylabel("Tổng giá rao bán (quy đổi tỷ VNĐ)", fontsize=9.8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[1, 1]
    qh_stats = (
        df_work.groupby("quan_huyen")
        .agg(n=("don_gia", "size"), med_dg=("don_gia", "median"))
        .sort_values("med_dg", ascending=False)
    )
    top8, bot4 = qh_stats.head(8), qh_stats.tail(4)
    sel = pd.concat([bot4, top8]).sort_values("med_dg", ascending=True)
    y_pos = np.arange(len(sel))
    bar_colors = [
        C_AMBER if name in bot4.index else C_PRIMARY for name in sel.index
    ]
    bars = ax.barh(
        y_pos, sel["med_dg"], color=bar_colors, edgecolor="white", height=0.68
    )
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
            val + 5,
            bar.get_y() + bar.get_height() / 2,
            vn_num(val, 1),
            va="center",
            ha="left",
            fontsize=8.9,
            fontweight="bold",
            color=C_DARK,
        )
    ax.set_xlim(0, 448)
    ax.tick_params(axis="x", labelsize=9.2)
    ax.set_title(
        "(d) Top 8 & Bottom 4 quận/huyện theo trung vị đơn giá",
        fontsize=11.0,
        fontweight="bold",
        color=C_DARK,
    )
    ax.set_xlabel("Trung vị đơn giá (triệu VNĐ/m²)", fontsize=9.8)
    ax.legend(
        handles=[
            mpatches.Patch(color=C_PRIMARY, label="Top 8 cao nhất"),
            mpatches.Patch(color=C_AMBER, label="Bottom 4 thấp nhất"),
            plt.Line2D(
                [0],
                [0],
                color=C_RED,
                ls="--",
                lw=1.7,
                label=f"TV toàn TP: {vn_num(market_med)} tr/m²",
            ),
        ],
        loc="lower right",
        fontsize=8.8,
        frameon=True,
        facecolor="white",
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = OUT_DIR / "fig2_eda_core_distributions.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print("Saved:", out_path)


def plot_fig3_corr_anova(df):
    """Hình 3: Đối chiếu tương quan gốc/log1p/Spearman và ANOVA."""
    df_work = df.copy()
    df_work["log_gia_ty"] = np.log1p(df_work["gia_ty"])

    fig, axes = plt.subplots(
        1, 2, figsize=(12.4, 5.8), gridspec_kw={"width_ratios": [1.14, 1.0]}
    )
    fig.suptitle(
        "Tương quan đa biến và kiểm định khác biệt giá theo loại hình BĐS "
        "(n = 1.839, chưa điền khuyết ML)",
        fontsize=13.2,
        fontweight="bold",
        color=C_PRIMARY,
        y=1.01,
    )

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
        x_t = (
            sub[col]
            if col in ["Latitude", "Longitude"]
            else np.log1p(sub[col])
        )
        records.append({
            "label": lbl,
            "r_raw": sub[col].corr(sub["gia_ty"], method="pearson"),
            "r_log": x_t.corr(sub["log_gia_ty"], method="pearson"),
            "rho": sub[col].corr(sub["gia_ty"], method="spearman"),
        })

    corr_df = pd.DataFrame(records).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(corr_df))
    h = 0.27
    ax.barh(
        y - h, corr_df["r_raw"], height=h, color=C_AMBER,
        label="Pearson (gốc – gốc)",
    )
    ax.barh(
        y, corr_df["r_log"], height=h, color=C_GREEN,
        label="Pearson (log1p – log1p)",
    )
    ax.barh(
        y + h, corr_df["rho"], height=h, color=C_PRIMARY,
        label="Spearman (hạng)",
    )

    for i, row in corr_df.iterrows():
        for offset, val, col in [
            (-h, row["r_raw"], "#92400E"),
            (0, row["r_log"], C_GREEN),
            (h, row["rho"], C_PRIMARY),
        ]:
            x_txt = val + 0.015 if val >= 0 else val - 0.015
            ha = "left" if val >= 0 else "right"
            ax.text(
                x_txt, i + offset, vn_num(val, 2),
                va="center", ha=ha, fontsize=8.2,
                fontweight="bold", color=col,
            )

    ax.axvline(0, color=C_DARK, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(corr_df["label"], fontsize=9.4)
    ax.set_xlim(-0.22, 0.96)
    ax.xaxis.set_major_formatter(vn_formatter(1))
    ax.tick_params(axis="x", labelsize=9.2)
    ax.set_title(
        "(a) Hiệu quả biến đổi log1p lên tương quan với giá",
        fontsize=11.0,
        fontweight="bold",
        color=C_DARK,
    )
    ax.set_xlabel(
        "Hệ số tương quan (r / ρ)   |* giữ nguyên thang gốc, không log1p|",
        fontsize=9.3,
    )
    ax.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    ax = axes[1]
    order_med = (
        df_work.groupby("loai_bds")["log_gia_ty"]
        .median()
        .sort_values()
        .index.tolist()
    )
    sns.violinplot(
        data=df_work,
        x="loai_bds",
        y="log_gia_ty",
        order=order_med,
        inner="box",
        cut=0,
        linewidth=1.0,
        palette=[C_PRIMARY, C_GREEN, "#94A3B8", C_AMBER],
        hue="loai_bds",
        legend=False,
        ax=ax,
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
    ax.set_title(
        "(b) Phân bố log1p(gia_ty) & kiểm định Welch/Kruskal",
        fontsize=11.0,
        fontweight="bold",
        color=C_DARK,
    )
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
        0.50,
        0.975,
        stats_text,
        transform=ax.transAxes,
        va="top",
        ha="center",
        fontsize=8.35,
        color=C_DARK,
        linespacing=1.38,
        bbox={
            "boxstyle": "round,pad=0.35",
            "fc": "white",
            "ec": C_PRIMARY,
            "alpha": 0.97,
            "lw": 1.0,
        },
    )

    plt.tight_layout()
    out_path = OUT_DIR / "fig3_corr_and_anova.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print("Saved:", out_path)

