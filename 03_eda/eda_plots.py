"""Hàm trực quan hóa dữ liệu phục vụ EDA_beforeImpute."""

import math

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


def configure_plot_theme():
    """Áp dụng giao diện Seaborn thống nhất cho toàn bộ biểu đồ EDA."""
    sns.set_theme(style="whitegrid", font_scale=1.0)


def plot_discrete_distributions(df, discrete_cols):
    """Vẽ Bar chart và Histogram kèm KDE cho biến định lượng rời rạc."""
    if not discrete_cols:
        return
    fig, axes = plt.subplots(
        len(discrete_cols), 2, figsize=(15, 4.0 * len(discrete_cols))
    )
    if len(discrete_cols) == 1:
        axes = [axes]

    for idx, col in enumerate(discrete_cols):
        series = df[col].dropna()
        counts = series.value_counts().sort_index()
        labels = [
            f"{int(val)}" if float(val).is_integer() else f"{val:.1f}"
            for val in counts.index
        ]

        ax_bar = axes[idx][0]
        sns.barplot(x=labels, y=counts.values, ax=ax_bar, color="#4C72B0")
        ax_bar.set_title(f"{col} - Bar chart", fontweight="bold")
        ax_bar.set_xlabel("Giá trị")
        ax_bar.set_ylabel("Tần suất")
        if len(labels) > 12:
            ax_bar.tick_params(axis="x", rotation=45)

        ax_hist = axes[idx][1]
        sns.histplot(series, kde=True, ax=ax_hist, color="#55A868", alpha=0.6)
        ax_hist.set_title(f"{col} - Histogram & KDE", fontweight="bold")
        ax_hist.set_xlabel("Giá trị")
        ax_hist.set_ylabel("Tần suất")

    fig.suptitle(
        "Biến định lượng rời rạc (Bar chart, Histogram & KDE)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.show()


def plot_continuous_distributions(df, continuous_cols):
    """Vẽ Histogram/KDE và Boxplot cho biến định lượng liên tục."""
    if not continuous_cols:
        return
    fig, axes = plt.subplots(
        len(continuous_cols), 2, figsize=(15, 3.8 * len(continuous_cols))
    )
    if len(continuous_cols) == 1:
        axes = [axes]

    for idx, col in enumerate(continuous_cols):
        series = df[col].dropna()
        mean_val = series.mean()
        median_val = series.median()
        iqr_val = series.quantile(0.75) - series.quantile(0.25)

        ax_hist = axes[idx][0]
        sns.histplot(series, kde=True, ax=ax_hist, color="#4C72B0", alpha=0.6)
        ax_hist.axvline(
            mean_val,
            color="#D62728",
            linestyle="--",
            linewidth=1.5,
            label=f"Mean: {mean_val:.2f}",
        )
        ax_hist.axvline(
            median_val,
            color="#2CA02C",
            linestyle="-",
            linewidth=1.5,
            label=f"Median: {median_val:.2f}",
        )
        ax_hist.set_title(f"{col} - Histogram & KDE", fontweight="bold")
        ax_hist.set_xlabel("Giá trị")
        ax_hist.set_ylabel("Tần suất")
        ax_hist.legend(fontsize=8.5)

        ax_box = axes[idx][1]
        sns.boxplot(x=series, ax=ax_box, color="#DD8452", fliersize=3)
        ax_box.set_title(
            f"{col} - Boxplot (IQR: {iqr_val:.2f})", fontweight="bold"
        )
        ax_box.set_xlabel("Giá trị")

    fig.suptitle(
        "Biến định lượng liên tục (Histogram, KDE & Boxplot)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.show()


def plot_nominal_distributions(df, nominal_cols):
    """Vẽ Countplot và Pie chart cho các biến định tính danh nghĩa."""
    cols = [col for col in nominal_cols if col in df.columns]
    if not cols:
        return
    fig, axes = plt.subplots(len(cols), 2, figsize=(16, 4.8 * len(cols)))
    if len(cols) == 1:
        axes = [axes]

    for idx, col in enumerate(cols):
        counts = df[col].value_counts()
        ax_cnt = axes[idx][0]
        sns.countplot(
            data=df,
            y=col,
            order=counts.index.tolist(),
            ax=ax_cnt,
            color="#4C72B0",
        )
        ax_cnt.set_title(f"{col} - Countplot", fontweight="bold")
        ax_cnt.set_xlabel("Số lượng mẫu")
        ax_cnt.set_ylabel("")
        ax_cnt.set_xlim(0, counts.max() * 1.18)

        for bar, count in zip(ax_cnt.patches, counts.values):
            pct = count / len(df) * 100
            ax_cnt.text(
                bar.get_width() + counts.max() * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{count} ({pct:.1f}%)",
                va="center",
                fontsize=9,
            )

        ax_pie = axes[idx][1]
        if len(counts) > 6:
            pie_data = pd.concat([
                counts.iloc[:5],
                pd.Series({"Khác": counts.iloc[5:].sum()}),
            ])
        else:
            pie_data = counts

        pie_data.plot.pie(
            ax=ax_pie,
            autopct="%1.1f%%",
            startangle=140,
            colors=sns.color_palette("Set2", len(pie_data)),
            textprops={"fontsize": 9},
            ylabel="",
        )
        ax_pie.set_title(f"{col} - Pie chart", fontweight="bold")

    fig.suptitle(
        "Biến định tính không thứ tự (Countplot & Pie chart)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.show()


def plot_ordinal_bar(df, col="loai_tin_chuan", ord_col="loai_tin_ord"):
    """Vẽ Bar chart cho biến định tính có thứ tự theo đúng cấp bậc."""
    if col not in df.columns:
        return
    if ord_col in df.columns:
        summary = (
            df.groupby([ord_col, col], as_index=False)
            .size()
            .sort_values(ord_col)
        )
        labels = summary[col].astype(str).tolist()
        values = summary["size"].values
    else:
        counts = df[col].value_counts()
        labels = counts.index.astype(str).tolist()
        values = counts.values

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.barplot(x=labels, y=values, ax=ax, color="#8172B3")
    ax.set_title(
        f"Biến định tính có thứ tự: {col} (Bar chart)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Cấp độ tin đăng (tăng dần theo thứ tự)")
    ax.set_ylabel("Số lượng mẫu")
    ax.set_ylim(0, values.max() * 1.15)

    for bar, count in zip(ax.patches, values):
        pct = count / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + values.max() * 0.02,
            f"{count} ({pct:.1f}%)",
            ha="center",
            fontsize=9.5,
        )

    plt.tight_layout()
    plt.show()


def plot_target_overview(df, target="gia_ty"):
    """Vẽ Histogram/KDE và Boxplot của biến mục tiêu."""
    series = df[target].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(
        series, kde=True, bins=30, ax=axes[0], color="steelblue"
    )
    axes[0].axvline(series.mean(), color="red", linestyle="--", label="Mean")
    axes[0].axvline(
        series.median(), color="green", linestyle="-", label="Median"
    )
    axes[0].set_title(f"Phân phối của {target}")
    axes[0].set_xlabel(target)
    axes[0].set_ylabel("Tần suất")
    axes[0].legend()

    sns.boxplot(x=series, ax=axes[1], color="lightcoral")
    axes[1].set_title(f"Boxplot của {target}")
    axes[1].set_xlabel(target)

    plt.tight_layout()
    plt.show()


def plot_numeric_grid(df, numeric_cols, kind="hist", n_cols=3):
    """Vẽ lưới Histogram/KDE hoặc Boxplot cho mọi biến định lượng."""
    n_rows = math.ceil(len(numeric_cols) / n_cols)
    row_h = 4.0 if kind == "hist" else 3.5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, row_h * n_rows))
    axes = np.ravel(axes)

    for idx, col in enumerate(numeric_cols):
        series = df[col].dropna()
        if kind == "hist":
            sns.histplot(series, kde=True, ax=axes[idx], color="teal")
            axes[idx].set_title(f"Phân phối: {col}")
            axes[idx].set_ylabel("Tần suất")
        else:
            sns.boxplot(x=series, ax=axes[idx], color="sandybrown")
            axes[idx].set_title(f"Boxplot: {col}")
        axes[idx].set_xlabel("")

    for extra_ax in axes[len(numeric_cols):]:
        fig.delaxes(extra_ax)

    plt.tight_layout()
    plt.show()


def plot_categorical_count_grid(df, categorical_cols, max_unique=15, n_cols=3):
    """Vẽ lưới Countplot cho các biến phân loại ít nhãn."""
    plot_cols = [
        col for col in categorical_cols if df[col].nunique() <= max_unique
    ]
    if not plot_cols:
        return
    n_rows = math.ceil(len(plot_cols) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4.5 * n_rows))
    axes = np.ravel(axes)

    for idx, col in enumerate(plot_cols):
        order = df[col].value_counts().index
        sns.countplot(
            data=df,
            x=col,
            order=order,
            ax=axes[idx],
            hue=col,
            palette="viridis",
            legend=False,
        )
        axes[idx].set_title(f"Tần suất: {col}")
        axes[idx].set_xlabel("")
        axes[idx].set_ylabel("Số lượng")
        axes[idx].tick_params(axis="x", rotation=45)

    for extra_ax in axes[len(plot_cols):]:
        fig.delaxes(extra_ax)

    plt.tight_layout()
    plt.show()


def plot_corr_heatmap(corr_df, title, figsize=(16, 13), annot_size=9):
    """Vẽ ma trận tương quan tam giác dưới bằng Heatmap."""
    mask = np.triu(np.ones_like(corr_df, dtype=bool))
    plt.figure(figsize=figsize)
    sns.heatmap(
        corr_df,
        mask=mask,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": annot_size},
        square=True,
    )
    plt.title(title, fontsize=14)
    plt.xlabel("")
    plt.ylabel("")
    plt.grid(False)
    plt.tight_layout()
    plt.show()


def plot_quad_vs_loglog(df, cols, target="gia_ty", log_target="Log_gia_ty"):
    """So sánh hồi quy bậc 2 trên thang gốc với tuyến tính Log-Log."""
    fig, axes = plt.subplots(len(cols), 2, figsize=(14, 4.5 * len(cols)))
    if len(cols) == 1:
        axes = np.array([axes])

    for idx, col in enumerate(cols):
        valid_df = df[[col, target, log_target]].dropna()
        r_sp, _ = stats.spearmanr(valid_df[col], valid_df[target])

        sns.regplot(
            data=valid_df,
            x=col,
            y=log_target,
            order=2,
            scatter_kws={"alpha": 0.35, "color": "steelblue"},
            line_kws={"color": "red", "linewidth": 2},
            ax=axes[idx, 0],
        )
        axes[idx, 0].set_title(
            f"{col} vs {log_target} (Cong bậc 2 | Spearman r={r_sp:.2f})"
        )
        axes[idx, 0].set_xlabel(col)
        axes[idx, 0].set_ylabel(log_target)

        log_x = np.log1p(valid_df[col])
        r_p, _ = stats.pearsonr(log_x, valid_df[log_target])
        sns.regplot(
            x=log_x,
            y=valid_df[log_target],
            scatter_kws={"alpha": 0.35, "color": "teal"},
            line_kws={"color": "red", "linewidth": 2},
            ax=axes[idx, 1],
        )
        axes[idx, 1].set_title(
            f"Log_{col} vs {log_target} (Tuyến tính | Pearson r={r_p:.2f})"
        )
        axes[idx, 1].set_xlabel(f"Log({col} + 1)")
        axes[idx, 1].set_ylabel(log_target)

    plt.tight_layout()
    plt.show()


def plot_cat_target_grid(
    df,
    cat_cols,
    log_target="Log_gia_ty",
    kind="box",
):
    """Vẽ Box Plot hoặc Violin Plot giá log theo nhóm biến phân loại."""
    fig = plt.figure(figsize=(16, 18))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.5, 1, 1])
    top_col = cat_cols[0]
    order_top = (
        df.groupby(top_col)[log_target]
        .median()
        .sort_values(ascending=False)
        .index
    )
    ax_top = fig.add_subplot(gs[0, :])
    if kind == "violin":
        sns.violinplot(
            data=df,
            x=log_target,
            y=top_col,
            order=order_top,
            hue=top_col,
            palette="viridis",
            inner="quartile",
            cut=0,
            legend=False,
            ax=ax_top,
        )
        top_title = (
            f"Violin Plot: Mật độ phân phối {log_target} theo Quận/Huyện"
        )
    else:
        sns.boxplot(
            data=df,
            x=log_target,
            y=top_col,
            order=order_top,
            hue=top_col,
            palette="viridis",
            legend=False,
            ax=ax_top,
        )
        top_title = f"Box Plot: Phân phối {log_target} theo Quận/Huyện"
    ax_top.set_title(top_title)
    ax_top.set_xlabel(log_target)
    ax_top.set_ylabel("")

    for idx, col in enumerate(cat_cols[1:]):
        ax = fig.add_subplot(gs[(idx // 2) + 1, idx % 2])
        order = (
            df.groupby(col)[log_target]
            .median()
            .sort_values(ascending=False)
            .index
        )
        if kind == "violin":
            sns.violinplot(
                data=df,
                x=col,
                y=log_target,
                order=order,
                hue=col,
                palette="Set2",
                inner="quartile",
                cut=0,
                legend=False,
                ax=ax,
            )
            title = f"Violin Plot: Mật độ phân phối {log_target} theo {col}"
        else:
            sns.boxplot(
                data=df,
                x=col,
                y=log_target,
                order=order,
                hue=col,
                palette="Set2",
                legend=False,
                ax=ax,
            )
            title = f"Box Plot: Phân phối {log_target} theo {col}"
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel(log_target)
        ax.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.show()
