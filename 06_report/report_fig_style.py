"""Cấu hình màu sắc, định dạng số VN và helper CV cho biểu đồ DS111."""

from pathlib import Path
import sys

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "02_preprocessing"))
import Impute_Iterative as ii  # noqa: E402

OUT_DIR = REPO_ROOT / "06_report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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


def apply_report_theme():
    """Áp dụng cấu hình font hỗ trợ tiếng Việt và nền trắng chuẩn A4."""
    plt.rcParams.update({
        "font.family": "Arial",
        "axes.unicode_minus": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def vn_num(val, decimals=1):
    """Định dạng số theo quy ước tiếng Việt (phẩy thập, chấm nghìn)."""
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


def draw_box(
    ax,
    x,
    y,
    w,
    h,
    title,
    body,
    fc,
    ec,
    title_fc=None,
    lw=1.7,
    fs_title=10.3,
    fs_body=9.0,
    header_h=0.56,
):
    """Vẽ hộp quy trình bo góc với dải tiêu đề màu nổi bật."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(box)
    if title_fc:
        hdr = FancyBboxPatch(
            (x, y + h - header_h),
            w,
            header_h,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=title_fc,
            edgecolor=ec,
            linewidth=lw * 0.8,
            zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2,
            y + h - header_h / 2 + 0.01,
            title,
            ha="center",
            va="center",
            fontsize=fs_title,
            fontweight="bold",
            color="white",
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + (h - header_h) / 2 - 0.01,
            body,
            ha="center",
            va="center",
            fontsize=fs_body,
            color=C_DARK,
            linespacing=1.38,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            f"{title}\n{body}",
            ha="center",
            va="center",
            fontsize=fs_body,
            color=C_DARK,
            fontweight="bold",
            zorder=4,
        )


def draw_arrow(ax, p1, p2, color=C_DARK, lw=1.9, rad=0.0):
    """Vẽ mũi tên kết nối giữa hai khối sơ đồ quy trình."""
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=7.0,head_width=4.3",
        color=color,
        linewidth=lw,
        connectionstyle=f"arc3,rad={rad}",
        zorder=1,
    )
    ax.add_patch(arr)

