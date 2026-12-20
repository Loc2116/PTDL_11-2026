"""Hàm thống kê và kiểm định giả thuyết phục vụ EDA_beforeImpute."""

import numpy as np
import pandas as pd
from scipy import stats

TARGET_COL = "gia_ty"
LOG_TARGET_COL = f"Log_{TARGET_COL}"
DATE_COLS = ["ngay_dang", "ngay_het_han"]

RAW_DROP_COLS = [
    "Link",
    "Tiêu đề",
    "Mặt tiền",
    "Đường vào",
    "Số phòng ngủ",
    "Số phòng tắm, vệ sinh",
    "Số tầng",
    "Pháp lý",
    "Ngày đăng",
    "Diện tích",
    "Khoảng giá",
]

FINAL_DROP_COLS = [
    "Mã tin",
    "Địa chỉ",
    "Ngày hết hạn",
    "Mô tả",
    "ngay_dang",
    "ngay_het_han",
    "loai_tin_chuan",
    "loai_tin_ord",
    "Nội thất",
]

DISCRETE_COLS = ["so_phong_ngu", "so_wc", "so_tang"]
CONTINUOUS_COLS = [
    "dien_tich_m2",
    "gia_ty",
    "mat_tien_m",
    "duong_vao_m",
    "Latitude",
    "Longitude",
]
ORDINAL_COLS = ["loai_tin_chuan", "loai_tin_ord"]
ENCODED_PREFIXES = ("loai_bds_", "phap_ly_nhom_", "noi_that_nhom_")
MAIN_NOMINAL_COLS = [
    "quan_huyen",
    "loai_bds",
    "phap_ly_nhom",
    "noi_that_nhom",
]
CLEAN_CAT_COLS = MAIN_NOMINAL_COLS + ["loai_tin_chuan"]
STRONG_NUM_COLS = [
    "dien_tich_m2",
    "duong_vao_m",
    "mat_tien_m",
    "so_wc",
    "so_phong_ngu",
]


def parse_date_columns(df, date_cols=DATE_COLS):
    """Chuyển danh sách cột ngày dạng chuỗi sang datetime."""
    out = df.copy()
    for col in date_cols:
        if col in out.columns:
            out[col] = pd.to_datetime(
                out[col].astype(str).str.strip(),
                dayfirst=True,
                format="mixed",
                errors="coerce",
            )
    return out


def summarize_structure(df):
    """Tổng hợp kiểu dữ liệu, số non-null, tỷ lệ thiếu và unique."""
    return pd.DataFrame({
        "Kiểu dữ liệu": df.dtypes,
        "Số giá trị hợp lệ (Non-Null)": df.notnull().sum(),
        "Số giá trị thiếu (Null)": df.isnull().sum(),
        "Tỷ lệ thiếu (%)": (df.isnull().mean() * 100).round(2),
        "Số giá trị duy nhất (Unique)": df.nunique(),
    })


def split_num_cat_cols(df):
    """Tách cột định lượng (trừ OHE/ID) và cột định tính."""
    exclude = ["Mã tin", "loai_tin_ord"]
    num_cols = [
        col for col in df.select_dtypes(include="number").columns
        if not col.startswith(ENCODED_PREFIXES) and col not in exclude
    ]
    cat_cols = [col for col in df.columns if col not in num_cols]
    return num_cols, cat_cols


def classify_columns(df):
    """Phân loại chi tiết các cột theo thang đo và gợi ý biểu đồ."""
    discrete = [col for col in DISCRETE_COLS if col in df.columns]
    continuous = [col for col in CONTINUOUS_COLS if col in df.columns]
    ordinal = [col for col in ORDINAL_COLS if col in df.columns]
    dt_cols = [col for col in DATE_COLS if col in df.columns]
    known = set(discrete + continuous + ordinal + dt_cols)
    nominal = [col for col in df.columns if col not in known]

    def _label(col_name):
        """Gán nhãn nhóm kiểu dữ liệu cho từng cột định lượng."""
        if col_name in discrete:
            return "Định lượng rời rạc (Discrete)", "Bar, Histogram, KDE"
        if col_name in continuous:
            return "Định lượng liên tục (Continuous)", "Hist, Box, KDE"
        if col_name in ordinal:
            return "Định tính có thứ tự (Ordinal)", "Bar chart"
        if col_name in dt_cols:
            return "Thời gian (Datetime)", "Line chart, Bar chart"
        return "Định tính (Categorical)", "Countplot, Pie chart"

    labels = [_label(col) for col in df.columns]
    summary = pd.DataFrame({
        "Tên cột": df.columns,
        "Kiểu dữ liệu": df.dtypes.values,
        "Loại biến": [item[0] for item in labels],
        "Biểu đồ phù hợp": [item[1] for item in labels],
    })
    return {
        "discrete": discrete,
        "continuous": continuous,
        "ordinal": ordinal,
        "datetime": dt_cols,
        "nominal": nominal,
        "summary": summary,
    }


def compute_numeric_summary(df, num_cols):
    """Tính bảng thống kê mô tả gồm tứ phân vị và IQR cho biến số."""
    num_df = df[num_cols]
    quartiles = num_df.quantile([0.25, 0.50, 0.75])
    return pd.DataFrame({
        "Số giá trị hợp lệ (count)": num_df.count(),
        "Trung bình (mean)": num_df.mean(),
        "Độ lệch chuẩn (std)": num_df.std(),
        "Nhỏ nhất (min)": num_df.min(),
        "Q1 (25%)": quartiles.loc[0.25],
        "Trung vị - Q2 (50%)": quartiles.loc[0.50],
        "Q3 (75%)": quartiles.loc[0.75],
        "Lớn nhất (max)": num_df.max(),
        "IQR (Q3 - Q1)": quartiles.loc[0.75] - quartiles.loc[0.25],
    }).round(3)


def compute_target_stats(df, target=TARGET_COL):
    """Tính thống kê mô tả kèm độ lệch, độ nhọn và số thiếu."""
    stats_s = df[target].describe()
    stats_s["skewness"] = df[target].skew()
    stats_s["kurtosis"] = df[target].kurt()
    stats_s["missing"] = df[target].isnull().sum()
    return stats_s


def compute_univariate_summaries(df, numeric_cols, categorical_cols):
    """Tổng hợp thống kê đơn biến cho cả nhóm số và phân loại."""
    num_summary = df[numeric_cols].describe().T
    num_summary["skewness"] = df[numeric_cols].skew()
    num_summary["missing_pct"] = (
        df[numeric_cols].isnull().sum() / len(df)
    ) * 100

    cat_summary = pd.DataFrame({
        "count": df[categorical_cols].count(),
        "unique": df[categorical_cols].nunique(),
        "top": df[categorical_cols].mode().iloc[0],
        "freq": [df[col].value_counts().iloc[0] for col in categorical_cols],
        "missing_pct": (
            df[categorical_cols].isnull().sum() / len(df)
        ) * 100,
    })
    cat_summary["top_pct"] = (cat_summary["freq"] / len(df)) * 100
    return num_summary, cat_summary


def compute_correlations(df, target_col, cols, suffix=""):
    """Tính ma trận tương quan Pearson, Spearman và bảng so sánh."""
    corr_p = df[cols].corr(method="pearson")
    corr_s = df[cols].corr(method="spearman")
    p_name = f"Pearson{suffix}"
    s_name = f"Spearman{suffix}"

    target_df = pd.DataFrame({
        p_name: corr_p[target_col],
        s_name: corr_s[target_col],
    }).drop(index=target_col)
    target_df["Abs_Diff"] = (target_df[s_name] - target_df[p_name]).abs()
    target_df = target_df.reindex(
        target_df[p_name].abs().sort_values(ascending=False).index
    )
    return corr_p, corr_s, target_df


def build_log_numeric_df(df, target=TARGET_COL):
    """Tạo DataFrame biến số dương qua log1p phục vụ ma trận Log-Log."""
    exclude = {
        "Mã tin",
        "Latitude",
        "Longitude",
        "loai_tin_ord",
        f"Log_{target}",
    }
    log_cols = [
        col for col in df.select_dtypes(include=[np.number]).columns
        if col not in exclude
        and df[col].nunique() > 2
        and df[col].min() >= 0
    ]
    ordered = [target] + [col for col in log_cols if col != target]
    return pd.DataFrame({f"Log_{col}": np.log1p(df[col]) for col in ordered})


def check_anova_assumptions(df, cat_cols, target_col):
    """Kiểm tra giả định chuẩn (Shapiro-Wilk) và phương sai (Levene)."""
    rows = []
    for col in cat_cols:
        sub_df = df[[col, target_col]].dropna()
        grouped = sub_df.groupby(col)[target_col]
        valid_groups = [
            grp.values for _, grp in grouped
            if len(grp) >= 3 and grp.nunique() > 1
        ]
        total_groups = sub_df[col].nunique()

        if len(valid_groups) < 2:
            rows.append({
                "Variable": col,
                "Total_Groups": total_groups,
                "Tested_Groups": len(valid_groups),
                "Min_Group_Size": np.nan,
                "Shapiro_Min_p": np.nan,
                "Normality_Pass": False,
                "Levene_p": np.nan,
                "Equal_Var_Pass": False,
                "ANOVA_Eligible": False,
            })
            continue

        min_shapiro_p = min(stats.shapiro(g)[1] for g in valid_groups)
        _, levene_p = stats.levene(*valid_groups)
        norm_ok = min_shapiro_p > 0.05
        var_ok = levene_p > 0.05
        rows.append({
            "Variable": col,
            "Total_Groups": total_groups,
            "Tested_Groups": len(valid_groups),
            "Min_Group_Size": min(len(g) for g in valid_groups),
            "Shapiro_Min_p": round(min_shapiro_p, 4),
            "Normality_Pass": norm_ok,
            "Levene_p": round(levene_p, 4),
            "Equal_Var_Pass": var_ok,
            "ANOVA_Eligible": norm_ok and var_ok,
        })

    return pd.DataFrame(rows).sort_values(
        by=["ANOVA_Eligible", "Normality_Pass", "Equal_Var_Pass"],
        ascending=False,
    )


def welch_anova(groups):
    """Thực hiện Welch ANOVA khi phương sai giữa các nhóm không đều."""
    k = len(groups)
    n = np.array([len(g) for g in groups], dtype=float)
    means = np.array([np.mean(g) for g in groups], dtype=float)
    variances = np.array([np.var(g, ddof=1) for g in groups], dtype=float)

    weights = n / variances
    w_sum = np.sum(weights)
    grand_mean = np.sum(weights * means) / w_sum
    numerator = np.sum(weights * (means - grand_mean) ** 2) / (k - 1)
    lambda_term = (
        3 * np.sum(((1 - weights / w_sum) ** 2) / (n - 1)) / (k ** 2 - 1)
    )
    f_stat = numerator / (1 + (2 * (k - 2) / 3) * lambda_term)
    p_val = stats.f.sf(f_stat, k - 1, 1 / lambda_term)
    return f_stat, p_val


def eta_squared(sub_df, cat_col, num_col):
    """Tính chỉ số Eta-squared đo tỷ lệ phương sai được giải thích."""
    grand_mean = sub_df[num_col].mean()
    ss_total = np.sum((sub_df[num_col] - grand_mean) ** 2)
    ss_between = sum(
        len(g) * (g.mean() - grand_mean) ** 2
        for _, g in sub_df.groupby(cat_col)[num_col]
    )
    return ss_between / ss_total


def run_categorical_tests(
    df,
    cat_cols=CLEAN_CAT_COLS,
    target=TARGET_COL,
    log_target=LOG_TARGET_COL,
):
    """Chạy Welch ANOVA, Kruskal-Wallis và Eta-squared theo biến."""
    rows = []
    for col in cat_cols:
        sub_df = df[[col, target, log_target]].dropna()
        valid_sub = sub_df.groupby(col).filter(
            lambda x: len(x) >= 5 and x[log_target].var() > 0
        )
        log_groups = [g[log_target].values for _, g in valid_sub.groupby(col)]
        raw_groups = [g[target].values for _, g in valid_sub.groupby(col)]

        welch_f, welch_p = welch_anova(log_groups)
        kw_h, kw_p = stats.kruskal(*raw_groups)
        eta2 = eta_squared(valid_sub, col, log_target)

        if eta2 >= 0.14:
            impact = "Mạnh"
        elif eta2 >= 0.06:
            impact = "Trung bình"
        elif eta2 >= 0.01:
            impact = "Nhỏ"
        else:
            impact = "Không đáng kể"

        rows.append({
            "Variable": col,
            "Groups": len(log_groups),
            "Welch_F": round(welch_f, 2),
            "Welch_p": round(welch_p, 4),
            "Kruskal_H": round(kw_h, 2),
            "Kruskal_p": round(kw_p, 4),
            "Eta_Squared": round(eta2, 4),
            "Impact": impact,
        })

    return pd.DataFrame(rows).sort_values(by="Eta_Squared", ascending=False)
