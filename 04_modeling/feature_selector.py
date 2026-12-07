"""Chọn lọc và biến đổi đặc trưng cho mô hình dự đoán giá nhà."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor,
)


ROAD_REF_CATEGORY = "osm_road_Khu dân cư (residential)"
COMMON_NUM_FEATURES = [
    "dien_tich_m2",
    "mat_tien_m",
    "duong_vao_m",
    "so_phong_ngu",
    "so_tang",
    "loai_tin_ord",
    "mat_tien_m_missing",
    "duong_vao_m_missing",
    "so_phong_ngu_missing",
    "so_tang_missing",
    "co_via_he",
    "hem_xe_hoi",
    "log_dist_cbd",
    "dist_chronic_flood_m",
    "flood_score_1km",
    "dist_water_m",
    "elevation_m",
    "dist_major_road_m",
]
COMMON_OHE_FEATURES = [
    "loai_bds_Biệt thự liền kề",
    "loai_bds_Nhà mặt phố",
    "loai_bds_Shophouse",
    "phap_ly_nhom_Hợp đồng mua bán",
    "phap_ly_nhom_Khác",
    "phap_ly_nhom_Sổ đỏ/Sổ hồng",
    "phap_ly_nhom_Đang chờ sổ",
    "noi_that_nhom_Cơ bản",
    "noi_that_nhom_Không nội thất/Thô",
    "noi_that_nhom_Đầy đủ",
]
WC_FEATURES = ["so_wc", "so_wc_missing"]
STRUCT4_LOG_COLS = (
    "dien_tich_m2",
    "mat_tien_m",
    "duong_vao_m",
    "so_phong_ngu",
)
VALID_VERSIONS = {"v1_with_wc", "v2_no_wc"}


def get_selected_columns(version="v1_with_wc"):
    """Trả về danh sách cột số và One-Hot chọn lọc theo phiên bản."""
    if version not in VALID_VERSIONS:
        raise ValueError(
            f"version phải thuộc {sorted(VALID_VERSIONS)}, nhận: {version}"
        )
    cols = list(COMMON_NUM_FEATURES)
    if version == "v1_with_wc":
        cols.extend(WC_FEATURES)
    cols.extend(COMMON_OHE_FEATURES)
    return cols


def _resolve_log_cols(log_cols):
    """Chuẩn hóa danh sách cột cần biến đổi np.log1p."""
    if log_cols is None:
        return []
    if log_cols == "struct4":
        return list(STRUCT4_LOG_COLS)
    return list(log_cols)


def select_model_features(
    df,
    version="v1_with_wc",
    include_quan_huyen=False,
    log_cols=None,
    reference_columns=None,
):
    """Chọn lọc (X, y_log, y_raw), tùy chọn log1p và căn chỉnh cột."""
    base_cols = get_selected_columns(version)
    x_parts = [df[base_cols].astype(float)]

    # Bước 1: Mã hóa osm_road_tier, bỏ nhóm đông nhất làm tham chiếu
    road_dummies = pd.get_dummies(
        df["osm_road_tier"], prefix="osm_road", dtype=float
    )
    if ROAD_REF_CATEGORY in road_dummies.columns:
        road_dummies = road_dummies.drop(columns=[ROAD_REF_CATEGORY])
    x_parts.append(road_dummies)

    # Bước 2: Bổ sung One-Hot quan_huyen nếu bật include_quan_huyen=True
    if include_quan_huyen:
        qh_dummies = pd.get_dummies(
            df["quan_huyen"], prefix="qh", drop_first=True, dtype=float
        )
        x_parts.append(qh_dummies)

    x_df = pd.concat(x_parts, axis=1)

    # Bước 3: Áp dụng np.log1p cho các đặc trưng không âm được chỉ định
    for col in _resolve_log_cols(log_cols):
        if col in x_df.columns:
            if (x_df[col] < 0).any():
                raise ValueError(f"Cột {col} có giá trị âm, không log1p")
            x_df[col] = np.log1p(x_df[col])

    # Bước 4: Căn chỉnh theo danh sách cột Train (nếu truyền vào)
    if reference_columns is not None:
        x_df = x_df.reindex(columns=list(reference_columns), fill_value=0.0)

    y_raw = df["gia_ty"].astype(float)
    y_log = np.log1p(y_raw)
    return x_df, y_log, y_raw


def prepare_train_test_features(
    train_df,
    test_df,
    version="v2_no_wc",
    include_quan_huyen=False,
    log_cols="struct4",
):
    """Tạo (X, y_log, y_raw) đồng nhất cột cho cả tập Train và Test."""
    x_tr, y_tr_log, y_tr_raw = select_model_features(
        train_df,
        version=version,
        include_quan_huyen=include_quan_huyen,
        log_cols=log_cols,
    )
    x_te, y_te_log, y_te_raw = select_model_features(
        test_df,
        version=version,
        include_quan_huyen=include_quan_huyen,
        log_cols=log_cols,
        reference_columns=x_tr.columns,
    )
    return x_tr, y_tr_log, y_tr_raw, x_te, y_te_log, y_te_raw


def compute_vif_table(x_df):
    """Tính bảng VIF cho ma trận đặc trưng X (tự thêm hệ số chặn)."""
    x_mat = x_df.astype(float).copy()
    x_mat.insert(0, "const", 1.0)
    arr = x_mat.to_numpy()
    rows = [
        {
            "feature": x_mat.columns[k],
            "vif": float(variance_inflation_factor(arr, k)),
        }
        for k in range(1, len(x_mat.columns))
    ]
    return pd.DataFrame(rows).sort_values("vif", ascending=False)


def evaluate_baseline_cv(x_df, y_log, n_splits=5):
    """Đánh giá 5-fold CV (R2, RMSE, MAE) trên thang log1p(gia_ty)."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = {
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
    }
    results = {}
    for name, est in [
        ("LinearRegression", LinearRegression()),
        ("Ridge(alpha=1.0)", Ridge(alpha=1.0)),
    ]:
        pipe = Pipeline(
            steps=[("scaler", StandardScaler()), ("reg", est)]
        )
        scores = cross_validate(pipe, x_df, y_log, cv=cv, scoring=scoring)
        results[name] = {
            "r2_mean": float(scores["test_r2"].mean()),
            "r2_std": float(scores["test_r2"].std()),
            "rmse_mean": float(-scores["test_rmse"].mean()),
            "mae_mean": float(-scores["test_mae"].mean()),
        }
    return results


def evaluate_holdout_test(x_tr, y_tr_log, x_te, y_te_log, y_te_raw):
    """Huấn luyện trên Train và đánh giá Test ở cả thang log và tỷ."""
    results = {}
    for name, est in [
        ("LinearRegression", LinearRegression()),
        ("Ridge(alpha=1.0)", Ridge(alpha=1.0)),
    ]:
        pipe = Pipeline(
            steps=[("scaler", StandardScaler()), ("reg", est)]
        )
        pipe.fit(x_tr, y_tr_log)
        pred_log = pipe.predict(x_te)
        pred_raw = np.expm1(pred_log)
        results[name] = {
            "r2_log": float(r2_score(y_te_log, pred_log)),
            "rmse_log": float(root_mean_squared_error(y_te_log, pred_log)),
            "mae_log": float(mean_absolute_error(y_te_log, pred_log)),
            "r2_raw": float(r2_score(y_te_raw, pred_raw)),
            "rmse_raw": float(root_mean_squared_error(y_te_raw, pred_raw)),
            "mae_raw": float(mean_absolute_error(y_te_raw, pred_raw)),
        }
    return results


def _print_split_report(tr_df, te_df):
    """In VIF, 5-fold CV và kết quả Hold-out Test cho 4 cấu hình."""
    for ver in ["v2_no_wc", "v1_with_wc"]:
        for inc_qh in [False, True]:
            x_tr, y_tr_l, _, x_te, y_te_l, y_te_r = (
                prepare_train_test_features(
                    tr_df,
                    te_df,
                    version=ver,
                    include_quan_huyen=inc_qh,
                    log_cols="struct4",
                )
            )
            vif_df = compute_vif_table(x_tr)
            n_over5 = int((vif_df["vif"] > 5.0).sum())
            cv_res = evaluate_baseline_cv(x_tr, y_tr_l)
            te_res = evaluate_holdout_test(
                x_tr, y_tr_l, x_te, y_te_l, y_te_r
            )
            print(
                f"\n=== {ver} | qh={inc_qh} | log1p(Struct_4) ==="
            )
            print(
                f"Train={x_tr.shape}, Test={x_te.shape}, "
                f"Max VIF={vif_df['vif'].max():.2f} (>5: {n_over5})"
            )
            for m_name in cv_res:
                c = cv_res[m_name]
                t = te_res[m_name]
                print(
                    f"  {m_name:18s} | CV5(log): R2={c['r2_mean']:.4f}, "
                    f"RMSE={c['rmse_mean']:.4f}, MAE={c['mae_mean']:.4f} | "
                    f"Test(log): R2={t['r2_log']:.4f}, "
                    f"MAE={t['mae_log']:.4f} | "
                    f"Test(ty): R2={t['r2_raw']:.4f}, "
                    f"RMSE={t['rmse_raw']:.2f}, MAE={t['mae_raw']:.2f}"
                )


def main():
    """Kiểm chứng bộ lọc đặc trưng trên Train/Test hoặc dữ liệu sạch."""
    sys.stdout.reconfigure(encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    tr_path = repo_root / "data" / "splits" / "train_processed.csv"
    te_path = repo_root / "data" / "splits" / "test_processed.csv"

    if tr_path.exists() and te_path.exists():
        tr_df = pd.read_csv(tr_path, encoding="utf-8-sig")
        te_df = pd.read_csv(te_path, encoding="utf-8-sig")
        _print_split_report(tr_df, te_df)
        return

    data_path = repo_root / "data" / "processed" / "clean_listings_spatial.csv"
    df = pd.read_csv(data_path, encoding="utf-8-sig")
    for ver in ["v2_no_wc", "v1_with_wc"]:
        x_df, y_log, _ = select_model_features(
            df, version=ver, include_quan_huyen=False, log_cols="struct4"
        )
        vif_df = compute_vif_table(x_df)
        cv_res = evaluate_baseline_cv(x_df, y_log)
        print(f"\n=== {ver} | Max VIF={vif_df['vif'].max():.2f} ===")
        for m_name, m in cv_res.items():
            print(
                f"  {m_name:18s}: R2={m['r2_mean']:.4f}, "
                f"RMSE={m['rmse_mean']:.4f}, MAE={m['mae_mean']:.4f}"
            )


if __name__ == "__main__":
    main()
