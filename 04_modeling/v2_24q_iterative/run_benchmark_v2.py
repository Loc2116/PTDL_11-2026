"""Chạy benchmark 23 mô hình hồi quy trên dữ liệu 24 quận + IterativeImputer."""

import json
import re
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    HuberRegressor,
    LinearRegression,
    Ridge,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
MODEL_ROOT = BASE_DIR.parent
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

import feature_selector as fs  # noqa: E402

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

EXTRA_SPATIAL_COLS = [
    "Latitude",
    "Longitude",
    "dist_metro_km",
    "metro_proximity_2km",
    "dist_cbd_road_km",
    "duration_cbd_min",
    "dist_bus_m",
    "bus_stops_500m",
    "dist_heritage_km",
    "heritage_count_1km",
]
POLY_CORE_COLS = [
    "dien_tich_m2",
    "mat_tien_m",
    "duong_vao_m",
    "so_phong_ngu",
    "so_tang",
    "log_dist_cbd",
    "loai_bds_Biệt thự liền kề",
    "loai_bds_Nhà mặt phố",
    "loai_bds_Shophouse",
]


def build_feature_sets(train_df, test_df):
    """Tạo 3 bộ đặc trưng FS1_32, FS2_55 (24 quận) và FS3_67."""
    x1_tr, y_tr_l, y_tr_r, x1_te, y_te_l, y_te_r = (
        fs.prepare_train_test_features(
            train_df,
            test_df,
            version="v2_no_wc",
            include_quan_huyen=False,
            log_cols="struct4",
        )
    )
    x2_tr, _, _, x2_te, _, _ = fs.prepare_train_test_features(
        train_df,
        test_df,
        version="v2_no_wc",
        include_quan_huyen=True,
        log_cols="struct4",
    )
    x3_base_tr, _, _, x3_base_te, _, _ = fs.prepare_train_test_features(
        train_df,
        test_df,
        version="v1_with_wc",
        include_quan_huyen=True,
        log_cols="struct4",
    )
    x3_tr = pd.concat(
        [x3_base_tr, train_df[EXTRA_SPATIAL_COLS].astype(float)], axis=1
    )
    x3_te = pd.concat(
        [x3_base_te, test_df[EXTRA_SPATIAL_COLS].astype(float)], axis=1
    )
    return {
        "y": (y_tr_l, y_tr_r, y_te_l, y_te_r),
        "sets": {
            "FS1_32_CleanVIF": (x1_tr, x1_te),
            "FS2_55_WithQH": (x2_tr, x2_te),
            "FS3_67_SpatialExt": (x3_tr, x3_te),
        },
    }


def compute_dual_metrics(y_log_true, y_raw_true, pred_log):
    """Tính đồng thời bộ chỉ số trên thang log1p và tỷ VNĐ."""
    pred_raw = np.expm1(np.clip(pred_log, -20.0, 20.0))
    metrics = {
        "mse_log": float(mean_squared_error(y_log_true, pred_log)),
        "rmse_log": float(root_mean_squared_error(y_log_true, pred_log)),
        "r2_log": float(r2_score(y_log_true, pred_log)),
        "mae_log": float(mean_absolute_error(y_log_true, pred_log)),
        "mse_raw": float(mean_squared_error(y_raw_true, pred_raw)),
        "rmse_raw": float(root_mean_squared_error(y_raw_true, pred_raw)),
        "r2_raw": float(r2_score(y_raw_true, pred_raw)),
        "mae_raw": float(mean_absolute_error(y_raw_true, pred_raw)),
    }
    return metrics, pred_raw


def make_poly2_ridge_pipe(all_cols):
    """Xây Pipeline PolynomialFeatures(deg=2) cho nhóm cốt lõi + Ridge."""
    core = [c for c in POLY_CORE_COLS if c in all_cols]
    rest = [c for c in all_cols if c not in core]
    poly_branch = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ]
    )
    prep = ColumnTransformer(
        [
            ("core_poly", poly_branch, core),
            ("rest_lin", StandardScaler(), rest),
        ]
    )
    return Pipeline([("prep", prep), ("reg", Ridge())])


def run_experiment(
    group,
    model_name,
    fs_name,
    x_tr,
    x_te,
    y_tr_log,
    y_tr_raw,
    y_te_log,
    y_te_raw,
    estimator,
    search_grid=None,
    n_iter=16,
):
    """Tune siêu tham số, chạy 5-fold OOF, Hold-out Test và lưu model."""
    if search_grid is None:
        best_pipe = estimator
        best_params = {}
    elif isinstance(search_grid, list) or len(search_grid) == 1:
        gs = GridSearchCV(
            estimator,
            search_grid,
            cv=CV,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        gs.fit(x_tr, y_tr_log)
        best_pipe = gs.best_estimator_
        best_params = gs.best_params_
    else:
        rs = RandomizedSearchCV(
            estimator,
            search_grid,
            n_iter=n_iter,
            cv=CV,
            scoring="neg_root_mean_squared_error",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rs.fit(x_tr, y_tr_log)
        best_pipe = rs.best_estimator_
        best_params = rs.best_params_

    oof_log = cross_val_predict(best_pipe, x_tr, y_tr_log, cv=CV, n_jobs=-1)
    cv_m, _ = compute_dual_metrics(y_tr_log, y_tr_raw, oof_log)

    best_pipe.fit(x_tr, y_tr_log)
    te_pred_log = best_pipe.predict(x_te)
    te_m, te_pred_raw = compute_dual_metrics(y_te_log, y_te_raw, te_pred_log)

    slug = (
        re.sub(r"[^0-9A-Za-z_]+", "_", f"{model_name}_{fs_name}")
        .strip("_")
        .lower()
    )
    model_rel = f"models/{slug}.joblib"
    joblib.dump(best_pipe, BASE_DIR / model_rel)

    row = {
        "group": group,
        "model": model_name,
        "feature_set": fs_name,
        "n_features": int(x_tr.shape[1]),
        "model_path": model_rel,
        "best_params": json.dumps(best_params, default=str),
        **{f"cv_{k}": v for k, v in cv_m.items()},
        **{f"test_{k}": v for k, v in te_m.items()},
    }
    print(
        f"[{group:11s}] {model_name:22s} | {fs_name:18s} | "
        f"CV5_R2={cv_m['r2_log']:.4f} | Test_R2={te_m['r2_log']:.4f} | "
        f"Test_R2(ty)={te_m['r2_raw']:.4f} | MAE(ty)={te_m['mae_raw']:.2f}"
    )
    return row, oof_log, te_pred_log, te_pred_raw


def save_plots(res_df, y_te_log, y_te_raw, preds_log, preds_raw):
    """Vẽ và lưu 4 biểu đồ Distribution Plots & so sánh Test R2."""
    fig_dir = BASE_DIR / "figures"

    # Hình 1: Distribution Plot nhóm Truyền thống (thang log1p)
    trad_keys = [
        ("OLS_LinearRegression", "FS1_32_CleanVIF"),
        ("Ridge", "FS2_55_WithQH"),
        ("ElasticNet", "FS2_55_WithQH"),
        ("HuberRegressor", "FS2_55_WithQH"),
        ("Poly2_Core_Ridge", "FS2_55_WithQH"),
    ]
    plt.figure(figsize=(10, 5))
    ax = sns.kdeplot(
        y_te_log, label="Actual log1p(gia_ty)", color="black", linewidth=2.5
    )
    for key in trad_keys:
        sns.kdeplot(preds_log[key], label=f"{key[0]} ({key[1]})", ax=ax)
    plt.title("Distribution Plot (v2 Test - log1p): Mô hình Truyền thống")
    plt.xlabel("log1p(gia_ty)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "01_dist_plot_traditional_log.png", dpi=150)
    plt.close()

    # Hình 2: Distribution Plot nhóm Hộp đen (thang log1p)
    bb_best = (
        res_df[res_df["group"] == "BlackBox"]
        .groupby("model")["test_r2_log"]
        .idxmax()
    )
    plt.figure(figsize=(10, 5))
    ax = sns.kdeplot(
        y_te_log, label="Actual log1p(gia_ty)", color="black", linewidth=2.5
    )
    for ridx in bb_best:
        r_info = res_df.loc[ridx]
        key = (r_info["model"], r_info["feature_set"])
        sns.kdeplot(preds_log[key], label=f"{key[0]} ({key[1]})", ax=ax)
    plt.title("Distribution Plot (v2 Test - log1p): Mô hình Hộp đen tốt nhất")
    plt.xlabel("log1p(gia_ty)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "02_dist_plot_blackbox_log.png", dpi=150)
    plt.close()

    # Hình 3: Distribution Plot thang tỷ VNĐ
    best_trad = res_df[res_df["group"] == "Traditional"].iloc[0]
    best_bb = res_df[res_df["group"] == "BlackBox"].iloc[0]
    bt_key = (best_trad["model"], best_trad["feature_set"])
    bb_key = (best_bb["model"], best_bb["feature_set"])

    _, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.kdeplot(
        y_te_raw, label="Actual (tỷ)", color="black", linewidth=2.2, ax=axes[0]
    )
    sns.kdeplot(
        preds_raw[bt_key],
        label=f"Best Trad: {bt_key[0]}",
        color="blue",
        ax=axes[0],
    )
    sns.kdeplot(
        preds_raw[bb_key],
        label=f"Best BlackBox: {bb_key[0]}",
        color="red",
        ax=axes[0],
    )
    axes[0].set_title("Distribution Plot toàn dải (v2 - tỷ VNĐ)")
    axes[0].set_xlabel("Giá bán (tỷ VNĐ)")
    axes[0].legend()

    mask_zoom = y_te_raw <= 80
    sns.kdeplot(
        y_te_raw[mask_zoom],
        label="Actual <= 80 tỷ",
        color="black",
        linewidth=2.2,
        ax=axes[1],
    )
    sns.kdeplot(
        preds_raw[bt_key][preds_raw[bt_key] <= 80],
        label=f"Best Trad ({bt_key[0]})",
        color="blue",
        ax=axes[1],
    )
    sns.kdeplot(
        preds_raw[bb_key][preds_raw[bb_key] <= 80],
        label=f"Best BlackBox ({bb_key[0]})",
        color="red",
        ax=axes[1],
    )
    axes[1].set_title("Distribution Plot phóng to (v2: 0 - 80 tỷ VNĐ)")
    axes[1].set_xlabel("Giá bán (tỷ VNĐ)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "03_dist_plot_best_ty_vnd.png", dpi=150)
    plt.close()

    # Hình 4: So sánh Test R2(log) giữa các mô hình
    piv_r2 = res_df.pivot(
        index="model", columns="feature_set", values="test_r2_log"
    )
    piv_r2.plot(kind="bar", figsize=(12, 5))
    plt.title("So sánh Test R2 (log1p) v2 - 24 quận & IterativeImputer")
    plt.xlabel("Mô hình")
    plt.ylabel("Test R2 (log1p)")
    plt.ylim(0.60, 0.95)
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "04_model_comparison_bar.png", dpi=150)
    plt.close()


def main():
    """Chạy toàn bộ benchmark v2 và đối chiếu với v1."""
    sys.stdout.reconfigure(encoding="utf-8")
    for sub in ("results", "models", "figures"):
        (BASE_DIR / sub).mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(
        BASE_DIR / "splits" / "train_processed.csv", encoding="utf-8-sig"
    )
    te_df = pd.read_csv(
        BASE_DIR / "splits" / "test_processed.csv", encoding="utf-8-sig"
    )
    bundle = build_feature_sets(tr_df, te_df)
    y_tr_log, y_tr_raw, y_te_log, y_te_raw = bundle["y"]
    feat_sets = bundle["sets"]

    records = []
    preds_log = {}
    preds_raw = {}
    registry = []

    tr_pred_df = tr_df[["Mã tin", "quan_huyen", "loai_bds", "gia_ty"]].copy()
    te_pred_df = te_df[["Mã tin", "quan_huyen", "loai_bds", "gia_ty"]].copy()

    def _record(group, m_name, fs_name, x_tr, x_te, pipe, grid=None, n_it=16):
        row, oof_l, pl, pr = run_experiment(
            group,
            m_name,
            fs_name,
            x_tr,
            x_te,
            y_tr_log,
            y_tr_raw,
            y_te_log,
            y_te_raw,
            pipe,
            grid,
            n_iter=n_it,
        )
        records.append(row)
        preds_log[(m_name, fs_name)] = pl
        preds_raw[(m_name, fs_name)] = pr
        slug_b = Path(row["model_path"]).stem
        tr_pred_df[f"pred_log_{slug_b}"] = np.round(oof_l, 6)
        tr_pred_df[f"pred_ty_{slug_b}"] = np.round(
            np.expm1(np.clip(oof_l, -20.0, 20.0)), 4
        )
        te_pred_df[f"pred_log_{slug_b}"] = np.round(pl, 6)
        te_pred_df[f"pred_ty_{slug_b}"] = np.round(pr, 4)
        registry.append(
            {
                "model": m_name,
                "feature_set": fs_name,
                "columns": x_tr.columns.tolist(),
                "model_path": row["model_path"],
            }
        )

    # Bước 1: Baseline 1 biến
    x1_tr, x1_te = feat_sets["FS1_32_CleanVIF"]
    _record(
        "Traditional",
        "SimpleLinear_LogArea",
        "1_var_LogArea",
        x1_tr[["dien_tich_m2"]],
        x1_te[["dien_tich_m2"]],
        Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
    )

    # Bước 2: Mô hình Truyền thống trên FS1_32 & FS2_55
    for fs_name in ["FS1_32_CleanVIF", "FS2_55_WithQH"]:
        x_tr, x_te = feat_sets[fs_name]
        trad_specs = [
            (
                "OLS_LinearRegression",
                Pipeline(
                    [("scaler", StandardScaler()), ("reg", LinearRegression())]
                ),
                None,
            ),
            (
                "Ridge",
                Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
                {"reg__alpha": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]},
            ),
            (
                "ElasticNet",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "reg",
                            ElasticNet(
                                max_iter=10000, random_state=RANDOM_STATE
                            ),
                        ),
                    ]
                ),
                {
                    "reg__alpha": [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2],
                    "reg__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
                },
            ),
            (
                "HuberRegressor",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("reg", HuberRegressor(max_iter=2000)),
                    ]
                ),
                {
                    "reg__epsilon": [1.15, 1.35, 1.5, 1.75],
                    "reg__alpha": [1e-4, 1e-3, 1e-2, 0.1, 1.0],
                },
            ),
            (
                "Poly2_Core_Ridge",
                make_poly2_ridge_pipe(x_tr.columns.tolist()),
                {"reg__alpha": [0.5, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0]},
            ),
        ]
        for m_name, pipe, grid in trad_specs:
            _record(
                "Traditional", m_name, fs_name, x_tr, x_te, pipe, grid, n_it=20
            )

    # Bước 3: Mô hình Hộp đen trên FS1_32, FS2_55 & FS3_67
    for fs_name in ["FS1_32_CleanVIF", "FS2_55_WithQH", "FS3_67_SpatialExt"]:
        x_tr, x_te = feat_sets[fs_name]
        bb_specs = [
            (
                "RandomForest",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "reg",
                            RandomForestRegressor(
                                random_state=RANDOM_STATE, n_jobs=1
                            ),
                        ),
                    ]
                ),
                {
                    "reg__n_estimators": [250, 400],
                    "reg__max_depth": [10, 14, 18, None],
                    "reg__min_samples_leaf": [2, 4, 6],
                    "reg__max_features": ["sqrt", 0.4, 0.6, 0.8],
                },
                16,
            ),
            (
                "HistGradientBoosting",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "reg",
                            HistGradientBoostingRegressor(
                                random_state=RANDOM_STATE
                            ),
                        ),
                    ]
                ),
                {
                    "reg__max_iter": [150, 250, 350],
                    "reg__learning_rate": [0.03, 0.05, 0.08],
                    "reg__max_depth": [3, 5, 7],
                    "reg__min_samples_leaf": [10, 20, 30],
                    "reg__l2_regularization": [0.0, 1.0, 5.0],
                },
                20,
            ),
            (
                "XGBoost",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "reg",
                            XGBRegressor(
                                random_state=RANDOM_STATE,
                                n_jobs=1,
                                tree_method="hist",
                            ),
                        ),
                    ]
                ),
                {
                    "reg__n_estimators": [200, 350],
                    "reg__learning_rate": [0.03, 0.05, 0.08],
                    "reg__max_depth": [3, 4, 5, 6],
                    "reg__min_child_weight": [3, 5, 10],
                    "reg__subsample": [0.75, 0.9],
                    "reg__colsample_bytree": [0.7, 0.85],
                    "reg__reg_lambda": [1.0, 5.0, 10.0],
                },
                24,
            ),
            (
                "LightGBM",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "reg",
                            LGBMRegressor(
                                random_state=RANDOM_STATE,
                                n_jobs=1,
                                verbose=-1,
                            ),
                        ),
                    ]
                ),
                {
                    "reg__n_estimators": [200, 350],
                    "reg__learning_rate": [0.03, 0.05, 0.08],
                    "reg__num_leaves": [15, 23, 31, 45],
                    "reg__max_depth": [4, 6, -1],
                    "reg__min_child_samples": [10, 20, 30],
                    "reg__subsample": [0.8, 0.95],
                    "reg__colsample_bytree": [0.7, 0.85],
                    "reg__reg_lambda": [1.0, 5.0, 10.0],
                },
                24,
            ),
        ]
        for m_name, pipe, grid, n_it in bb_specs:
            _record(
                "BlackBox", m_name, fs_name, x_tr, x_te, pipe, grid, n_it=n_it
            )

    # Bước 4: Lưu bảng kết quả, predictions, registry và biểu đồ
    res_df = (
        pd.DataFrame(records)
        .sort_values("test_r2_log", ascending=False)
        .reset_index(drop=True)
    )
    res_dir = BASE_DIR / "results"
    res_df.to_csv(
        res_dir / "benchmark_metrics.csv", index=False, encoding="utf-8-sig"
    )
    tr_pred_df.to_csv(
        res_dir / "train_oof_predictions.csv", index=False, encoding="utf-8-sig"
    )
    te_pred_df.to_csv(
        res_dir / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )
    with open(res_dir / "model_registry.json", "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)

    save_plots(res_df, y_te_log, y_te_raw, preds_log, preds_raw)
    print("\nĐã hoàn tất 23 thực nghiệm v2 và lưu biểu đồ vào figures/.")


if __name__ == "__main__":
    main()

