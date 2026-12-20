"""Xây dựng và lưu trữ bộ 7 mô hình tham chiếu cục bộ vào registry."""

import json
from pathlib import Path

import joblib
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import BallTree
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor

import feature_selector as fs
import tail_features as tf

CBD_BEN_THANH = (10.7725, 106.6980)
EARTH_RADIUS_KM = 6371.0088
GIS_REF_COLS = [
    "Latitude",
    "Longitude",
    "log_dist_cbd",
    "dist_chronic_flood_m",
    "flood_score_1km",
    "dist_water_m",
    "elevation_m",
    "dist_major_road_m",
    "dist_metro_km",
    "metro_proximity_2km",
    "dist_cbd_road_km",
    "duration_cbd_min",
    "dist_bus_m",
    "bus_stops_500m",
    "dist_heritage_km",
    "heritage_count_1km",
]
STRUCT_IMPUTE_COLS = [
    "dien_tich_m2",
    "mat_tien_m",
    "duong_vao_m",
    "so_phong_ngu",
    "so_wc",
    "so_tang",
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
    "log_dtsd_m2",
    "log_hdt_trieu_thang",
    "oof_dcl_te_log_pm2",
    "oof_knn5_log_pm2",
    "oof_knn5_same_type_log_pm2",
]
PRUNED_22_NEW_COLS = [
    "has_basement",
    "so_ham",
    "has_elevator",
    "is_corner_2mt",
    "has_compound_luxury",
    "has_building_kw",
    "has_partial_thocu",
    "dtsd_missing",
    "log_dtsd_m2",
    "log_floor_area_ratio",
    "has_hdt",
    "hdt_missing",
    "log_hdt_trieu_thang",
    "oof_dcl_te_log_pm2",
    "oof_dist_wealth_cluster_km",
    "oof_subdist_te_log_pm2",
    "oof_ward_te_log_pm2",
    "oof_knn5_log_pm2",
    "oof_knn15_log_pm2",
    "oof_knn5_log1p_price",
    "oof_knn5_same_type_log_pm2",
    "oof_knn1_dist_km",
]
KEY_ALIASES = {
    "dien_tich": "dien_tich_m2",
    "area": "dien_tich_m2",
    "mat_tien": "mat_tien_m",
    "duong_vao": "duong_vao_m",
    "phong_ngu": "so_phong_ngu",
    "wc": "so_wc",
    "tang": "so_tang",
    "phap_ly": "phap_ly_nhom",
    "noi_that": "noi_that_nhom",
    "loai_tin": "loai_tin_ord",
    "lat": "Latitude",
    "lon": "Longitude",
    "lng": "Longitude",
    "tieu_de": "Tiêu đề",
    "mo_ta": "Mô tả",
    "dia_chi": "Địa chỉ",
}


def make_poly2_pipe(all_cols, alpha=10.0):
    """Tạo Pipeline Polynomial bậc 2 (include_bias=False) + Ridge."""
    core = [c for c in POLY_CORE_COLS if c in all_cols]
    rest = [c for c in all_cols if c not in core]
    poly_branch = Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ])
    prep = ColumnTransformer([
        ("core_poly", poly_branch, core),
        ("rest_lin", StandardScaler(), rest),
    ])
    return Pipeline([("prep", prep), ("reg", Ridge(alpha=alpha))])


def build_reference_stats(full_df, y_raw):
    """Trích thống kê điền khuyết và mã hóa không gian từ 100% mẫu."""
    type_medians = (
        full_df.groupby("loai_bds")[STRUCT_IMPUTE_COLS]
        .median()
        .to_dict("index")
    )
    qh_gis = (
        full_df.groupby("quan_huyen")[GIS_REF_COLS]
        .median()
        .to_dict("index")
    )
    qh_road = (
        full_df.groupby("quan_huyen")["osm_road_tier"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )
    coords_rad = np.radians(
        full_df[["Latitude", "Longitude"]].astype(float).to_numpy()
    )
    gis_tree = BallTree(coords_rad, metric="haversine")
    spatial_enc = tf.SpatialWardEncoder(random_state=42).fit(full_df, y_raw)

    return {
        "n_samples": int(len(full_df)),
        "type_medians": type_medians,
        "global_struct": full_df[STRUCT_IMPUTE_COLS].median().to_dict(),
        "qh_gis": qh_gis,
        "qh_road": qh_road,
        "global_gis": full_df[GIS_REF_COLS].median().to_dict(),
        "global_road": str(full_df["osm_road_tier"].mode().iloc[0]),
        "gis_tree": gis_tree,
        "ref_gis_df": full_df[GIS_REF_COLS + ["osm_road_tier"]].reset_index(
            drop=True
        ),
        "spatial_encoder": spatial_enc,
        "valid_loai_bds": sorted(full_df["loai_bds"].unique().tolist()),
        "valid_quan_huyen": sorted(full_df["quan_huyen"].unique().tolist()),
        "valid_phap_ly": sorted(full_df["phap_ly_nhom"].unique().tolist()),
        "valid_noi_that": sorted(full_df["noi_that_nhom"].unique().tolist()),
    }


def _make_model_specs(x1, x2, x3, fs4_pruned_cols):
    """Tạo danh sách cấu hình 7 mô hình tham chiếu cục bộ."""
    lgbm_params = dict(
        n_estimators=350,
        learning_rate=0.03,
        num_leaves=45,
        min_child_samples=10,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=2,
        verbose=-1,
    )
    return [
        {
            "key": "SimpleLinear_LogArea",
            "group": "Traditional",
            "feature_set": "1_var_LogArea",
            "target_mode": "log1p",
            "cols": ["dien_tich_m2"],
            "est": Pipeline(
                [("scaler", StandardScaler()), ("reg", LinearRegression())]
            ),
            "note": "Baseline 1 biến log1p(dien_tich_m2) theo slide Bai05",
        },
        {
            "key": "OLS_FS1_32",
            "group": "Traditional",
            "feature_set": "FS1_32_CleanVIF",
            "target_mode": "log1p",
            "cols": list(x1.columns),
            "est": Pipeline(
                [("scaler", StandardScaler()), ("reg", LinearRegression())]
            ),
            "note": "Hồi quy tuyến tính 32 biến sạch đa cộng tuyến (VIF < 5)",
        },
        {
            "key": "Poly2_FS2_53",
            "group": "Traditional",
            "feature_set": "FS2_53_WithQH",
            "target_mode": "log1p",
            "cols": list(x2.columns),
            "est": make_poly2_pipe(list(x2.columns), alpha=10.0),
            "note": "Polynomial bậc 2 (include_bias=False) + Ridge FS2_53",
        },
        {
            "key": "Poly2_FS4_Pruned",
            "group": "Traditional",
            "feature_set": "FS4_Pruned_87",
            "target_mode": "log1p",
            "cols": fs4_pruned_cols,
            "est": make_poly2_pipe(fs4_pruned_cols, alpha=25.0),
            "note": "Polynomial bậc 2 + Ridge trên bộ nâng cấp FS4_Pruned",
        },
        {
            "key": "LightGBM_FS3_65",
            "group": "BlackBox",
            "feature_set": "FS3_65_SpatialExt",
            "target_mode": "log1p",
            "cols": list(x3.columns),
            "est": LGBMRegressor(**lgbm_params),
            "note": "Quán quân baseline trước nâng cấp trên FS3_65",
        },
        {
            "key": "LightGBM_FS4_Pruned",
            "group": "BlackBox",
            "feature_set": "FS4_Pruned_87",
            "target_mode": "log1p",
            "cols": fs4_pruned_cols,
            "est": LGBMRegressor(**lgbm_params),
            "note": "LightGBM log1p trên 87 biến (22/23 biến sau ablation)",
        },
        {
            "key": "XGB_Tweedie15_FS4_Pruned",
            "group": "BlackBox",
            "feature_set": "FS4_Pruned_87",
            "target_mode": "raw",
            "cols": fs4_pruned_cols,
            "est": XGBRegressor(
                objective="reg:tweedie",
                tweedie_variance_power=1.5,
                n_estimators=400,
                learning_rate=0.04,
                max_depth=4,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_lambda=3.0,
                random_state=42,
                n_jobs=2,
                verbosity=0,
            ),
            "note": "Quán quân đơn mô hình FS4_Pruned (Tweedie p=1.5 giá gốc)",
        },
    ]


def build_deploy_registry(data_dir=None, out_root=None):
    """Tái huấn luyện 7 mô hình trên 100% dữ liệu (1.818 mẫu)."""
    modeling_dir = Path(__file__).resolve().parent
    repo_root = modeling_dir.parent
    data_dir = Path(data_dir) if data_dir else repo_root / "data" / "splits"
    out_root = Path(out_root) if out_root else modeling_dir

    deploy_dir = out_root / "models" / "deploy"
    results_dir = out_root / "results"
    deploy_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(data_dir / "train_processed.csv", encoding="utf-8-sig")
    te_df = pd.read_csv(data_dir / "test_processed.csv", encoding="utf-8-sig")
    full_df = pd.concat([tr_df, te_df], ignore_index=True)

    y_raw = full_df["gia_ty"].astype(float)
    y_log = np.log1p(y_raw)

    x1, _, _ = fs.select_model_features(
        full_df,
        version="v2_no_wc",
        include_quan_huyen=False,
        log_cols="struct4",
    )
    x2, _, _ = fs.select_model_features(
        full_df,
        version="v2_no_wc",
        include_quan_huyen=True,
        log_cols="struct4",
    )
    x3_base, _, _ = fs.select_model_features(
        full_df,
        version="v1_with_wc",
        include_quan_huyen=True,
        log_cols="struct4",
    )
    x3 = pd.concat(
        [x3_base, full_df[tf.EXTRA_SPATIAL_COLS].astype(float)], axis=1
    )

    text_full = tf.extract_luxury_text_features(full_df)
    sp_oof = tf._compute_inner_oof(full_df, y_raw, n_inner=5, random_state=42)
    x4_full = pd.concat([x3, text_full, sp_oof], axis=1)
    fs4_pruned_cols = list(x3.columns) + PRUNED_22_NEW_COLS
    x4_pruned = x4_full[fs4_pruned_cols]

    ref_stats = build_reference_stats(full_df, y_raw)
    joblib.dump(ref_stats, deploy_dir / "reference_stats.joblib")

    x_lookup = {
        "1_var_LogArea": x1[["dien_tich_m2"]],
        "FS1_32_CleanVIF": x1,
        "FS2_53_WithQH": x2,
        "FS3_65_SpatialExt": x3,
        "FS4_Pruned_87": x4_pruned,
    }
    manifest = {
        "train_rows": int(len(full_df)),
        "refit_policy": "full_100_percent_clean_listings",
        "reference_stats_path": "models/deploy/reference_stats.joblib",
        "models": {},
    }
    for sp in _make_model_specs(x1, x2, x3, fs4_pruned_cols):
        x_mat = x_lookup[sp["feature_set"]][sp["cols"]]
        y_fit = y_log if sp["target_mode"] == "log1p" else y_raw
        sp["est"].fit(x_mat, y_fit)
        rel_path = f"models/deploy/{sp['key'].lower()}.joblib"
        joblib.dump(sp["est"], out_root / rel_path)
        manifest["models"][sp["key"]] = {
            "group": sp["group"],
            "feature_set": sp["feature_set"],
            "target_mode": sp["target_mode"],
            "n_features": len(sp["cols"]),
            "columns": sp["cols"],
            "model_path": rel_path,
            "note": sp["note"],
        }

    reg_path = results_dir / "deploy_registry.json"
    reg_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return reg_path
