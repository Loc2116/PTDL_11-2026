"""Quản lý lưu trữ mô hình và định tuyến dự đoán theo input động."""

import argparse
import json
from pathlib import Path
import sys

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


def _make_poly2_pipe(all_cols, alpha=10.0):
    """Tạo Pipeline Polynomial bậc 2 (include_bias=False) + Ridge."""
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
    return Pipeline([("prep", prep), ("reg", Ridge(alpha=alpha))])


def _build_reference_stats(full_df, y_raw):
    """Trích thống kê điền khuyết và bộ mã hóa không gian từ 100% mẫu."""
    type_medians = (
        full_df.groupby("loai_bds")[STRUCT_IMPUTE_COLS]
        .median()
        .to_dict("index")
    )
    global_struct = full_df[STRUCT_IMPUTE_COLS].median().to_dict()

    qh_gis = full_df.groupby("quan_huyen")[GIS_REF_COLS].median().to_dict(
        "index"
    )
    qh_road = (
        full_df.groupby("quan_huyen")["osm_road_tier"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )
    global_gis = full_df[GIS_REF_COLS].median().to_dict()
    global_road = str(full_df["osm_road_tier"].mode().iloc[0])

    ref_coords_rad = np.radians(
        full_df[["Latitude", "Longitude"]].astype(float).to_numpy()
    )
    gis_tree = BallTree(ref_coords_rad, metric="haversine")
    spatial_enc = tf.SpatialWardEncoder(random_state=42).fit(full_df, y_raw)

    return {
        "n_samples": int(len(full_df)),
        "type_medians": type_medians,
        "global_struct": global_struct,
        "qh_gis": qh_gis,
        "qh_road": qh_road,
        "global_gis": global_gis,
        "global_road": global_road,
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


def build_deploy_registry(
    data_dir=None,
    out_root=None,
):
    """Tái huấn luyện 7 mô hình đại diện trên 100% dữ liệu (1.818 mẫu)."""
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

    # Dùng 5-fold OOF trên 1.818 mẫu cho các đặc trưng không gian FS4_Pruned
    text_full = tf.extract_luxury_text_features(full_df)
    sp_oof = tf._compute_inner_oof(full_df, y_raw, n_inner=5, random_state=42)
    x4_full = pd.concat([x3, text_full, sp_oof], axis=1)
    fs4_pruned_cols = list(x3.columns) + PRUNED_22_NEW_COLS
    x4_pruned = x4_full[fs4_pruned_cols]

    ref_stats = _build_reference_stats(full_df, y_raw)
    ref_path = deploy_dir / "reference_stats.joblib"
    joblib.dump(ref_stats, ref_path)

    specs = [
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
            "est": _make_poly2_pipe(list(x2.columns), alpha=10.0),
            "note": "Polynomial bậc 2 (include_bias=False) + Ridge FS2_53",
        },
        {
            "key": "Poly2_FS4_Pruned",
            "group": "Traditional",
            "feature_set": "FS4_Pruned_87",
            "target_mode": "log1p",
            "cols": fs4_pruned_cols,
            "est": _make_poly2_pipe(fs4_pruned_cols, alpha=25.0),
            "note": "Polynomial bậc 2 + Ridge trên bộ nâng cấp FS4_Pruned",
        },
        {
            "key": "LightGBM_FS3_65",
            "group": "BlackBox",
            "feature_set": "FS3_65_SpatialExt",
            "target_mode": "log1p",
            "cols": list(x3.columns),
            "est": LGBMRegressor(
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
            ),
            "note": "Quán quân baseline trước nâng cấp trên FS3_65",
        },
        {
            "key": "LightGBM_FS4_Pruned",
            "group": "BlackBox",
            "feature_set": "FS4_Pruned_87",
            "target_mode": "log1p",
            "cols": fs4_pruned_cols,
            "est": LGBMRegressor(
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
            ),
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
    for sp in specs:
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


class ModelRegistry:
    """Nạp mô hình deploy và định tuyến theo số biến người dùng nhập."""

    def __init__(self, base_dir, manifest, ref_stats):
        self.base_dir = Path(base_dir)
        self.manifest = manifest
        self.ref = ref_stats
        self._loaded = {}

    @classmethod
    def load(cls, modeling_dir=None):
        """Khởi tạo Registry từ 04_modeling/results/deploy_registry.json."""
        base = Path(modeling_dir) if modeling_dir else Path(__file__).parent
        reg_path = base / "results" / "deploy_registry.json"
        manifest = json.loads(reg_path.read_text(encoding="utf-8"))
        ref_stats = joblib.load(base / manifest["reference_stats_path"])
        return cls(base, manifest, ref_stats)

    def list_models(self):
        """Trả về bảng tóm tắt các mô hình sẵn sàng trong registry."""
        rows = [
            {"key": k, **meta}
            for k, meta in self.manifest["models"].items()
        ]
        return pd.DataFrame(rows).drop(columns=["columns"])

    def _get_estimator(self, key):
        if key not in self.manifest["models"]:
            raise KeyError(f"Không tìm thấy mô hình '{key}' trong registry")
        if key not in self._loaded:
            m_path = self.base_dir / self.manifest["models"][key]["model_path"]
            self._loaded[key] = joblib.load(m_path)
        return self._loaded[key]

    @staticmethod
    def _normalize_inputs(user_inputs):
        """Chuẩn hóa tên khóa alias và lọc giá trị hợp lệ."""
        norm = {}
        for k, v in user_inputs.items():
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            if isinstance(v, str) and not v.strip():
                continue
            canon = KEY_ALIASES.get(k, k)
            norm[canon] = v
        if "dien_tich_m2" not in norm:
            raise ValueError("Input tối thiểu bắt buộc phải có 'dien_tich_m2'")
        return norm

    def route_model(self, norm_inputs, model_key="auto", prefer_family="auto"):
        """Định tuyến chọn tầng mô hình tối ưu theo tập biến người dùng."""
        if model_key != "auto":
            return model_key, f"Chỉ định trực tiếp mô hình '{model_key}'."

        keys = set(norm_inputs.keys())
        has_gps = "Latitude" in keys and "Longitude" in keys
        has_text = bool(keys & {"Tiêu đề", "Mô tả", "Địa chỉ"})
        has_qh = "quan_huyen" in keys
        other_struct = keys - {"dien_tich_m2", "quan_huyen"}

        if has_gps or has_text:
            chosen = (
                "Poly2_FS4_Pruned"
                if prefer_family == "traditional"
                else "XGB_Tweedie15_FS4_Pruned"
            )
            why = (
                "Có GPS hoặc mô tả/địa chỉ -> chọn tầng FS4_Pruned (87 biến)."
            )
            return chosen, why

        if has_qh:
            chosen = (
                "LightGBM_FS3_65"
                if prefer_family == "blackbox"
                else "Poly2_FS2_53"
            )
            why = (
                "Có Quận/Huyện (chưa có GPS/mô tả) -> chọn tầng FS2_53/FS3."
            )
            return chosen, why

        if not other_struct:
            return (
                "SimpleLinear_LogArea",
                "Chỉ có duy nhất dien_tich_m2 -> dùng SimpleLinear (1 biến).",
            )

        return (
            "OLS_FS1_32",
            "Có thuộc tính cấu trúc (không có Quận/GPS) -> dùng OLS_FS1_32.",
        )

    def _build_query_row(self, norm_inputs, ref_cols):
        """Tạo 1 dòng DataFrame khớp schema 87 biến kèm danh sách tự điền."""
        imputed = {}
        row = {}
        loai_bds = norm_inputs.get("loai_bds", "Nhà riêng")
        if "loai_bds" not in norm_inputs:
            imputed["loai_bds"] = loai_bds
        row["loai_bds"] = loai_bds

        quan_huyen = norm_inputs.get("quan_huyen", "Thành phố Thủ Đức")
        if "quan_huyen" not in norm_inputs:
            imputed["quan_huyen"] = quan_huyen
        row["quan_huyen"] = quan_huyen

        # Điền thông số cấu trúc + bật cờ *_missing khi người dùng bỏ trống
        bds_meds = self.ref["type_medians"].get(
            loai_bds, self.ref["global_struct"]
        )
        for col in STRUCT_IMPUTE_COLS:
            if col in norm_inputs:
                row[col] = float(norm_inputs[col])
                if col != "dien_tich_m2":
                    row[f"{col}_missing"] = 0.0
            else:
                fallback_v = self.ref["global_struct"][col]
                fill_v = float(bds_meds.get(col, fallback_v))
                row[col] = fill_v
                imputed[col] = round(fill_v, 3)
                if col != "dien_tich_m2":
                    row[f"{col}_missing"] = 1.0

        for cat_col, default_val in [
            ("phap_ly_nhom", "Chưa rõ"),
            ("noi_that_nhom", "Chưa rõ"),
        ]:
            if cat_col in norm_inputs:
                row[cat_col] = str(norm_inputs[cat_col])
            else:
                row[cat_col] = default_val
                imputed[cat_col] = default_val

        for ohe_col in fs.COMMON_OHE_FEATURES:
            matched = False
            for cat_col in ("loai_bds", "phap_ly_nhom", "noi_that_nhom"):
                prefix = f"{cat_col}_"
                if ohe_col.startswith(prefix):
                    cat_val = ohe_col[len(prefix) :]
                    matched = row[cat_col] == cat_val
                    break
            row[ohe_col] = 1.0 if matched else 0.0

        for flag_col in ("loai_tin_ord", "co_via_he", "hem_xe_hoi"):
            if flag_col in norm_inputs:
                row[flag_col] = float(norm_inputs[flag_col])
            else:
                row[flag_col] = 0.0
                imputed[flag_col] = 0.0

        # Điền GIS theo BallTree láng giềng gần nhất nếu có GPS, else theo Quận
        has_gps = "Latitude" in norm_inputs and "Longitude" in norm_inputs
        if has_gps:
            lat = float(norm_inputs["Latitude"])
            lon = float(norm_inputs["Longitude"])
            _, idx = self.ref["gis_tree"].query(
                np.radians([[lat, lon]]), k=1
            )
            nn_row = self.ref["ref_gis_df"].iloc[int(idx[0, 0])]
            for c in GIS_REF_COLS:
                row[c] = float(nn_row[c])
            row["Latitude"] = lat
            row["Longitude"] = lon
            d_cbd = self._haversine_cbd(lat, lon)
            row["log_dist_cbd"] = float(np.log1p(d_cbd))
            row["osm_road_tier"] = str(
                norm_inputs.get("osm_road_tier", nn_row["osm_road_tier"])
            )
            if "osm_road_tier" not in norm_inputs:
                imputed["osm_road_tier"] = row["osm_road_tier"]
        else:
            qh_map = self.ref["qh_gis"].get(quan_huyen, self.ref["global_gis"])
            for c in GIS_REF_COLS:
                row[c] = float(qh_map[c])
                imputed[c] = round(float(qh_map[c]), 4)
            row["osm_road_tier"] = str(
                norm_inputs.get(
                    "osm_road_tier",
                    self.ref["qh_road"].get(
                        quan_huyen, self.ref["global_road"]
                    ),
                )
            )
            if "osm_road_tier" not in norm_inputs:
                imputed["osm_road_tier"] = row["osm_road_tier"]

        for txt_col in ("Tiêu đề", "Mô tả", "Địa chỉ"):
            row[txt_col] = str(norm_inputs.get(txt_col, ""))
        row["gia_ty"] = 10.0

        q_df = pd.DataFrame([row])
        ref_base_cols = [
            c
            for c in self.manifest["models"]["LightGBM_FS3_65"]["columns"]
            if c not in tf.EXTRA_SPATIAL_COLS
        ]
        x_base, _, _ = fs.select_model_features(
            q_df,
            version="v1_with_wc",
            include_quan_huyen=True,
            log_cols="struct4",
            reference_columns=ref_base_cols,
        )
        x3_q = pd.concat(
            [x_base, q_df[tf.EXTRA_SPATIAL_COLS].astype(float)], axis=1
        )
        x_text_q = tf.extract_luxury_text_features(q_df)
        x_sp_q = self.ref["spatial_encoder"].transform(q_df)
        x_full_q = pd.concat([x3_q, x_text_q, x_sp_q], axis=1)
        cat_keys = ("loai_bds", "phap_ly_nhom", "noi_that_nhom", "osm_road")
        has_qh_col = any(c.startswith("qh_") for c in ref_cols)
        used_imputed = {
            k: v
            for k, v in imputed.items()
            if k in ref_cols
            or (k == "quan_huyen" and has_qh_col)
            or (
                any(k.startswith(p) for p in cat_keys)
                and any(c.startswith(k.split("_nhom")[0]) for c in ref_cols)
            )
        }
        return x_full_q[ref_cols], used_imputed

    @staticmethod
    def _haversine_cbd(lat, lon):
        """Tính khoảng cách Haversine (km) tới Chợ Bến Thành."""
        r_lat1, r_lon1 = np.radians(lat), np.radians(lon)
        r_lat2, r_lon2 = np.radians(CBD_BEN_THANH[0]), np.radians(
            CBD_BEN_THANH[1]
        )
        dlat, dlon = r_lat2 - r_lat1, r_lon2 - r_lon1
        a = (
            np.sin(dlat / 2.0) ** 2
            + np.cos(r_lat1) * np.cos(r_lat2) * np.sin(dlon / 2.0) ** 2
        )
        return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a)))

    def predict_dynamic(
        self, user_inputs, model_key="auto", prefer_family="auto"
    ):
        """Dự đoán giá nhà (tỷ VNĐ) từ input bất kỳ của người dùng."""
        norm = self._normalize_inputs(user_inputs)
        chosen_key, reason = self.route_model(
            norm, model_key=model_key, prefer_family=prefer_family
        )
        meta = self.manifest["models"][chosen_key]
        x_row, imputed = self._build_query_row(norm, meta["columns"])
        est = self._get_estimator(chosen_key)
        pred_val = float(est.predict(x_row)[0])
        pred_ty = (
            float(np.expm1(np.clip(pred_val, -20.0, 20.0)))
            if meta["target_mode"] == "log1p"
            else max(0.1, pred_val)
        )
        area = max(float(norm["dien_tich_m2"]), 1.0)
        return {
            "predicted_price_ty": round(pred_ty, 2),
            "price_per_m2_trieu": round(pred_ty * 1000.0 / area, 1),
            "model_used": chosen_key,
            "model_group": meta["group"],
            "feature_set_used": meta["feature_set"],
            "routing_reason": reason,
            "provided_fields": sorted(norm.keys()),
            "imputed_fields": imputed,
        }

    def compare_models(self, user_inputs):
        """So sánh dự đoán của cả 7 mô hình trên cùng input người dùng."""
        rows = []
        for k in self.manifest["models"]:
            res = self.predict_dynamic(user_inputs, model_key=k)
            rows.append(
                {
                    "model": k,
                    "group": res["model_group"],
                    "feature_set": res["feature_set_used"],
                    "predicted_price_ty": res["predicted_price_ty"],
                    "price_per_m2_trieu": res["price_per_m2_trieu"],
                }
            )
        return pd.DataFrame(rows)


def main():
    """Điểm chạy CLI để build registry hoặc kiểm thử input động."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Build/Test Deploy Registry")
    parser.add_argument(
        "--build",
        action="store_true",
        help="Huấn luyện lại toàn bộ dữ liệu và lưu model",
    )
    args = parser.parse_args()
    if args.build:
        reg_p = build_deploy_registry()
        print("Đã tạo registry tại:", reg_p)
    reg = ModelRegistry.load()
    print(reg.list_models().to_string(index=False))


if __name__ == "__main__":
    main()
