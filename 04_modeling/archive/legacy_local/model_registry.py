"""Quản lý lưu trữ mô hình và định tuyến dự đoán theo input động."""

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

import feature_selector as fs
from registry_builder import (  # noqa: F401
    CBD_BEN_THANH,
    EARTH_RADIUS_KM,
    GIS_REF_COLS,
    KEY_ALIASES,
    POLY_CORE_COLS,
    PRUNED_22_NEW_COLS,
    STRUCT_IMPUTE_COLS,
    build_deploy_registry,
    build_reference_stats as _build_reference_stats,
    make_poly2_pipe as _make_poly2_pipe,
)
import tail_features as tf


class ModelRegistry:
    """Nạp mô hình deploy và định tuyến theo số biến người dùng nhập."""

    def __init__(self, base_dir, manifest, ref_stats):
        """Khởi tạo instance với thư mục, manifest và thống kê mẫu."""
        self.base_dir = Path(base_dir)
        self.manifest = manifest
        self.ref = ref_stats
        self._loaded = {}

    @classmethod
    def load(cls, modeling_dir=None):
        """Khởi tạo Registry từ tệp deploy_registry.json."""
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
        """Nạp và cache estimator joblib theo khóa mô hình."""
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
            norm[KEY_ALIASES.get(k, k)] = v
        if "dien_tich_m2" not in norm:
            raise ValueError("Input tối thiểu bắt buộc phải có 'dien_tich_m2'")
        return norm

    def route_model(self, norm_inputs, model_key="auto", prefer_family="auto"):
        """Định tuyến chọn tầng mô hình theo tập biến người dùng."""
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
            return (
                chosen,
                "Có GPS hoặc mô tả/địa chỉ -> chọn tầng FS4_Pruned (87 biến).",
            )

        if has_qh:
            chosen = (
                "LightGBM_FS3_65"
                if prefer_family == "blackbox"
                else "Poly2_FS2_53"
            )
            return (
                chosen,
                "Có Quận/Huyện (chưa có GPS/mô tả) -> chọn tầng FS2_53/FS3.",
            )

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
        """Tạo 1 dòng DataFrame khớp schema 87 biến, ghi chú tự điền."""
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

        bds_meds = self.ref["type_medians"].get(
            loai_bds, self.ref["global_struct"]
        )
        for col in STRUCT_IMPUTE_COLS:
            if col in norm_inputs:
                row[col] = float(norm_inputs[col])
                if col != "dien_tich_m2":
                    row[f"{col}_missing"] = 0.0
            else:
                fill_v = float(
                    bds_meds.get(col, self.ref["global_struct"][col])
                )
                row[col] = fill_v
                imputed[col] = round(fill_v, 3)
                if col != "dien_tich_m2":
                    row[f"{col}_missing"] = 1.0

        for cat_col in ("phap_ly_nhom", "noi_that_nhom"):
            if cat_col in norm_inputs:
                row[cat_col] = str(norm_inputs[cat_col])
            else:
                row[cat_col] = "Chưa rõ"
                imputed[cat_col] = "Chưa rõ"

        for ohe_col in fs.COMMON_OHE_FEATURES:
            matched = False
            for cat_col in ("loai_bds", "phap_ly_nhom", "noi_that_nhom"):
                prefix = f"{cat_col}_"
                if ohe_col.startswith(prefix):
                    matched = row[cat_col] == ohe_col[len(prefix) :]
                    break
            row[ohe_col] = 1.0 if matched else 0.0

        for flag_col in ("loai_tin_ord", "co_via_he", "hem_xe_hoi"):
            if flag_col in norm_inputs:
                row[flag_col] = float(norm_inputs[flag_col])
            else:
                row[flag_col] = 0.0
                imputed[flag_col] = 0.0

        has_gps = "Latitude" in norm_inputs and "Longitude" in norm_inputs
        if has_gps:
            lat = float(norm_inputs["Latitude"])
            lon = float(norm_inputs["Longitude"])
            _, idx = self.ref["gis_tree"].query(np.radians([[lat, lon]]), k=1)
            nn_row = self.ref["ref_gis_df"].iloc[int(idx[0, 0])]
            for c in GIS_REF_COLS:
                row[c] = float(nn_row[c])
            row["Latitude"] = lat
            row["Longitude"] = lon
            row["log_dist_cbd"] = float(
                np.log1p(self._haversine_cbd(lat, lon))
            )
            row["osm_road_tier"] = str(
                norm_inputs.get("osm_road_tier", nn_row["osm_road_tier"])
            )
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
        r_lat2 = np.radians(CBD_BEN_THANH[0])
        r_lon2 = np.radians(CBD_BEN_THANH[1])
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
        """So sánh dự đoán cả 7 mô hình trên cùng input người dùng."""
        rows = []
        for k in self.manifest["models"]:
            res = self.predict_dynamic(user_inputs, model_key=k)
            rows.append({
                "model": k,
                "group": res["model_group"],
                "feature_set": res["feature_set_used"],
                "predicted_price_ty": res["predicted_price_ty"],
                "price_per_m2_trieu": res["price_per_m2_trieu"],
            })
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
