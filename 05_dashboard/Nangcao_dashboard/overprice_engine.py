"""Module định giá nhà từ gói bàn giao kaggle_final và kiểm tra giá."""

from collections import UserList
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn.compose._column_transformer as _sklearn_ct

if not hasattr(_sklearn_ct, "_RemainderColsList"):
    class _RemainderColsList(UserList):
        """Tương thích ngược khi nạp ColumnTransformer sklearn 1.6."""

    _sklearn_ct._RemainderColsList = _RemainderColsList

from Nangcao_dashboard.overprice_narrative import (
    build_overprice_decisions as _build_overprice_decisions,
    classify_verdict as _classify_verdict,
)
from Nangcao_dashboard.smart_narrative import format_vn_number

REPO_ROOT = Path(__file__).resolve().parents[2]
DELIVERY_DIR = REPO_ROOT / "04_modeling" / "kaggle_final" / "delivery"
REGISTRY_PATH = DELIVERY_DIR / "model_registry.json"
METRICS_PATH = DELIVERY_DIR / "results" / "final_metrics.csv"
PRED_TEST_PATH = DELIVERY_DIR / "results" / "predictions_test.csv"
CLEAN_DATA_PATH = (
    REPO_ROOT / "data" / "processed" / "data_clean_notImpute.csv"
)

if str(DELIVERY_DIR) not in sys.path:
    sys.path.insert(0, str(DELIVERY_DIR))

import engine as kf_engine  # noqa: E402

PRIMARY_MODEL_NAME = "LGBM_Tweedie"
COMPARE_MODEL_NAMES = (
    "LGBM_Tweedie",
    "XGB",
    "OLS",
    "Poly",
    "Simple",
)
MODEL_DISPLAY_LABELS = {
    "LGBM_Tweedie": "LGBM Tweedie (FS4)",
    "XGB": "XGBoost (FS4)",
    "OLS": "OLS (FS4)",
    "Poly": "Poly3 Ridge (FS3)",
    "Simple": "Simple Linear (FS1)",
}
ROAD_REF_CATEGORY = "Khu dân cư (residential)"
ROAD_TIERS = (
    "Không rõ (tự suy theo khu vực)",
    "Trục chính (trunk/primary)",
    "Liên khu (secondary/tertiary)",
    "Khu dân cư (residential)",
    "Hẻm/Nội bộ (service/unclassified)",
    "Chưa xác định (>100m)",
)
PHAP_LY_OPTIONS = (
    "Chưa rõ",
    "Sổ đỏ/Sổ hồng",
    "Hợp đồng mua bán",
    "Đang chờ sổ",
    "Khác",
)
NOI_THAT_OPTIONS = (
    "Chưa rõ",
    "Đầy đủ",
    "Cơ bản",
    "Không nội thất/Thô",
)
_OPTIONAL_LABEL_MAP = (
    ("mat_tien_m", "Mặt tiền"),
    ("duong_vao_m", "Đường vào"),
    ("so_phong_ngu", "Số phòng ngủ"),
    ("so_wc", "Số WC"),
    ("so_tang", "Số tầng"),
)


def _build_wide_test_preds(registry):
    """Chuyển predictions_test.csv sang dạng rộng cho 5 mô hình."""
    if not PRED_TEST_PATH.exists():
        return None
    raw = pd.read_csv(PRED_TEST_PATH, encoding="utf-8-sig")
    pieces = []
    for m_name in COMPARE_MODEL_NAMES:
        fs_name = registry["models"][m_name]["fs"]
        sub = raw[(raw["kind"] == m_name) & (raw["fs"] == fs_name)][
            ["Mã tin", "price", "pred"]
        ].copy()
        if sub.empty:
            continue
        sub[f"pred_log_{m_name}"] = np.log1p(
            np.clip(sub["pred"].to_numpy(dtype=float), 0.0, None)
        )
        pieces.append(sub.drop(columns=["pred"]))
    if not pieces:
        return None
    wide = pieces[0]
    for nxt in pieces[1:]:
        wide = wide.merge(nxt, on=["Mã tin", "price"], how="inner")
    return wide.rename(columns={"price": "gia_ty"})


def load_valuation_artifacts():
    """Nạp model registry, preprocessor, 5 mô hình joblib và metric."""
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = json.load(f)

    prep, ref = joblib.load(DELIVERY_DIR / "preprocessing.joblib")
    init_imp = prep["imputer"]["imputer"].initial_imputer_
    if not hasattr(init_imp, "_fill_dtype") and hasattr(
        init_imp, "_fit_dtype"
    ):
        init_imp._fill_dtype = init_imp._fit_dtype
    models = {
        m_name: joblib.load(DELIVERY_DIR / registry["models"][m_name]["path"])
        for m_name in COMPARE_MODEL_NAMES
    }

    metrics_raw = pd.read_csv(METRICS_PATH, encoding="utf-8-sig")
    metrics_df = metrics_raw.rename(
        columns={
            "kind": "model",
            "r2_log_test": "test_r2_log",
            "r2_log_cv": "cv_r2_log",
            "mae_test": "test_mae_raw",
            "r2_test": "test_r2_raw",
            "medae_test": "test_medae_raw",
            "rmse_test": "test_rmse_raw",
        }
    ).copy()
    metrics_df["group"] = metrics_df["model"].map(
        lambda k: registry["models"][k]["group"]
    )
    metrics_df["feature_set"] = metrics_df["model"].map(
        lambda k: registry["models"][k]["fs"]
    )

    train_ref = (
        pd.read_csv(CLEAN_DATA_PATH, encoding="utf-8-sig")
        if CLEAN_DATA_PATH.exists()
        else None
    )
    return {
        "registry": registry,
        "prep": prep,
        "ref": ref,
        "models": models,
        "metrics": metrics_df,
        "train_ref": train_ref,
        "test_preds": _build_wide_test_preds(registry),
    }


def _detect_input_level(u_clean):
    """Xác định mức độ đầy đủ thông tin khớp predictor.py."""
    level = "area"
    if set(kf_engine.BASE) <= set(u_clean):
        level = "basic"
    if level == "basic" and "so_phong_ngu" in u_clean:
        level = "five"
    if {
        kf_engine.A,
        kf_engine.Q,
        kf_engine.B,
        *kf_engine.FIELDS,
    } <= set(u_clean):
        level = "extended"
    if set(kf_engine.GPS) <= set(u_clean):
        level = "gps"
    return level


def _apply_optional_overrides(expanded_df, user_input, filled_notes):
    """Áp dụng các tùy chọn phụ từ form (pháp lý, nội thất, đường)."""
    for key, prefix in (
        ("phap_ly_nhom", "phap_ly_nhom_"),
        ("noi_that_nhom", "noi_that_nhom_"),
    ):
        val = user_input.get(key)
        if val and val != "Chưa rõ":
            for col in expanded_df.columns:
                if col.startswith(prefix):
                    expanded_df[col] = 0.0
            target_col = f"{prefix}{val}"
            if target_col in expanded_df.columns:
                expanded_df[target_col] = 1.0

    road_tier = user_input.get("osm_road_tier")
    if road_tier and not str(road_tier).startswith("Không rõ"):
        expanded_df["osm_road_tier"] = str(road_tier)
    else:
        inferred = str(expanded_df["osm_road_tier"].iloc[0])
        filled_notes.append(f"Loại đường: suy theo khu vực ({inferred})")

    for flag_col in ("co_via_he", "hem_xe_hoi"):
        opt = user_input.get(flag_col, "Không rõ")
        if opt == "Có":
            expanded_df[flag_col] = 1.0
        elif opt == "Không":
            expanded_df[flag_col] = 0.0
    return expanded_df


def build_feature_sets(user_input, artifacts):
    """Chuẩn hóa form nhập thành các ma trận FS1–FS4 kaggle_final."""
    registry = artifacts["registry"]
    prep = artifacts["prep"]
    ref = artifacts["ref"]
    train_ref = artifacts.get("train_ref")

    raw_qh = user_input.get("quan_huyen")
    quan_huyen = (
        None
        if not raw_qh or str(raw_qh).startswith("Chưa chọn")
        else str(raw_qh)
    )
    raw_type = user_input.get("loai_bds")
    loai_bds = (
        None
        if not raw_type
        or raw_type == "Tất cả"
        or str(raw_type).startswith("Chưa rõ")
        else str(raw_type)
    )

    pair_count = None
    pair_warning = None
    if train_ref is not None and quan_huyen and loai_bds:
        pair_count = int(
            (
                (train_ref["quan_huyen"] == quan_huyen)
                & (train_ref["loai_bds"] == loai_bds)
            ).sum()
        )
        if pair_count == 0:
            pair_warning = (
                f"Tổ hợp {loai_bds} tại {quan_huyen} chưa xuất hiện "
                "trong dữ liệu gốc; các thông số trống được suy từ "
                "mặt bằng chung."
            )
        elif pair_count < 3:
            pair_warning = (
                f"Tổ hợp {loai_bds} tại {quan_huyen} chỉ có "
                f"{pair_count} mẫu; kết quả mang tính tham khảo."
            )

    filled_notes = []
    u_clean = {}

    area_in = user_input.get("dien_tich_m2")
    if area_in is not None and float(area_in) > 0:
        area_val = float(area_in)
    else:
        area_val = (
            float(train_ref["dien_tich_m2"].median())
            if train_ref is not None
            else 90.0
        )
        filled_notes.append(
            f"Diện tích: dùng trung vị ({format_vn_number(area_val, 0)} m²)"
        )
    u_clean[kf_engine.A] = area_val

    if quan_huyen and quan_huyen in registry["levels"]["quan_huyen"]:
        u_clean[kf_engine.Q] = quan_huyen
    else:
        filled_notes.append(
            "Quận/Huyện: chưa chọn (dùng nền phổ biến trong dữ liệu)"
        )

    if loai_bds and loai_bds in registry["levels"]["loai_bds"]:
        u_clean[kf_engine.B] = loai_bds
    else:
        filled_notes.append("Loại BĐS: mặc định theo phổ biến dữ liệu")

    for col_name, label in _OPTIONAL_LABEL_MAP:
        val = user_input.get(col_name)
        if val is not None and float(val) > 0:
            u_clean[col_name] = float(val)
        else:
            filled_notes.append(f"{label}: tự điền qua IterativeImputer")

    for text_col in ("Tiêu đề", "Mô tả", "Địa chỉ"):
        val = user_input.get(text_col)
        if val:
            u_clean[text_col] = str(val)

    input_level = _detect_input_level(u_clean)
    routed_model = registry["routes"][input_level]

    expanded = kf_engine.expand(pd.DataFrame([u_clean]), ref)
    expanded = _apply_optional_overrides(expanded, user_input, filled_notes)
    feature_sets = kf_engine.features(expanded, prep)

    meta = {
        "area_m2": area_val,
        "quan_huyen": quan_huyen,
        "loai_bds": str(expanded[kf_engine.B].iloc[0]),
        "filled_notes": filled_notes,
        "pair_count": pair_count,
        "pair_warning": pair_warning,
        "input_level": input_level,
        "routed_model": routed_model,
    }
    return feature_sets, meta


def evaluate_overprice(
    artifacts,
    user_input,
    asking_price_ty,
    df_market,
    selected_model=PRIMARY_MODEL_NAME,
):
    """Dự đoán giá bằng 5 mô hình kaggle_final và xuất Decision."""
    feature_sets, meta = build_feature_sets(user_input, artifacts)
    registry = artifacts["registry"]
    models = artifacts["models"]
    metrics_df = artifacts["metrics"]
    limits = registry["limits"]
    level_key = meta["input_level"]

    preds = {}
    for m_name in COMPARE_MODEL_NAMES:
        fs_name = registry["models"][m_name]["fs"]
        x_df = feature_sets[fs_name]
        pred_ty = float(kf_engine.infer(models[m_name], x_df)[0])
        pred_log = float(np.log1p(max(pred_ty, 0.0)))
        q = float(
            limits.get(f"{m_name}_{level_key}", limits[f"{m_name}_full"])
        )
        m_row = metrics_df[metrics_df["model"] == m_name].iloc[0]
        preds[m_name] = {
            "pred_log": pred_log,
            "pred_ty": pred_ty,
            "band_lo": max(0.0, float(np.expm1(max(pred_log - q, -20.0)))),
            "band_hi": float(np.expm1(min(pred_log + q, 20.0))),
            "test_r2_log": float(m_row["test_r2_log"]),
            "cv_r2_log": float(m_row["cv_r2_log"]),
            "test_mae_raw": float(m_row["test_mae_raw"]),
            "test_r2_raw": float(m_row["test_r2_raw"]),
            "feature_set": fs_name,
            "group": str(m_row["group"]),
        }

    primary = preds[selected_model]
    fair_ty = primary["pred_ty"]
    asking_ty = float(asking_price_ty)
    diff_ty = asking_ty - fair_ty
    diff_pct = (diff_ty / max(fair_ty, 0.05)) * 100.0
    verdict, tone, verdict_desc = _classify_verdict(diff_pct)

    peers = df_market[df_market["loai_bds"] == meta["loai_bds"]]
    if meta["quan_huyen"]:
        qh_peers = peers[peers["quan_huyen"] == meta["quan_huyen"]]
        if len(qh_peers) >= 3:
            peers = qh_peers
    if peers.empty:
        peers = df_market

    ask_unit = (asking_ty * 1000.0) / meta["area_m2"]
    fair_unit = (fair_ty * 1000.0) / meta["area_m2"]
    peer_unit_med = float(peers["don_gia_tr_m2"].median())
    peer_pct_rank = float((peers["gia_ty"] <= asking_ty).mean() * 100.0)

    decisions = _build_overprice_decisions(
        asking_ty,
        fair_ty,
        diff_ty,
        diff_pct,
        ask_unit,
        fair_unit,
        peer_unit_med,
        peer_pct_rank,
        meta,
        preds,
        selected_model,
    )

    return {
        "selected_model": selected_model,
        "asking_ty": asking_ty,
        "fair_ty": fair_ty,
        "diff_ty": diff_ty,
        "diff_pct": diff_pct,
        "verdict": verdict,
        "tone": tone,
        "verdict_desc": verdict_desc,
        "ask_unit": ask_unit,
        "fair_unit": fair_unit,
        "peer_unit_med": peer_unit_med,
        "peer_q1_ty": float(peers["gia_ty"].quantile(0.25)),
        "peer_med_ty": float(peers["gia_ty"].median()),
        "peer_q3_ty": float(peers["gia_ty"].quantile(0.75)),
        "peer_count": int(len(peers)),
        "peer_pct_rank": peer_pct_rank,
        "preds": preds,
        "meta": meta,
        "decisions": decisions,
    }
