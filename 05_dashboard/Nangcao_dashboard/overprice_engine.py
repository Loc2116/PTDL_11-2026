"""Module định giá nhà từ Model Registry và phát hiện Overprice.

Nạp các mô hình đã huấn luyện (tập đặc trưng FS2_55_WithQH - 24 quận)
từ model_registry.json, tự động điền khuyết hợp lý cho các trường
người dùng bỏ trống và đối chiếu giá rao bán với giá thị trường.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from Nangcao_dashboard.smart_narrative import (
    format_vn_int,
    format_vn_number,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_DIR = REPO_ROOT / "04_modeling" / "v2_24q_iterative"
REGISTRY_PATH = V2_DIR / "results" / "model_registry.json"
METRICS_PATH = V2_DIR / "results" / "benchmark_metrics.csv"
TRAIN_SPLIT_PATH = V2_DIR / "splits" / "train_processed.csv"
TEST_PRED_PATH = V2_DIR / "results" / "test_predictions.csv"

FEATURE_SET_NAME = "FS2_55_WithQH"
PRIMARY_MODEL_NAME = "LightGBM"
COMPARE_MODEL_NAMES = (
    "LightGBM",
    "HistGradientBoosting",
    "XGBoost",
    "Poly2_Core_Ridge",
)
STRUCT4_LOG_COLS = (
    "dien_tich_m2",
    "mat_tien_m",
    "duong_vao_m",
    "so_phong_ngu",
)
SPATIAL_BG_COLS = (
    "log_dist_cbd",
    "dist_chronic_flood_m",
    "flood_score_1km",
    "dist_water_m",
    "elevation_m",
    "dist_major_road_m",
)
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


def load_valuation_artifacts():
    """Nạp model registry, bảng metric, mô hình joblib và tập tham chiếu."""
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = json.load(f)

    metrics_df = pd.read_csv(METRICS_PATH, encoding="utf-8-sig")
    fs2_metrics = metrics_df[
        metrics_df["feature_set"] == FEATURE_SET_NAME
    ].copy()

    models = {}
    columns = None
    for entry in registry:
        if entry["feature_set"] != FEATURE_SET_NAME:
            continue
        m_name = entry["model"]
        if m_name in COMPARE_MODEL_NAMES:
            model_file = V2_DIR / entry["model_path"]
            models[m_name] = joblib.load(model_file)
            if columns is None:
                columns = list(entry["columns"])

    train_ref = pd.read_csv(TRAIN_SPLIT_PATH, encoding="utf-8-sig")
    test_preds = (
        pd.read_csv(TEST_PRED_PATH, encoding="utf-8-sig")
        if TEST_PRED_PATH.exists()
        else None
    )
    return {
        "models": models,
        "columns": columns,
        "metrics": fs2_metrics,
        "train_ref": train_ref,
        "test_preds": test_preds,
    }


def _pick_reference_subset(train_ref, quan_huyen, loai_bds):
    """Chọn tập tham chiếu phân tầng từ chi tiết nhất đến toàn cục."""
    if quan_huyen and loai_bds:
        sub = train_ref[
            (train_ref["quan_huyen"] == quan_huyen)
            & (train_ref["loai_bds"] == loai_bds)
        ]
        if len(sub) >= 3:
            return sub
    if quan_huyen:
        sub = train_ref[train_ref["quan_huyen"] == quan_huyen]
        if len(sub) >= 3:
            return sub
    if loai_bds:
        sub = train_ref[train_ref["loai_bds"] == loai_bds]
        if len(sub) >= 3:
            return sub
    return train_ref


def _resolve_num_field(
    val, col_name, flag_name, ref_sub, train_ref, filled_notes, label
):
    """Trả về (giá trị số, cờ missing) và ghi nhận nếu tự điền."""
    if val is not None and float(val) > 0:
        return float(val), 0.0

    src = ref_sub[col_name].dropna()
    fallback = (
        float(src.median())
        if not src.empty
        else float(train_ref[col_name].median())
    )
    filled_notes.append(
        f"{label}: dùng trung vị ({format_vn_number(fallback, 1)})"
    )
    return fallback, 1.0


def build_feature_row(user_input, train_ref, target_columns):
    """Biến đổi thông số nhập (cho phép trống) thành vector 55 cột FS2."""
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
    if quan_huyen and loai_bds:
        pair_count = int(
            (
                (train_ref["quan_huyen"] == quan_huyen)
                & (train_ref["loai_bds"] == loai_bds)
            ).sum()
        )
        if pair_count == 0:
            pair_warning = (
                f"Tổ hợp {loai_bds} tại {quan_huyen} chưa xuất hiện "
                "trong tập huấn luyện; các thông số trống được suy "
                "từ mặt bằng chung."
            )
        elif pair_count < 3:
            pair_warning = (
                f"Tổ hợp {loai_bds} tại {quan_huyen} chỉ có "
                f"{pair_count} mẫu huấn luyện; kết quả mang tính "
                "tham khảo."
            )

    ref_sub = _pick_reference_subset(train_ref, quan_huyen, loai_bds)
    qh_sub = (
        train_ref[train_ref["quan_huyen"] == quan_huyen]
        if quan_huyen
        else ref_sub
    )
    if qh_sub.empty:
        qh_sub = ref_sub

    filled_notes = []
    row = {col: 0.0 for col in target_columns}

    # Bước 1: Diện tích (nếu bỏ trống thì lấy trung vị nhóm tham chiếu)
    area_in = user_input.get("dien_tich_m2")
    if area_in is not None and float(area_in) > 0:
        area_val = float(area_in)
    else:
        area_val = float(ref_sub["dien_tich_m2"].median())
        filled_notes.append(
            "Diện tích: dùng trung vị nhóm "
            f"({format_vn_number(area_val, 0)} m²)"
        )
    row["dien_tich_m2"] = area_val

    # Bước 2: Các biến cấu trúc tùy chọn kèm cờ _missing
    mt_val, mt_miss = _resolve_num_field(
        user_input.get("mat_tien_m"),
        "mat_tien_m",
        "mat_tien_m_missing",
        ref_sub,
        train_ref,
        filled_notes,
        "Mặt tiền",
    )
    dv_val, dv_miss = _resolve_num_field(
        user_input.get("duong_vao_m"),
        "duong_vao_m",
        "duong_vao_m_missing",
        ref_sub,
        train_ref,
        filled_notes,
        "Đường vào",
    )
    pn_val, pn_miss = _resolve_num_field(
        user_input.get("so_phong_ngu"),
        "so_phong_ngu",
        "so_phong_ngu_missing",
        ref_sub,
        train_ref,
        filled_notes,
        "Số phòng ngủ",
    )
    tg_val, tg_miss = _resolve_num_field(
        user_input.get("so_tang"),
        "so_tang",
        "so_tang_missing",
        ref_sub,
        train_ref,
        filled_notes,
        "Số tầng",
    )

    row["mat_tien_m"] = mt_val
    row["mat_tien_m_missing"] = mt_miss
    row["duong_vao_m"] = dv_val
    row["duong_vao_m_missing"] = dv_miss
    row["so_phong_ngu"] = pn_val
    row["so_phong_ngu_missing"] = pn_miss
    row["so_tang"] = tg_val
    row["so_tang_missing"] = tg_miss

    # Bước 3: Cờ vỉa hè, hẻm xe hơi và đặc trưng không gian nền theo quận
    for flag_col in ("co_via_he", "hem_xe_hoi"):
        opt = user_input.get(flag_col, "Không rõ")
        if opt == "Có":
            row[flag_col] = 1.0
        elif opt == "Không":
            row[flag_col] = 0.0
        else:
            row[flag_col] = float(round(ref_sub[flag_col].median()))

    row["loai_tin_ord"] = float(round(ref_sub["loai_tin_ord"].median()))
    for sp_col in SPATIAL_BG_COLS:
        row[sp_col] = float(qh_sub[sp_col].median())

    # Bước 4: Mã hóa One-Hot cho loại BĐS, pháp lý, nội thất, đường, quận
    bds_eff = loai_bds or str(ref_sub["loai_bds"].mode().iloc[0])
    if loai_bds is None:
        filled_notes.append(f"Loại BĐS: mặc định {bds_eff}")
    bds_col = f"loai_bds_{bds_eff}"
    if bds_col in row:
        row[bds_col] = 1.0

    phap_ly = user_input.get("phap_ly_nhom") or "Chưa rõ"
    pl_col = f"phap_ly_nhom_{phap_ly}"
    if pl_col in row:
        row[pl_col] = 1.0

    noi_that = user_input.get("noi_that_nhom") or "Chưa rõ"
    nt_col = f"noi_that_nhom_{noi_that}"
    if nt_col in row:
        row[nt_col] = 1.0

    road_tier = user_input.get("osm_road_tier")
    if not road_tier or road_tier.startswith("Không rõ"):
        road_tier = str(ref_sub["osm_road_tier"].mode().iloc[0])
        filled_notes.append(f"Loại đường: suy theo khu vực ({road_tier})")
    if road_tier != ROAD_REF_CATEGORY:
        road_col = f"osm_road_{road_tier}"
        if road_col in row:
            row[road_col] = 1.0

    if quan_huyen:
        qh_col = f"qh_{quan_huyen}"
        if qh_col in row:
            row[qh_col] = 1.0
    else:
        filled_notes.append(
            "Quận/Huyện: chưa chọn (dùng nền tham chiếu chung)"
        )

    # Bước 5: Áp dụng np.log1p cho 4 cột struct4 giống lúc train
    x_df = pd.DataFrame([row], columns=target_columns, dtype=float)
    for col in STRUCT4_LOG_COLS:
        x_df[col] = np.log1p(x_df[col].clip(lower=0.0))

    meta = {
        "area_m2": area_val,
        "quan_huyen": quan_huyen,
        "loai_bds": bds_eff,
        "filled_notes": filled_notes,
        "pair_count": pair_count,
        "pair_warning": pair_warning,
    }
    return x_df, meta


def _classify_verdict(diff_pct):
    """Phân loại trạng thái định giá theo ngưỡng +/- 15%."""
    if diff_pct > 30.0:
        return (
            "OVERPRICED MẠNH",
            "red",
            "Giá rao cao hơn định giá thị trường trên 30% — rủi ro "
            "mua hớ cao.",
        )
    if diff_pct > 15.0:
        return (
            "OVERPRICED",
            "orange",
            "Giá rao đang cao hơn định giá thị trường từ 15%–30% — "
            "cần thương lượng giảm.",
        )
    if diff_pct < -15.0:
        return (
            "UNDERPRICED / GIÁ HỜI",
            "blue",
            "Giá rao thấp hơn định giá thị trường > 15% — hấp dẫn, "
            "nên kiểm tra thêm pháp lý & hiện trạng.",
        )
    return (
        "HỢP LÝ (KHỚP THỊ TRƯỜNG)",
        "green",
        "Giá rao nằm trong vùng ±15% quanh mức ước lượng hợp lý của "
        "mô hình.",
    )


def evaluate_overprice(
    artifacts,
    user_input,
    asking_price_ty,
    df_market,
    selected_model=PRIMARY_MODEL_NAME,
):
    """Dự đoán giá hợp lý, đối chiếu giá rao và xuất kết luận Decision."""
    x_row, meta = build_feature_row(
        user_input, artifacts["train_ref"], artifacts["columns"]
    )
    models = artifacts["models"]
    metrics_df = artifacts["metrics"]

    preds = {}
    for m_name, model in models.items():
        pred_log = float(model.predict(x_row)[0])
        pred_ty = float(np.expm1(np.clip(pred_log, -20.0, 20.0)))
        m_row = metrics_df[metrics_df["model"] == m_name].iloc[0]
        rmse_log = float(m_row["test_rmse_log"])
        preds[m_name] = {
            "pred_log": pred_log,
            "pred_ty": pred_ty,
            "band_lo": float(np.expm1(np.clip(pred_log - rmse_log, -20, 20))),
            "band_hi": float(np.expm1(np.clip(pred_log + rmse_log, -20, 20))),
            "test_r2_log": float(m_row["test_r2_log"]),
            "cv_r2_log": float(m_row["cv_r2_log"]),
            "test_mae_raw": float(m_row["test_mae_raw"]),
            "group": str(m_row["group"]),
        }

    primary = preds[selected_model]
    fair_ty = primary["pred_ty"]
    asking_ty = float(asking_price_ty)
    diff_ty = asking_ty - fair_ty
    diff_pct = (diff_ty / max(fair_ty, 0.05)) * 100.0
    verdict, tone, verdict_desc = _classify_verdict(diff_pct)

    # Đối chiếu thực tế các căn tương đồng trên thị trường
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


def _build_overprice_decisions(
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
):
    """Sinh các khuyến nghị hành động cụ thể sau khi định giá."""
    sign_str = "+" if diff_ty >= 0 else ""
    items = [
        (
            f"<b>So với định giá {selected_model}:</b> Giá rao "
            f"<span class='num-orange'>{format_vn_number(asking_ty, 2)} "
            f"tỷ</span> chênh <span class='num-blue'>{sign_str}"
            f"{format_vn_number(diff_ty, 2)} tỷ ({sign_str}"
            f"{format_vn_number(diff_pct, 1)}%)</span> so với giá ước "
            f"lượng thị trường <b>{format_vn_number(fair_ty, 2)} tỷ</b>."
        ),
        (
            f"<b>Quy đổi đơn giá:</b> Căn nhà đang rao "
            f"<b>{format_vn_number(ask_unit, 1)} tr/m&sup2;</b> vs "
            f"mô hình ước lượng <b>{format_vn_number(fair_unit, 1)} "
            f"tr/m&sup2;</b> (trung vị phân khúc tham chiếu: "
            f"<b>{format_vn_number(peer_unit_med, 1)} tr/m&sup2;</b>; "
            f"xếp phân vị {format_vn_number(peer_pct_rank, 0)}%)."
        ),
    ]

    trad = preds.get("Poly2_Core_Ridge")
    if trad is not None:
        cv_r2_str = format_vn_number(trad["cv_r2_log"], 3)
        items.append(
            f"<b>Kiểm chứng chéo Truyền thống (Poly2_Core_Ridge):</b> "
            f"Ước lượng <b>{format_vn_number(trad['pred_ty'], 2)} tỷ</b> "
            f"(CV R&sup2; = {cv_r2_str}) giúp đối chiếu độ ổn định với "
            "mô hình hộp đen."
        )

    neg_lo = fair_ty * 0.95
    neg_hi = fair_ty * 1.05
    if diff_pct > 15.0:
        items.append(
            f"<b>Khuyến nghị tư vấn thương lượng:</b> Đề xuất khách "
            f"trả giá mục tiêu quanh vùng <span class='num-teal'>"
            f"{format_vn_number(neg_lo, 2)} &ndash; "
            f"{format_vn_number(neg_hi, 2)} tỷ</span> hoặc trao đổi "
            f"chủ nhà điều chỉnh; nếu vượt ngưỡng +15%, nên xoay "
            f"sang căn thay thế."
        )
    elif diff_pct < -15.0:
        items.append(
            "<b>Khuyến nghị tư vấn kiểm tra thực địa:</b> Giá rao "
            "thấp hơn mặt bằng dự báo &mdash; chuyên viên nên ưu "
            "tiên rà soát sổ đỏ, lộ giới, hẻm/ngập trước khi tư vấn "
            "khách đặt cọc."
        )
    else:
        items.append(
            f"<b>Khuyến nghị tư vấn chốt giao dịch:</b> Giá rao sát "
            f"mặt bằng thị trường; có thể tư vấn khách chốt quanh "
            f"<span class='num-teal'>{format_vn_number(neg_lo, 2)} "
            f"&ndash; {format_vn_number(neg_hi, 2)} tỷ</span>."
        )

    if len(meta["filled_notes"]) >= 3:
        items.append(
            f"<b>Lưu ý thu thập thông số:</b> Đang thiếu "
            f"<b>{len(meta['filled_notes'])} thông số</b> nên hệ "
            f"thống tự điền trung vị khu vực &mdash; chuyên viên nên "
            f"hỏi thêm chủ nhà về mặt tiền, đường vào, số tầng để "
            f"thẩm định sát hơn."
        )

    return items
