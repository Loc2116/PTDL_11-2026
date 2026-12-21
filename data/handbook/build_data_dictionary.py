"""Tự sinh từ điển dữ liệu CSV và Markdown từ dữ liệu thực tế."""

import json
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
HANDBOOK_DIR = Path(__file__).resolve().parent
RAW_PATH = REPO_ROOT / "data" / "raw" / "raw_listings.csv"
NI_PATH = REPO_ROOT / "data" / "processed" / "data_clean_notImpute.csv"
IMP_PATH = REPO_ROOT / "data" / "processed" / "data_clean_imputed.csv"
SPATIAL_PATH = (
    REPO_ROOT / "data" / "processed" / "clean_listings_spatial.csv"
)
REG_PATH = (
    REPO_ROOT
    / "04_modeling"
    / "kaggle_final"
    / "delivery"
    / "model_registry.json"
)

OUT_CSV = HANDBOOK_DIR / "clean_data_dictionary.csv"
OUT_FULL_CSV = HANDBOOK_DIR / "data_dictionary.csv"
OUT_MD = HANDBOOK_DIR / "data_dictionary.md"

RAW_DESC = {
    "Link": ("Định danh", "URL gốc tin rao trên batdongsan.com.vn"),
    "Mã tin": ("Định danh (ID)", "Mã định danh duy nhất của tin đăng"),
    "Tiêu đề": ("Văn bản", "Tiêu đề tin rao bán bất động sản"),
    "Địa chỉ": ("Văn bản", "Địa chỉ gốc dùng trích quận/phường"),
    "Khoảng giá": ("Chuỗi gốc", "Giá rao dạng chuỗi (tỷ/triệu/m²/Thỏa thuận)"),
    "Diện tích": ("Chuỗi gốc", "Diện tích đất dạng chuỗi kèm 'm²'"),
    "Mặt tiền": ("Chuỗi gốc", "Chiều rộng mặt tiền dạng chuỗi kèm 'm'"),
    "Đường vào": ("Chuỗi gốc", "Độ rộng đường/hẻm vào dạng chuỗi kèm 'm'"),
    "Số phòng ngủ": ("Chuỗi gốc", "Số phòng ngủ gốc dạng chuỗi"),
    "Số phòng tắm, vệ sinh": ("Chuỗi gốc", "Số phòng tắm/WC gốc dạng chuỗi"),
    "Số tầng": ("Chuỗi gốc", "Số tầng công trình gốc dạng chuỗi"),
    "Hướng nhà": ("Bỏ (>=79% trống)", "Hướng nhà gốc (bỏ do thiếu quá cao)"),
    "Hướng ban công": (
        "Bỏ (>=88% trống)",
        "Hướng ban công gốc (bỏ do thiếu quá cao)",
    ),
    "Pháp lý": ("Chuỗi gốc", "Mô tả pháp lý gốc (chưa gom nhóm)"),
    "Nội thất": ("Chuỗi gốc", "Mô tả nội thất gốc (chưa gom nhóm)"),
    "Ngày đăng": ("Thời gian gốc", "Ngày đăng dạng chuỗi dd/mm/YYYY"),
    "Ngày hết hạn": ("Thời gian gốc", "Ngày hết hạn dạng chuỗi dd/mm/YYYY"),
    "Loại tin": ("Chuỗi gốc", "Hạng tin (Thường / VIP Bạc / Vàng / KC)"),
    "Latitude": ("Tọa độ GPS", "Vĩ độ WGS84 của bất động sản"),
    "Longitude": ("Tọa độ GPS", "Kinh độ WGS84 của bất động sản"),
    "Mô tả": ("Văn bản", "Nội dung mô tả chi tiết tin đăng"),
}

CLEAN_DESC = {
    "Link": ("Định danh", "URL gốc trên batdongsan.com.vn (trích loai_bds)"),
    "Mã tin": ("Định danh (ID)", "Mã tin duy nhất sau lọc lỗi & trùng"),
    "Tiêu đề": ("Văn bản", "Tiêu đề tin rao (dùng regex khôi phục)"),
    "Địa chỉ": ("Văn bản", "Địa chỉ gốc đối chiếu quận/phường"),
    "Khoảng giá": ("Gốc (thay thế)", "Chuỗi giá gốc; đã đổi sang gia_ty"),
    "Diện tích": ("Gốc (thay thế)", "Chuỗi DT gốc; tách sang dien_tich_m2"),
    "Mặt tiền": ("Gốc (thay thế)", "Chuỗi mặt tiền gốc; tách sang mat_tien_m"),
    "Đường vào": (
        "Gốc (thay thế)",
        "Chuỗi đường vào gốc; tách sang duong_vao_m",
    ),
    "Số phòng ngủ": ("Gốc (thay thế)", "Chuỗi PN gốc; tách sang so_phong_ngu"),
    "Số phòng tắm, vệ sinh": (
        "Gốc (thay thế)",
        "Chuỗi WC gốc; tách sang so_wc",
    ),
    "Số tầng": ("Gốc (thay thế)", "Chuỗi số tầng gốc; tách sang so_tang"),
    "Pháp lý": ("Gốc (thay thế)", "Chuỗi pháp lý gốc; gom sang phap_ly_nhom"),
    "Nội thất": (
        "Gốc (thay thế)",
        "Chuỗi nội thất gốc; gom sang noi_that_nhom",
    ),
    "Ngày đăng": ("Gốc (thay thế)", "Ngày đăng gốc; chuẩn sang ngay_dang"),
    "Ngày hết hạn": (
        "Gốc (thay thế)",
        "Ngày hết hạn gốc; chuẩn sang ngay_het_han",
    ),
    "Loại tin": (
        "Gốc (thay thế)",
        "Cấp độ tin gốc (NFD); chuẩn NFC -> loai_tin_ord",
    ),
    "Latitude": (
        "Tọa độ GPS",
        "Vĩ độ tại TP.HCM (EDA: giữ nguyên; ML: loại 21 dòng lệch tọa độ)",
    ),
    "Longitude": (
        "Tọa độ GPS",
        "Kinh độ tại TP.HCM (EDA: giữ nguyên; ML: loại 21 dòng lệch tọa độ)",
    ),
    "Mô tả": ("Văn bản", "Nội dung mô tả (dùng regex & đặc trưng FS4)"),
    "dien_tich_m2": ("EDA & Model", "Diện tích đất số thực (m²)"),
    "gia_ty": ("Mục tiêu (Target)", "Giá rao bán quy đổi tỷ VNĐ"),
    "quan_huyen": (
        "EDA & Model",
        "24 quận/huyện TP.HCM (tách riêng Q.2, Q.9, Thủ Đức)",
    ),
    "mat_tien_m": (
        "EDA & Model",
        "Mặt tiền (m): khôi phục regex; bản imputed điền IterativeImputer",
    ),
    "duong_vao_m": (
        "EDA & Model",
        "Đường vào (m): khôi phục regex; bản imputed điền IterativeImputer",
    ),
    "so_phong_ngu": (
        "EDA & Model",
        "Số phòng ngủ: khôi phục regex; bản imputed điền IterativeImputer",
    ),
    "so_wc": (
        "EDA & Model",
        "Số WC: khôi phục regex; bản imputed điền IterativeImputer",
    ),
    "so_tang": (
        "EDA & Model",
        "Số tầng: khôi phục regex; bản imputed điền IterativeImputer",
    ),
    "loai_bds": ("EDA & OHE", "4 loại hình BĐS trích từ Link"),
    "phap_ly_nhom": (
        "EDA & OHE",
        "5 nhóm pháp lý (giữ 'Chưa rõ' theo MNAR)",
    ),
    "noi_that_nhom": (
        "EDA & OHE",
        "4 nhóm nội thất (giữ 'Chưa rõ' theo MNAR)",
    ),
    "ngay_dang": ("Thời gian", "Ngày đăng chuẩn hóa YYYY-MM-DD"),
    "ngay_het_han": ("Thời gian", "Ngày hết hạn chuẩn hóa YYYY-MM-DD"),
    "mat_tien_m_missing": ("Cờ thiếu", "1 nếu Mặt tiền gốc bị khuyết"),
    "duong_vao_m_missing": ("Cờ thiếu", "1 nếu Đường vào gốc bị khuyết"),
    "so_phong_ngu_missing": ("Cờ thiếu", "1 nếu Số PN gốc bị khuyết"),
    "so_wc_missing": ("Cờ thiếu", "1 nếu Số WC gốc bị khuyết"),
    "so_tang_missing": ("Cờ thiếu", "1 nếu Số tầng gốc bị khuyết"),
    "phap_ly_missing": ("Cờ thiếu", "1 nếu Pháp lý gốc bị khuyết"),
    "noi_that_missing": ("Cờ thiếu", "1 nếu Nội thất gốc bị khuyết"),
    "is_na_duong_vao": (
        "Cờ thiếu sau regex",
        "1 nếu Đường vào vẫn khuyết trước khi chạy IterativeImputer",
    ),
    "is_na_so_phong_ngu": (
        "Cờ thiếu sau regex",
        "1 nếu Số PN vẫn khuyết trước khi chạy IterativeImputer",
    ),
    "loai_tin_chuan": ("Trung gian", "Loại tin chuẩn hóa Unicode NFC"),
    "loai_tin_ord": (
        "Model (Ordinal)",
        "0: Thường, 1: VIP Bạc, 2: VIP Vàng, 3: VIP Kim Cương",
    ),
}

SPATIAL_DESC = {
    "co_via_he": "Cờ văn bản: 1 nếu Tiêu đề/Mô tả nhắc tới vỉa hè",
    "hem_xe_hoi": "Cờ văn bản: 1 nếu nhắc hẻm xe hơi / HXH / ô tô / xe tải",
    "mat_tien_source": "Nguồn giá trị mặt tiền (original / regex / median)",
    "duong_vao_source": "Nguồn giá trị đường vào (original / regex / median)",
    "dist_cbd_km": "Khoảng cách Haversine tới Chợ Bến Thành (km)",
    "log_dist_cbd": "log1p(dist_cbd_km) giảm lệch và đa cộng tuyến",
    "dist_cbd_road_km": "Khoảng cách đường bộ OSRM tới Chợ Bến Thành (km)",
    "duration_cbd_min": "Thời gian lái xe OSRM tới Chợ Bến Thành (phút)",
    "dist_metro_km": "Khoảng cách tới ga Metro số 1 gần nhất (km)",
    "near_metro_2km": "Cờ 1 nếu nằm trong bán kính 2 km quanh ga Metro số 1",
    "metro_proximity_2km": "Độ gần ga Metro: max(0, 2.0 - dist_metro_km)",
    "dist_bus_m": "Khoảng cách tới trạm xe buýt OSM gần nhất (m)",
    "bus_stops_500m": "Số trạm xe buýt OSM trong bán kính 500 m",
    "dist_heritage_km": "Khoảng cách tới di tích/bảo tàng OSM gần nhất (km)",
    "heritage_count_1km": "Số di tích/bảo tàng OSM trong bán kính 1 km",
    "dist_chronic_flood_m": "Khoảng cách tới điểm ngập lặp >= 2 lần (m)",
    "flood_score_1km": "Điểm trọng số ngập trong bán kính 1 km",
    "dist_water_m": "Khoảng cách tới sông/kênh gần nhất DataSuds (m)",
    "elevation_m": "Cao độ DEM Open-Meteo (m so với mực nước biển)",
    "dist_major_road_m": "Khoảng cách tới trục đường lớn OSM gần nhất (m)",
    "osm_road_tier": "Phân bậc đường OSM gần nhất (trong 100 m)",
}

FS4_TEXT_DESC = {
    "has_basement": "Cờ văn bản: nhà có tầng hầm",
    "is_corner_2mt": "Cờ văn bản: lô góc / 2 mặt tiền",
    "so_ham": "Số lượng tầng hầm trích xuất từ văn bản",
    "has_elevator": "Cờ văn bản: có thang máy",
    "has_compound_luxury": "Cờ văn bản: khu compound / biệt lập cao cấp",
    "has_building_kw": "Cờ văn bản: tòa nhà / building / căn hộ dịch vụ",
    "has_partial_thocu": "Cờ văn bản: đất thổ cư một phần",
    "log_hdt_trieu_thang": "log1p giá trị hợp đồng thuê (triệu VNĐ/tháng)",
    "has_hdt": "Cờ văn bản: có sẵn hợp đồng thuê / dòng tiền",
}

FS4_OOF_DESC = {
    "oof_dcl_te_log_pm2": "Target encoding đơn giá log theo cụm KMeans quận",
    "oof_dcl_tier": "Hạng phân khúc của cụm KMeans nội quận",
    "oof_dist_wealth_cluster_km": "Khoảng cách tới cụm KMeans giá cao (km)",
    "oof_subdist_te_log_pm2": "Target encoding đơn giá log theo tiểu khu",
    "oof_ward_te_log_pm2": "Target encoding đơn giá log theo phường/xã",
    "oof_knn5_log_pm2": "Đơn giá log trung bình 5 láng giềng gần nhất",
    "oof_knn15_log_pm2": "Đơn giá log trung bình 15 láng giềng gần nhất",
    "oof_knn5_log1p_price": "Tổng giá log trung bình 5 láng giềng gần nhất",
    "oof_knn5_same_type_log_pm2": "Đơn giá log 5 láng giềng cùng loại BĐS",
    "oof_knn1_dist_km": "Khoảng cách tới láng giềng gần nhất (km)",
}


def format_range(series):
    """Tạo chuỗi mô tả phạm vi giá trị gọn cho từng cột."""
    s = series.dropna()
    if s.empty:
        return "Toàn bộ khuyết"
    if pd.api.types.is_numeric_dtype(series):
        lo, hi = s.min(), s.max()
        if pd.api.types.is_integer_dtype(series):
            return f"{int(lo)} – {int(hi)}"
        return f"{lo:.4g} – {hi:.4g}"
    nuniq = s.nunique()
    if nuniq <= 6:
        vals = sorted(str(v) for v in s.unique())
        return ", ".join(vals)
    return f"{nuniq} giá trị phân biệt"


def clean_meta(col):
    """Trả về vai trò và giải thích cho từng cột sạch/OHE."""
    if col in CLEAN_DESC:
        return CLEAN_DESC[col]
    for prefix, label in (
        ("loai_bds_", "loai_bds"),
        ("phap_ly_nhom_", "phap_ly_nhom"),
        ("noi_that_nhom_", "noi_that_nhom"),
    ):
        if col.startswith(prefix):
            val = col[len(prefix):]
            return ("Model (One-Hot)", f"1 nếu {label} = '{val}', ngược lại 0")
    return ("Khác", col)


def md_table(headers, rows):
    """Dựng bảng Markdown chuẩn căn cột."""
    sep = [":---" for _ in headers]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in rows:
        safe = [str(c).replace("|", "\\|") for c in row]
        lines.append("| " + " | ".join(safe) + " |")
    return "\n".join(lines)


def build_all():
    """Đọc toàn bộ tầng dữ liệu và xuất CSV + Markdown dictionary."""
    df_raw = pd.read_csv(RAW_PATH, encoding="utf-8-sig")
    df_ni = pd.read_csv(NI_PATH, encoding="utf-8-sig")
    df_imp = pd.read_csv(IMP_PATH, encoding="utf-8-sig")
    df_sp = pd.read_csv(SPATIAL_PATH, encoding="utf-8-sig")
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))

    # 1. Xuất clean_data_dictionary.csv (56 cột notImpute + imputed)
    all_clean_cols = list(df_ni.columns) + [
        c for c in df_imp.columns if c not in df_ni.columns
    ]
    csv_rows = []
    for idx, col in enumerate(all_clean_cols, 1):
        in_ni = col in df_ni.columns
        in_imp = col in df_imp.columns
        src = df_ni[col] if in_ni else df_imp[col]
        role, desc = clean_meta(col)
        applied = (
            "notImpute & imputed"
            if (in_ni and in_imp)
            else ("Chỉ notImpute" if in_ni else "Chỉ imputed")
        )
        csv_rows.append({
            "STT": idx,
            "Tên cột": col,
            "Kiểu dữ liệu": str(src.dtype),
            "Phạm vi": format_range(src),
            "Missing_notImpute": int(df_ni[col].isna().sum()) if in_ni else "",
            "Missing_imputed": int(df_imp[col].isna().sum()) if in_imp else "",
            "Tệp áp dụng": applied,
            "Vai trò": role,
            "Giải thích": desc,
        })
    pd.DataFrame(csv_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # 2. Dựng data_dictionary.md duy nhất
    summary_rows = [
        [
            "`data/raw/raw_listings.csv`",
            f"{df_raw.shape[0]:,} × {df_raw.shape[1]}",
            "—",
            "Dữ liệu thô thu thập từ batdongsan.com.vn",
        ],
        [
            "`data/processed/data_clean_notImpute.csv`",
            f"{df_ni.shape[0]:,} × {df_ni.shape[1]}",
            f"{df_ni['quan_huyen'].nunique()} quận/huyện",
            "Bản sạch EDA & Dashboard Tab 1–2 (chưa điền ML)",
        ],
        [
            "`data/processed/data_clean_imputed.csv`",
            f"{df_imp.shape[0]:,} × {df_imp.shape[1]}",
            f"{df_imp['quan_huyen'].nunique()} quận/huyện",
            "Bản sạch sau IterativeImputer (+2 cờ is_na_*)",
        ],
        [
            "`data/processed/clean_listings_spatial.csv`",
            f"{df_sp.shape[0]:,} × {df_sp.shape[1]}",
            f"{df_sp['quan_huyen'].nunique()} quận/huyện",
            "Lớp đặc trưng GIS nguồn ngoài (bản v1 lịch sử)",
        ],
        [
            "`04_modeling/kaggle_final/delivery/`",
            f"{reg['n_refit']:,} mẫu refit",
            "24 quận (OHE `qh_*`)",
            "5 mô hình chốt (FS1=1, FS3=67, FS4=86 đặc trưng)",
        ],
    ]

    raw_rows = [
        [
            i,
            f"`{col}`",
            str(df_raw[col].dtype),
            int(df_raw[col].isna().sum()),
            format_range(df_raw[col]),
            RAW_DESC.get(col, ("—", col))[0],
            RAW_DESC.get(col, ("—", col))[1],
        ]
        for i, col in enumerate(df_raw.columns, 1)
    ]

    clean_md_rows = [
        [
            r["STT"],
            f"`{r['Tên cột']}`",
            r["Kiểu dữ liệu"],
            r["Missing_notImpute"] if r["Missing_notImpute"] != "" else "—",
            r["Missing_imputed"] if r["Missing_imputed"] != "" else "—",
            r["Tệp áp dụng"],
            r["Giải thích"],
        ]
        for r in csv_rows
    ]

    sp_extra = [c for c in df_sp.columns if c not in df_ni.columns]
    sp_rows = [
        [
            i,
            f"`{col}`",
            str(df_sp[col].dtype),
            format_range(df_sp[col]),
            SPATIAL_DESC.get(col, col),
        ]
        for i, col in enumerate(sp_extra, 1)
    ]

    fs4_cols = reg["models"]["LGBM_Tweedie"]["columns"]
    fs3_cols = reg["models"]["Poly"]["columns"]
    qh_cols = [c for c in fs4_cols if c.startswith("qh_")]
    fs4_new = [
        c for c in fs4_cols if c not in fs3_cols
    ]
    fs4_rows = []
    for i, col in enumerate(fs4_new, 1):
        desc = FS4_TEXT_DESC.get(col) or FS4_OOF_DESC.get(col) or col
        grp = "Văn bản siêu sang" if col in FS4_TEXT_DESC else "OOF Spatial"
        fs4_rows.append([i, f"`{col}`", grp, desc])

    parts = [
        "# Từ Điển Dữ Liệu Tổng Hợp — PTDL_11-2026 (Tự Sinh)",
        "",
        "> Tệp này được sinh tự động bởi `data/handbook/"
        "build_data_dictionary.py` trực tiếp từ các tệp CSV và "
        "`model_registry.json` hiện hành. Không chỉnh sửa tay.",
        "",
        "## 1. Tổng quan các tầng dữ liệu",
        "",
        md_table(
            ["Tệp / Gói dữ liệu", "Kích thước", "Phạm vi quận", "Vai trò"],
            summary_rows,
        ),
        "",
        "## 2. Tầng dữ liệu thô (`raw_listings.csv`, 21 cột)",
        "",
        md_table(
            [
                "STT",
                "Tên cột",
                "Kiểu",
                "Missing",
                "Phạm vi",
                "Vai trò",
                "Mô tả",
            ],
            raw_rows,
        ),
        "",
        "## 3. Tầng dữ liệu sạch EDA & IterativeImputer (56 cột)",
        "",
        "Đồng bộ 1-1 với [clean_data_dictionary.csv]"
        "(./clean_data_dictionary.csv). Cột `quan_huyen` đã tách đủ "
        "**24 quận/huyện** (`Quận 2`, `Quận 9`, `Quận Thủ Đức` riêng biệt).",
        "",
        md_table(
            [
                "STT",
                "Tên cột",
                "Kiểu",
                "Miss (notImp)",
                "Miss (imp)",
                "Tệp áp dụng",
                "Giải thích",
            ],
            clean_md_rows,
        ),
        "",
        "## 4. Đặc trưng không gian nguồn ngoài "
        f"(`clean_listings_spatial.csv`, {len(sp_extra)} cột bổ sung)",
        "",
        md_table(["STT", "Tên cột", "Kiểu", "Phạm vi", "Giải thích"], sp_rows),
        "",
        "## 5. Đặc trưng mô hình chốt `kaggle_final` (`FS1`, `FS3`, `FS4`)",
        "",
        f"- **`FS1` (`Simple`):** `1` biến (`dien_tich_m2`).",
        f"- **`FS3` (`Poly`):** `{len(fs3_cols)}` biến "
        f"(gồm `{len(qh_cols)}` biến One-Hot `qh_*` trên 24 quận, nhóm tham "
        "chiếu `Huyện Bình Chánh`).",
        f"- **`FS4` (`LGBM_Tweedie`, `XGB`, `OLS`):** `{len(fs4_cols)}` biến "
        f"(`FS3` + `{len(fs4_new)}` biến văn bản siêu sang & "
        "`SpatialWardEncoder` OOF dưới đây).",
        "",
        md_table(["STT", "Tên cột", "Nhóm", "Giải thích"], fs4_rows),
        "",
    ]
    OUT_MD.write_text("\n".join(parts), encoding="utf-8")

    # 3. Xuất data_dictionary.csv tổng hợp mọi tầng dữ liệu
    full_rows = []
    for i, col in enumerate(df_raw.columns, 1):
        role, desc = RAW_DESC.get(col, ("—", col))
        full_rows.append({
            "Tầng dữ liệu": "1_raw", "STT": i, "Tên cột": col,
            "Kiểu dữ liệu": str(df_raw[col].dtype),
            "Phạm vi": format_range(df_raw[col]),
            "Số khuyết": int(df_raw[col].isna().sum()),
            "Vai trò": role, "Giải thích": desc,
        })
    for r in csv_rows:
        miss = r["Missing_notImpute"]
        full_rows.append({
            "Tầng dữ liệu": f"2_clean ({r['Tệp áp dụng']})",
            "STT": r["STT"], "Tên cột": r["Tên cột"],
            "Kiểu dữ liệu": r["Kiểu dữ liệu"], "Phạm vi": r["Phạm vi"],
            "Số khuyết": miss if miss != "" else r["Missing_imputed"],
            "Vai trò": r["Vai trò"], "Giải thích": r["Giải thích"],
        })
    for i, col in enumerate(sp_extra, 1):
        full_rows.append({
            "Tầng dữ liệu": "3_spatial_v1", "STT": i, "Tên cột": col,
            "Kiểu dữ liệu": str(df_sp[col].dtype),
            "Phạm vi": format_range(df_sp[col]),
            "Số khuyết": int(df_sp[col].isna().sum()),
            "Vai trò": "GIS nguồn ngoài",
            "Giải thích": SPATIAL_DESC.get(col, col),
        })
    for i, col in enumerate(fs4_new, 1):
        grp = "Văn bản siêu sang" if col in FS4_TEXT_DESC else "OOF Spatial"
        full_rows.append({
            "Tầng dữ liệu": "4_kaggle_final_FS4", "STT": i, "Tên cột": col,
            "Kiểu dữ liệu": "float/int (pipeline)", "Phạm vi": "Tính theo fold",
            "Số khuyết": "", "Vai trò": grp,
            "Giải thích": FS4_TEXT_DESC.get(col) or FS4_OOF_DESC.get(col, col),
        })
    pd.DataFrame(full_rows).to_csv(
        OUT_FULL_CSV, index=False, encoding="utf-8-sig"
    )
    print(f"Generated {OUT_CSV} ({len(csv_rows)} rows)")
    print(f"Generated {OUT_FULL_CSV} ({len(full_rows)} rows)")
    print(f"Generated {OUT_MD} ({len(parts)} lines)")


if __name__ == "__main__":
    build_all()
