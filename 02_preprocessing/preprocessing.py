"""Pipeline tiền xử lý dữ liệu thô phục vụ EDA (chưa điền khuyết ML)."""

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from text_recovery import (  # noqa: F401
    PAT_DV_RULES,
    PAT_MT_DIM,
    PAT_MT_KW,
    PAT_MT_RONG,
    PAT_PN_RULES,
    PAT_TANG_RULES,
    PAT_TRAP_DV,
    PAT_TRAP_MT,
    PAT_WC_RULES,
    _parse_decimal_vn,
    _trich_xuat_dem_text,
    khoi_phuc_missing_tu_van_ban,
    trich_xuat_duong_vao_text,
    trich_xuat_mat_tien_text,
    trich_xuat_so_pn_text,
    trich_xuat_so_tang_text,
    trich_xuat_so_wc_text,
)

# Ánh xạ phường thuộc TP. Thủ Đức (cũ & mới) về 3 quận: Q2, Q9, Thủ Đức
PHUONG_THU_DUC_TO_QUAN = {
    "Phường Thảo Điền": "Quận 2",
    "Phường Thạnh Mỹ Lợi": "Quận 2",
    "Phường An Khánh": "Quận 2",
    "Phường An Phú": "Quận 2",
    "Phường An Lợi Đông": "Quận 2",
    "Phường Thủ Thiêm": "Quận 2",
    "Phường Bình An": "Quận 2",
    "Phường Bình Khánh": "Quận 2",
    "Phường Bình Trưng": "Quận 2",
    "Phường Bình Trưng Đông": "Quận 2",
    "Phường Bình Trưng Tây": "Quận 2",
    "Phường Cát Lái": "Quận 2",
    "Phường Phú Hữu": "Quận 9",
    "Phường Long Trường": "Quận 9",
    "Phường Long Bình": "Quận 9",
    "Phường Long Phước": "Quận 9",
    "Phường Long Thạnh Mỹ": "Quận 9",
    "Phường Trường Thạnh": "Quận 9",
    "Phường Hiệp Phú": "Quận 9",
    "Phường Tân Phú": "Quận 9",
    "Phường Phước Bình": "Quận 9",
    "Phường Phước Long": "Quận 9",
    "Phường Phước Long A": "Quận 9",
    "Phường Phước Long B": "Quận 9",
    "Phường Tăng Nhơn Phú": "Quận 9",
    "Phường Tăng Nhơn Phú A": "Quận 9",
    "Phường Tăng Nhơn Phú B": "Quận 9",
    "Phường Hiệp Bình": "Quận Thủ Đức",
    "Phường Hiệp Bình Phước": "Quận Thủ Đức",
    "Phường Hiệp Bình Chánh": "Quận Thủ Đức",
    "Phường Linh Trung": "Quận Thủ Đức",
    "Phường Linh Tây": "Quận Thủ Đức",
    "Phường Linh Chiểu": "Quận Thủ Đức",
    "Phường Linh Đông": "Quận Thủ Đức",
    "Phường Linh Xuân": "Quận Thủ Đức",
    "Phường Bình Thọ": "Quận Thủ Đức",
    "Phường Trường Thọ": "Quận Thủ Đức",
    "Phường Tam Bình": "Quận Thủ Đức",
    "Phường Tam Phú": "Quận Thủ Đức",
    "Phường Bình Chiểu": "Quận Thủ Đức",
}

# Ánh xạ phường/xã mới (sau 07/2025) về 24 quận/huyện TP.HCM
PHUONG_XA_TO_QUAN = {
    "Phường Bình Trưng": "Quận 2",
    "Phường Cát Lái": "Quận 2",
    "Phường An Khánh": "Quận 2",
    "Phường Long Bình": "Quận 9",
    "Phường Long Trường": "Quận 9",
    "Phường Phước Long": "Quận 9",
    "Phường Long Phước": "Quận 9",
    "Phường Tăng Nhơn Phú": "Quận 9",
    "Phường Hiệp Bình": "Quận Thủ Đức",
    "Phường Tam Bình": "Quận Thủ Đức",
    "Xã Nhà Bè": "Huyện Nhà Bè",
    "Phường Tân Mỹ": "Quận 7",
    "Phường Phú Thuận": "Quận 7",
    "Phường Tân Hưng": "Quận 7",
    "Phường Tân Hưng Thuận": "Quận 12",
    "Phường Tân Thuận": "Quận 7",
    "Phường Gò Vấp": "Quận Gò Vấp",
    "Phường An Nhơn": "Quận Gò Vấp",
    "Phường Hạnh Thông": "Quận Gò Vấp",
    "Phường Tân Sơn Nhì": "Quận Tân Phú",
    "Xã Bình Hưng": "Huyện Bình Chánh",
    "Xã Tân Vĩnh Lộc": "Huyện Bình Chánh",
    "Phường Sài Gòn": "Quận 1",
    "Phường An Lạc": "Quận Bình Tân",
    "Phường Xóm Chiếu": "Quận 4",
    "Phường Thới An": "Quận 12",
    "Phường Đông Hưng Thuận": "Quận 12",
    "Phường Hòa Hưng": "Quận 10",
    "Phường Thạnh Mỹ Tây": "Quận Bình Thạnh",
}


def tach_so_tu_chuoi(val):
    """Tách số thực từ chuỗi có đơn vị (VN: '.' nghìn, ',' thập)."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().replace(".", "").replace(",", ".")
    match = re.search(r"[\d.]+", s)
    return float(match.group()) if match else np.nan


def chuan_hoa_gia_ty(row):
    """Chuẩn hóa Khoảng giá về tỷ VNĐ; 'Thỏa thuận' trả về np.nan."""
    val = row["Khoảng giá"]
    if pd.isna(val):
        return np.nan

    s = str(val).strip().lower()
    if "thỏa thuận" in s:
        return np.nan

    num = tach_so_tu_chuoi(s)
    if pd.isna(num):
        return np.nan

    if "triệu/m" in s:
        dien_tich = row["dien_tich_m2"]
        if pd.isna(dien_tich):
            return np.nan
        return (num * dien_tich) / 1000.0
    if "triệu" in s:
        return num / 1000.0
    if "tỷ" in s:
        return num
    return np.nan


def trich_xuat_quan_huyen(dia_chi):
    """Trích xuất và chuẩn hóa Quận/Huyện về 24 đơn vị hành chính."""
    if pd.isna(dia_chi):
        return np.nan
    parts = [p.strip() for p in str(dia_chi).split(",") if p.strip()]
    if len(parts) < 2:
        return np.nan

    khu_vuc = parts[-2]
    if khu_vuc == "Thành phố Thủ Đức" and len(parts) >= 3:
        return PHUONG_THU_DUC_TO_QUAN.get(parts[-3], khu_vuc)
    return PHUONG_XA_TO_QUAN.get(khu_vuc, khu_vuc)


def chuan_hoa_quan_huyen(khu_vuc):
    """Chuẩn hóa tên phường/xã về 24 quận/huyện TP.HCM."""
    if pd.isna(khu_vuc):
        return np.nan
    return PHUONG_XA_TO_QUAN.get(str(khu_vuc).strip(), str(khu_vuc).strip())


def trich_xuat_loai_bds(link):
    """Trích xuất loại hình bất động sản từ URL Link."""
    if pd.isna(link):
        return "Khác"
    s = str(link).lower()
    if "ban-nha-biet-thu-lien-ke" in s:
        return "Biệt thự liền kề"
    if "ban-nha-mat-pho" in s:
        return "Nhà mặt phố"
    if "ban-shophouse" in s:
        return "Shophouse"
    if "ban-nha-rieng" in s:
        return "Nhà riêng"
    return "Khác"


def chuan_hoa_chuoi_nfc(val):
    """Chuẩn hóa chuỗi về Unicode NFC và bỏ khoảng trắng thừa."""
    return unicodedata.normalize("NFC", str(val).strip())


def gom_nhom_phap_ly(val):
    """Chuẩn hóa các biến thể của cột Pháp lý về 5 nhóm chính."""
    if pd.isna(val):
        return "Chưa rõ"
    s = chuan_hoa_chuoi_nfc(val).lower()
    if "chờ sổ" in s:
        return "Đang chờ sổ"
    if "vi bằng" in s and "sổ" not in s:
        return "Khác"
    if any(
        k in s
        for k in ["sổ", "so hong", "so do", "hoàn công", "chính chủ", "shr"]
    ):
        return "Sổ đỏ/Sổ hồng"
    if any(k in s for k in ["hợp đồng", "hđmb", "hdmb", "mua bán"]):
        return "Hợp đồng mua bán"
    return "Khác"


def gom_nhom_noi_that(val):
    """Chuẩn hóa các biến thể của cột Nội thất về 4 nhóm."""
    if pd.isna(val):
        return "Chưa rõ"
    s = chuan_hoa_chuoi_nfc(val).lower()
    if not s or s.isdigit():
        return "Chưa rõ"
    if any(
        k in s
        for k in ["không", "thô", "trống", "nhà trống", "nguyên bản"]
    ):
        return "Không nội thất/Thô"
    if any(
        k in s
        for k in [
            "đầy đủ", "full", "cao cấp", "đẹp", "hoàn thiện",
            "dọn vào", "sang trọng", "xịn", "tiện nghi",
            "tivi", "tủ lạnh", "máy lạnh",
        ]
    ):
        return "Đầy đủ"
    return "Cơ bản"


def tien_xu_ly_buoc_1(df_raw):
    """Bước 1: Xóa lỗi crawl, trùng Mã tin, bỏ hướng, chuẩn giá/quận."""
    df = df_raw.copy()
    df.dropna(axis="index", subset=["Mã tin"], inplace=True)
    df.drop_duplicates(subset=["Mã tin"], keep="first", inplace=True)

    col_drop = [c for c in ["Hướng nhà", "Hướng ban công"] if c in df.columns]
    df.drop(columns=col_drop, inplace=True)

    df["dien_tich_m2"] = df["Diện tích"].apply(tach_so_tu_chuoi)
    df["gia_ty"] = df.apply(chuan_hoa_gia_ty, axis="columns")
    df["quan_huyen"] = df["Địa chỉ"].apply(trich_xuat_quan_huyen)
    df.reset_index(drop=True, inplace=True)
    return df


def tien_xu_ly_buoc_2(df_step1):
    """Bước 2: Tách số, nhóm chữ, sửa tọa độ lỗi và lọc giá hợp lệ."""
    df = df_step1.copy()
    df.dropna(axis="index", subset=["gia_ty"], inplace=True)

    df["mat_tien_m"] = df["Mặt tiền"].apply(tach_so_tu_chuoi)
    df["duong_vao_m"] = df["Đường vào"].apply(tach_so_tu_chuoi)
    df["so_phong_ngu"] = df["Số phòng ngủ"].apply(tach_so_tu_chuoi)
    df["so_wc"] = df["Số phòng tắm, vệ sinh"].apply(tach_so_tu_chuoi)
    df["so_tang"] = df["Số tầng"].apply(tach_so_tu_chuoi)

    df["loai_bds"] = df["Link"].apply(trich_xuat_loai_bds)
    df["phap_ly_nhom"] = df["Pháp lý"].apply(gom_nhom_phap_ly)
    df["noi_that_nhom"] = df["Nội thất"].apply(gom_nhom_noi_that)

    df["Mã tin"] = df["Mã tin"].astype("int64")
    df["ngay_dang"] = pd.to_datetime(
        df["Ngày đăng"], format="%d/%m/%Y", errors="coerce"
    )
    df["ngay_het_han"] = pd.to_datetime(
        df["Ngày hết hạn"], format="%d/%m/%Y", errors="coerce"
    )

    # Sửa tọa độ ngoài TP.HCM (Latitude > 12) bằng trung vị theo quận
    mask_hn = df["Latitude"] > 12
    df.loc[mask_hn, ["Latitude", "Longitude"]] = np.nan
    for coord in ("Latitude", "Longitude"):
        med = df.groupby("quan_huyen")[coord].transform("median")
        df[coord] = df[coord].fillna(med)

    df.reset_index(drop=True, inplace=True)
    return df


def tao_co_missing_va_encode(df_step2):
    """Bước 3: Tạo cờ missing gốc, khôi phục text và Encode."""
    df = df_step2.copy()

    cot_so_thieu = [
        "mat_tien_m", "duong_vao_m", "so_phong_ngu", "so_wc", "so_tang"
    ]
    for col in cot_so_thieu:
        df[f"{col}_missing"] = df[col].isna().astype(int)
    df["phap_ly_missing"] = df["Pháp lý"].isna().astype(int)
    df["noi_that_missing"] = (
        df["Nội thất"].isna() | (df["noi_that_nhom"] == "Chưa rõ")
    ).astype(int)

    df = khoi_phuc_missing_tu_van_ban(df)

    df["loai_tin_chuan"] = df["Loại tin"].apply(
        lambda x: chuan_hoa_chuoi_nfc(x) if pd.notna(x) else "Tin thường"
    )
    ord_loai_tin = [
        ["Tin thường", "Tin VIP Bạc", "Tin VIP Vàng", "Tin VIP Kim Cương"]
    ]
    ord_enc = OrdinalEncoder(categories=ord_loai_tin)
    df["loai_tin_ord"] = ord_enc.fit_transform(
        df[["loai_tin_chuan"]]
    ).astype(int)

    cot_ohe = ["loai_bds", "phap_ly_nhom", "noi_that_nhom"]
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ct = ColumnTransformer(
        transformers=[("ohe", ohe, cot_ohe)], remainder="drop"
    )
    x_one_hot = ct.fit_transform(df[cot_ohe])
    feat_names = ct.named_transformers_["ohe"].get_feature_names_out(cot_ohe)
    df_one_hot = pd.DataFrame(x_one_hot, columns=feat_names, index=df.index)
    return pd.concat([df, df_one_hot], axis=1)


def run_eda_clean_pipeline(raw_path=None, out_path=None):
    """Chạy tiền xử lý EDA từ raw và xuất bản sạch chưa điền khuyết."""
    repo_root = Path(__file__).resolve().parents[1]
    if raw_path is None:
        raw_path = repo_root / "data" / "raw" / "raw_listings.csv"
    if out_path is None:
        out_path = (
            repo_root / "data" / "processed" / "data_clean_notImpute.csv"
        )

    df_raw = pd.read_csv(raw_path, encoding="utf-8-sig")
    df_step1 = tien_xu_ly_buoc_1(df_raw)
    df_step2 = tien_xu_ly_buoc_2(df_step1)
    df_not_impute = tao_co_missing_va_encode(df_step2)
    df_not_impute.to_csv(out_path, index=False, encoding="utf-8-sig")
    return df_raw, df_step1, df_step2, df_not_impute


if __name__ == "__main__":
    df_raw, df_step1, df_step2, df_not_impute = run_eda_clean_pipeline()
    print("Kích thước ban đầu (raw):", df_raw.shape)
    print("Sau Bước 1:", df_step1.shape)
    print("Sau Bước 2:", df_step2.shape)
    print("data_clean_notImpute:", df_not_impute.shape)
