import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer


# Ánh xạ các Phường/Xã mới (sau 07/2025) và Quận cũ (Q2, Q9) về hệ hành chính 2021-2025 (22 đơn vị cấp huyện TP.HCM)
PHUONG_XA_TO_QUAN = {
    "Quận 2": "Thành phố Thủ Đức",
    "Quận 9": "Thành phố Thủ Đức",
    "Phường Bình Trưng": "Thành phố Thủ Đức",
    "Phường Long Bình": "Thành phố Thủ Đức",
    "Phường Long Trường": "Thành phố Thủ Đức",
    "Phường Hiệp Bình": "Thành phố Thủ Đức",
    "Phường Phước Long": "Thành phố Thủ Đức",
    "Phường Cát Lái": "Thành phố Thủ Đức",
    "Phường Long Phước": "Thành phố Thủ Đức",
    "Phường An Khánh": "Thành phố Thủ Đức",
    "Phường Tam Bình": "Thành phố Thủ Đức",
    "Phường Tăng Nhơn Phú": "Thành phố Thủ Đức",
    "Xã Nhà Bè": "Huyện Nhà Bè",
    "Phường Tân Mỹ": "Quận 7",
    "Phường Phú Thuận": "Quận 7",
    "Phường Tân Hưng": "Quận 7",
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
    """Tách giá trị số thực từ chuỗi có đơn vị (định dạng VN: '.' là hàng nghìn, ',' là thập phân)."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    s = s.replace(".", "").replace(",", ".")
    match = re.search(r"[\d.]+", s)
    return float(match.group()) if match else np.nan


def chuan_hoa_gia_ty(row):
    """Chuẩn hóa Khoảng giá về đơn vị tỷ VNĐ; 'Thỏa thuận' trả về np.nan."""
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
    """Trích xuất Quận/Huyện từ cột Địa chỉ và chuẩn hóa về hệ 2021-2025."""
    if pd.isna(dia_chi):
        return np.nan
    parts = [p.strip() for p in str(dia_chi).split(",") if p.strip()]
    if len(parts) < 2:
        return np.nan

    khu_vuc = parts[-2]
    return PHUONG_XA_TO_QUAN.get(khu_vuc, khu_vuc)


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


def gom_nhom_phap_ly(val):
    """Chuẩn hóa các biến thể của cột Pháp lý về 4 nhóm chính."""
    if pd.isna(val):
        return "Chưa rõ"
    s = str(val).strip().lower()
    if "chờ sổ" in s:
        return "Đang chờ sổ"
    if any(k in s for k in ["sổ", "so hong", "so do", "hoàn công", "chính chủ"]):
        return "Sổ đỏ/Sổ hồng"
    if any(k in s for k in ["hợp đồng", "hđmb", "hdmb", "mua bán"]):
        return "Hợp đồng mua bán"
    return "Khác"


def gom_nhom_noi_that(val):
    """Chuẩn hóa các biến thể của cột Nội thất về 4 nhóm thứ tự."""
    if pd.isna(val):
        return "Chưa rõ"
    s = str(val).strip().lower()
    if any(k in s for k in ["không", "thô", "trống", "nhà trống", "nguyên bản"]):
        return "Không nội thất/Thô"
    if any(k in s for k in ["đầy đủ", "full", "cao cấp", "đẹp", "hoàn thiện", "dọn vào"]):
        return "Đầy đủ"
    if any(k in s for k in ["cơ bản", "tương đối"]):
        return "Cơ bản"
    return "Cơ bản"


def tien_xu_ly_buoc_1(df_raw):
    """Bước 1: Xóa dòng lỗi crawl, xóa trùng Mã tin, bỏ cột hướng, chuẩn hóa giá & quận/huyện."""
    # Bước 1.1: Tạo bản sao dữ liệu gốc để không làm thay đổi df_raw
    df = df_raw.copy()

    # Bước 1.2: Xóa 128 dòng lỗi crawl (chỉ có Link) và 3 dòng trùng Mã tin
    df.dropna(axis="index", subset=["Mã tin"], inplace=True)
    df.drop_duplicates(subset=["Mã tin"], keep="first", inplace=True)

    # Bước 1.3: Bỏ 2 cột Hướng nhà và Hướng ban công do tỷ lệ missing quá cao (~79%-88%)
    col_drop = [c for c in ["Hướng nhà", "Hướng ban công"] if c in df.columns]
    df.drop(columns=col_drop, inplace=True)

    # Bước 1.4: Chuẩn hóa Diện tích (m²), Khoảng giá (tỷ VNĐ) và Quận/Huyện (hệ 2021-2025)
    df["dien_tich_m2"] = df["Diện tích"].apply(tach_so_tu_chuoi)
    df["gia_ty"] = df.apply(chuan_hoa_gia_ty, axis="columns")
    df["quan_huyen"] = df["Địa chỉ"].apply(trich_xuat_quan_huyen)

    df.reset_index(drop=True, inplace=True)
    return df


def tien_xu_ly_buoc_2(df_step1):
    """Bước 2: Tách số các cột định lượng, chuẩn hóa nhóm chữ, sửa tọa độ lỗi và lọc giá hợp lệ."""
    df = df_step1.copy()

    # Bước 2.1: Loại bỏ các dòng có giá 'Thỏa thuận' (gia_ty bị NaN) vì là biến mục tiêu
    df.dropna(axis="index", subset=["gia_ty"], inplace=True)

    # Bước 2.2: Tách giá trị số cho các cột đặc trưng định lượng
    df["mat_tien_m"] = df["Mặt tiền"].apply(tach_so_tu_chuoi)
    df["duong_vao_m"] = df["Đường vào"].apply(tach_so_tu_chuoi)
    df["so_phong_ngu"] = df["Số phòng ngủ"].apply(tach_so_tu_chuoi)
    df["so_wc"] = df["Số phòng tắm, vệ sinh"].apply(tach_so_tu_chuoi)
    df["so_tang"] = df["Số tầng"].apply(tach_so_tu_chuoi)

    # Bước 2.3: Trích xuất loại BĐS từ Link và chuẩn hóa nhóm Pháp lý, Nội thất
    df["loai_bds"] = df["Link"].apply(trich_xuat_loai_bds)
    df["phap_ly_nhom"] = df["Pháp lý"].apply(gom_nhom_phap_ly)
    df["noi_that_nhom"] = df["Nội thất"].apply(gom_nhom_noi_that)

    # Bước 2.4: Ép kiểu thời gian và Mã tin
    df["Mã tin"] = df["Mã tin"].astype("int64")
    df["ngay_dang"] = pd.to_datetime(df["Ngày đăng"], format="%d/%m/%Y", errors="coerce")
    df["ngay_het_han"] = pd.to_datetime(df["Ngày hết hạn"], format="%d/%m/%Y", errors="coerce")

    # Bước 2.5: Xử lý 22 dòng lỗi tọa độ Hà Nội (Latitude > 12) bằng trung vị theo từng quận/huyện
    mask_hn = df["Latitude"] > 12
    df.loc[mask_hn, ["Latitude", "Longitude"]] = np.nan
    df["Latitude"] = df["Latitude"].fillna(df.groupby("quan_huyen")["Latitude"].transform("median"))
    df["Longitude"] = df["Longitude"].fillna(df.groupby("quan_huyen")["Longitude"].transform("median"))

    df.reset_index(drop=True, inplace=True)
    return df


def xu_ly_missing_va_encode(df_step2):
    """Bước 3: Tạo cờ missing, điền khuyết theo nhóm và thực hiện Ordinal / One-Hot Encoding."""
    df = df_step2.copy()

    # Bước 3.1: Tạo cờ dữ liệu bị thiếu (_missing) trước khi điền khuyết
    cot_so_thieu = ["mat_tien_m", "duong_vao_m", "so_phong_ngu", "so_wc", "so_tang"]
    for col in cot_so_thieu:
        df[f"{col}_missing"] = df[col].isna().astype(int)

    df["phap_ly_missing"] = df["Pháp lý"].isna().astype(int)
    df["noi_that_missing"] = df["Nội thất"].isna().astype(int)

    # Bước 3.2: Điền khuyết giá trị số bằng trung vị (median) theo từng loại BĐS, fallback bằng median toàn cục
    for col in cot_so_thieu:
        df[col] = df[col].fillna(df.groupby("loai_bds")[col].transform("median"))
        df[col] = df[col].fillna(df[col].median())

    # Bước 3.3: Chuẩn hóa Unicode NFC cho Loại tin và dùng OrdinalEncoder (đúng chuẩn Slide 40)
    df["loai_tin_chuan"] = df["Loại tin"].apply(
        lambda x: unicodedata.normalize("NFC", str(x).strip()) if pd.notna(x) else "Tin thường"
    )
    ord_loai_tin = [["Tin thường", "Tin VIP Bạc", "Tin VIP Vàng", "Tin VIP Kim Cương"]]
    ord_enc = OrdinalEncoder(categories=ord_loai_tin)
    df["loai_tin_ord"] = ord_enc.fit_transform(df[["loai_tin_chuan"]]).astype(int)

    # Bước 3.4: One-Hot Encoding bằng ColumnTransformer cho loai_bds, phap_ly_nhom, noi_that_nhom (chừa quan_huyen lại sau EDA)
    cot_ohe = ["loai_bds", "phap_ly_nhom", "noi_that_nhom"]
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ct = ColumnTransformer(
        transformers=[("ohe", ohe, cot_ohe)],
        remainder="drop",
    )
    x_one_hot = ct.fit_transform(df[cot_ohe])
    feature_names = ct.named_transformers_["ohe"].get_feature_names_out(cot_ohe)
    df_one_hot = pd.DataFrame(
        x_one_hot,
        columns=feature_names,
        index=df.index,
    )
    df = pd.concat([df, df_one_hot], axis=1)

    return df


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    raw_path = repo_root / "data" / "raw" / "raw_listings.csv"
    clean_path = repo_root / "data" / "processed" / "clean_listings.csv"

    df_raw = pd.read_csv(raw_path, encoding="utf-8-sig")
    df_step1 = tien_xu_ly_buoc_1(df_raw)
    df_step2 = tien_xu_ly_buoc_2(df_step1)
    df_clean = xu_ly_missing_va_encode(df_step2)

    df_clean.to_csv(clean_path, index=False, encoding="utf-8-sig")

    print("Kích thước ban đầu (raw):", df_raw.shape)
    print("Kích thước sau Bước 1 (lọc lỗi & chuẩn hóa giá/quận):", df_step1.shape)
    print("Kích thước sau Bước 2 (tách số, nhóm chữ, sửa tọa độ):", df_step2.shape)
    print("Kích thước cuối cùng (df_clean):", df_clean.shape)
    print("\nMissing còn lại trên các cột phân tích chính:")
    cot_chinh = [
        "gia_ty", "dien_tich_m2", "mat_tien_m", "duong_vao_m",
        "so_phong_ngu", "so_wc", "so_tang", "Latitude", "Longitude",
        "quan_huyen", "loai_bds", "phap_ly_nhom", "noi_that_nhom",
        "loai_tin_ord",
    ]
    print(df_clean[cot_chinh].isna().sum())
    print("\nSố cột One-Hot đã tạo:", len([c for c in df_clean.columns if c.startswith(("loai_bds_", "phap_ly_nhom_", "noi_that_nhom_"))]))
    print("Phân bố loai_tin_ord:")
    print(df_clean["loai_tin_ord"].value_counts().sort_index())
    print("\nPhân bố loai_bds:")
    print(df_clean["loai_bds"].value_counts())
    print("\nPhân bố phap_ly_nhom:")
    print(df_clean["phap_ly_nhom"].value_counts())
    print("\nPhân bố noi_that_nhom:")
    print(df_clean["noi_that_nhom"].value_counts())
