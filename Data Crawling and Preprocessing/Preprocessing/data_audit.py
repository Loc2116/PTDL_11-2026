import re
import numpy as np
import pandas as pd


def tach_so_tu_chuoi(val):
    """Tách giá trị số thực đầu tiên từ chuỗi có đơn vị (ví dụ: '1.734,4 m²' -> 1734.4, '3.000 m²' -> 3000.0)."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    # Chuẩn hóa định dạng số Việt Nam: bỏ dấu '.' hàng nghìn, đổi ',' thành '.'
    s = s.replace(".", "").replace(",", ".")
    match = re.search(r"[\d.]+", s)
    return float(match.group()) if match else np.nan


def tach_gia_ty_tam_thoi(row):
    """Quy đổi tạm thời Khoảng giá về đơn vị tỷ VNĐ để tính thống kê mô tả trên raw."""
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
        dt = row["dien_tich_so"]
        return (num * dt) / 1000.0 if pd.notna(dt) else np.nan
    if "triệu" in s:
        return num / 1000.0
    if "tỷ" in s:
        return num
    return np.nan


def kiem_tra_cau_truc(df_raw):
    """Bước 1: Kiểm tra kích thước, cấu trúc 21 cột và tình trạng trùng lặp trên dữ liệu raw."""
    dong_loi_crawl = int(df_raw["Mã tin"].isna().sum())
    tong_quan = {
        "kich_thuoc_raw": df_raw.shape,
        "so_dong_co_du_lieu": int(df_raw.shape[0] - dong_loi_crawl),
        "so_dong_loi_crawl_thieu_toan_bo": dong_loi_crawl,
        "trung_lap_toan_dong": int(df_raw.duplicated().sum()),
        "trung_lap_link": int(df_raw["Link"].duplicated().sum()),
        "trung_lap_ma_tin_khac_null": int(df_raw["Mã tin"].dropna().duplicated().sum()),
        "trung_lap_tieu_de_khac_null": int(df_raw["Tiêu đề"].dropna().duplicated().sum()),
    }

    bang_cau_truc = pd.DataFrame({
        "ten_cot": df_raw.columns,
        "kieu_du_lieu": [str(df_raw[c].dtype) for c in df_raw.columns],
        "so_gia_tri_khac_null": [int(df_raw[c].notna().sum()) for c in df_raw.columns],
        "so_missing": [int(df_raw[c].isna().sum()) for c in df_raw.columns],
        "ty_le_missing_%": [round(df_raw[c].isna().mean() * 100, 2) for c in df_raw.columns],
        "so_gia_tri_duy_nhat": [int(df_raw[c].nunique(dropna=True)) for c in df_raw.columns],
    })
    return tong_quan, bang_cau_truc


def phan_loai_bien():
    """Bước 2: Phân loại 21 biến gốc (Định lượng, Định tính, Thời gian, Văn bản/Định danh)."""
    danh_sach = [
        ("Khoảng giá", "Định lượng liên tục", "Biến mục tiêu (đang lưu chuỗi: tỷ, triệu, triệu/m², Thỏa thuận)"),
        ("Diện tích", "Định lượng liên tục", "Diện tích đất/sử dụng (đang lưu chuỗi kèm 'm²')"),
        ("Mặt tiền", "Định lượng liên tục", "Chiều rộng mặt tiền (đang lưu chuỗi kèm 'm')"),
        ("Đường vào", "Định lượng liên tục", "Độ rộng đường/hẻm (đang lưu chuỗi kèm 'm')"),
        ("Latitude", "Định lượng liên tục", "Vĩ độ vị trí BĐS"),
        ("Longitude", "Định lượng liên tục", "Kinh độ vị trí BĐS"),
        ("Số phòng ngủ", "Định lượng rời rạc", "Số phòng ngủ (đang lưu chuỗi kèm 'phòng')"),
        ("Số phòng tắm, vệ sinh", "Định lượng rời rạc", "Số phòng tắm/WC (đang lưu chuỗi kèm 'phòng')"),
        ("Số tầng", "Định lượng rời rạc", "Số tầng công trình (đang lưu chuỗi kèm 'tầng')"),
        ("Địa chỉ", "Định tính / Văn bản địa chỉ", "Chứa thông tin Đường, Phường/Xã, Quận/Huyện, TP.HCM"),
        ("Pháp lý", "Định tính (Định danh)", "Tình trạng giấy tờ pháp lý (Sổ hồng, HĐMB, Đang chờ sổ...)"),
        ("Hướng nhà", "Định tính (Định danh)", "8 hướng nhà (Đông, Tây, Nam, Bắc, Đông - Nam...)"),
        ("Hướng ban công", "Định tính (Định danh)", "8 hướng ban công"),
        ("Loại tin", "Định tính (Thứ tự)", "Cấp độ tin đăng (Tin thường < VIP Bạc < VIP Vàng < VIP Kim Cương)"),
        ("Nội thất", "Định tính (Thứ tự)", "Mức độ nội thất (Không nội thất/Thô < Cơ bản < Đầy đủ)"),
        ("Mã tin", "Định danh (ID)", "Mã tin đăng trên batdongsan.com.vn"),
        ("Link", "Định danh / URL", "Đường dẫn tin đăng (có thể trích xuất loại hình BĐS)"),
        ("Ngày đăng", "Thời gian", "Ngày đăng tin (dd/mm/YYYY — đang lưu chuỗi)"),
        ("Ngày hết hạn", "Thời gian", "Ngày hết hạn tin (dd/mm/YYYY — đang lưu chuỗi)"),
        ("Tiêu đề", "Văn bản tự do", "Tiêu đề tin rao bán"),
        ("Mô tả", "Văn bản tự do", "Nội dung mô tả chi tiết tin đăng"),
    ]
    return pd.DataFrame(danh_sach, columns=["ten_cot", "loai_bien", "ghi_chu"])


def tach_cac_cot_so_tam_thoi(df_raw):
    """Tạo bản sao từ df_raw để tách số tạm thời phục vụ tính thống kê mô tả."""
    df_num = df_raw.copy()
    df_num["dien_tich_so"] = df_num["Diện tích"].apply(tach_so_tu_chuoi)
    df_num["gia_ty_so"] = df_num.apply(tach_gia_ty_tam_thoi, axis="columns")
    df_num["mat_tien_so"] = df_num["Mặt tiền"].apply(tach_so_tu_chuoi)
    df_num["duong_vao_so"] = df_num["Đường vào"].apply(tach_so_tu_chuoi)
    df_num["so_phong_ngu_so"] = df_num["Số phòng ngủ"].apply(tach_so_tu_chuoi)
    df_num["so_wc_so"] = df_num["Số phòng tắm, vệ sinh"].apply(tach_so_tu_chuoi)
    df_num["so_tang_so"] = df_num["Số tầng"].apply(tach_so_tu_chuoi)
    return df_num


def thong_ke_mo_ta_dinh_luong(df_num):
    """Bước 3a: Tính thống kê mô tả (mean, median, std, min, Q1, Q3, IQR, max, outlier) trên df_raw."""
    cot_dinh_luong = [
        "gia_ty_so",
        "dien_tich_so",
        "mat_tien_so",
        "duong_vao_so",
        "so_phong_ngu_so",
        "so_wc_so",
        "so_tang_so",
        "Latitude",
        "Longitude",
    ]
    ket_qua = []
    for col in cot_dinh_luong:
        s = df_num[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outlier = int(((s < lower) | (s > upper)).sum())

        ket_qua.append({
            "bien": col,
            "count": int(s.count()),
            "missing": int(df_num[col].isna().sum()),
            "missing_%": round(df_num[col].isna().mean() * 100, 2),
            "mean": round(s.mean(), 3),
            "median": round(s.median(), 3),
            "std": round(s.std(), 3),
            "min": round(s.min(), 3),
            "Q1": round(q1, 3),
            "Q3": round(q3, 3),
            "IQR": round(iqr, 3),
            "max": round(s.max(), 3),
            "outlier_tukey": n_outlier,
        })
    return pd.DataFrame(ket_qua)


def thong_ke_mo_ta_dinh_tinh(df_raw):
    """Bước 3b: Tính thống kê mô tả cho các biến định tính gốc trên df_raw."""
    cot_dinh_tinh = ["Hướng nhà", "Hướng ban công", "Pháp lý", "Nội thất", "Loại tin"]
    ket_qua = []
    for col in cot_dinh_tinh:
        s = df_raw[col].dropna()
        mode_val = s.mode()[0] if len(s) > 0 else np.nan
        mode_freq = int((s == mode_val).sum()) if len(s) > 0 else 0
        ket_qua.append({
            "bien": col,
            "count": int(s.count()),
            "missing": int(df_raw[col].isna().sum()),
            "missing_%": round(df_raw[col].isna().mean() * 100, 2),
            "nunique": int(s.nunique()),
            "mode": mode_val,
            "mode_freq": mode_freq,
            "mode_%": round(mode_freq / len(df_raw) * 100, 2),
        })
    return pd.DataFrame(ket_qua)


def phat_hien_bat_thuong(df_raw, df_num):
    """Bước 4: Phát hiện bất thường về kiểu dữ liệu, giá trị khuyết và dữ liệu không hợp lệ trên raw."""
    bat_thuong_kieu = pd.DataFrame([
        ("Khoảng giá, Diện tích, Mặt tiền, Đường vào, Số PN, Số WC, Số tầng", "object/str (dính đơn vị 'tỷ', 'triệu/m²', 'm²', 'm', 'phòng', 'tầng')", "Cần quy đổi đơn vị & tách số sang float/int"),
        ("Ngày đăng, Ngày hết hạn", "object/str ('dd/mm/YYYY')", "Cần ép kiểu datetime"),
        ("Mã tin", "float64", "Thực chất là mã định danh nguyên"),
    ], columns=["cot", "kieu_hien_tai", "van_de"])

    bang_missing = pd.DataFrame({
        "cot": df_raw.columns,
        "missing": [int(df_raw[c].isna().sum()) for c in df_raw.columns],
        "missing_%": [round(df_raw[c].isna().mean() * 100, 2) for c in df_raw.columns],
    }).sort_values(by="missing_%", ascending=False).reset_index(drop=True)

    toa_do_hn = df_raw[df_raw["Latitude"] > 12][["Mã tin", "Địa chỉ", "Latitude", "Longitude"]]
    gia_str = df_raw["Khoảng giá"].dropna().astype(str)
    bat_thuong_hop_le = {
        "dong_loi_crawl_chi_co_link": int(df_raw["Mã tin"].isna().sum()),
        "gia_thoa_thuan": int((gia_str == "Thỏa thuận").sum()),
        "gia_don_vi_trieu_m2": int(gia_str.str.contains("triệu/m", case=False).sum()),
        "gia_don_vi_trieu": int((gia_str.str.contains("triệu", case=False) & ~gia_str.str.contains("triệu/m", case=False)).sum()),
        "toa_do_ha_noi_latitude_gt_12": int(len(toa_do_hn)),
        "toa_do_ha_noi_mau": toa_do_hn.head(5),
        "so_bien_the_phap_ly": int(df_raw["Pháp lý"].nunique(dropna=True)),
        "so_bien_the_noi_that": int(df_raw["Nội thất"].nunique(dropna=True)),
        "mat_tien_gt_50m": int((df_num["mat_tien_so"] > 50).sum()),
        "duong_vao_gt_50m": int((df_num["duong_vao_so"] > 50).sum()),
        "so_pn_gt_20": int((df_num["so_phong_ngu_so"] > 20).sum()),
        "gia_ty_gt_200": int((df_num["gia_ty_so"] > 200).sum()),
    }
    return bat_thuong_kieu, bang_missing, bat_thuong_hop_le


def danh_gia_chat_luong(df_raw, df_num):
    """Bước 5: Đánh giá chất lượng dữ liệu thô theo 4 tiêu chí."""
    bang_danh_gia = pd.DataFrame([
        (
            "Tính đầy đủ (Completeness)",
            "Cần làm sạch",
            "Có 128 dòng lỗi crawl (6.40%) thiếu 20/21 cột. Hướng ban công (88.15%) và Hướng nhà (79.10%) thiếu quá nhiều nên cần loại bỏ. Các cột Nội thất (51.15%), Đường vào (47.45%), Mặt tiền (40.10%), Số WC (36.50%), Số PN (32.80%) thiếu trung bình–cao.",
        ),
        (
            "Tính nhất quán (Consistency)",
            "Thấp (chưa chuẩn hóa)",
            "Khoảng giá lẫn nhiều đơn vị (tỷ, triệu, triệu/m², Thỏa thuận). Địa chỉ lẫn hệ quận cũ (Q2, Q9), 2021–2025 (TP. Thủ Đức) và phường/xã mới sau 07/2025. Pháp lý (44 biến thể) và Nội thất (74 biến thể) chưa đồng nhất.",
        ),
        (
            "Tính hợp lệ (Validity)",
            "Cần làm sạch",
            "Phát hiện 22 dòng lỗi tọa độ Hà Nội (Latitude > 12 dù ở TP.HCM), 30 dòng giá 'Thỏa thuận' không định lượng trực tiếp được, và một số giá trị ngoại lai (biệt thự/tòa nhà CHDV diện tích & giá rất lớn).",
        ),
        (
            "Tính duy nhất (Uniqueness)",
            "Tốt",
            "0 dòng trùng hoàn toàn, 0 trùng Link trong 2.000 dòng; có 3 cặp trùng Mã tin ở các Link khác nhau.",
        ),
    ], columns=["tieu_chi", "muc_do", "nhan_xet_chi_tiet"])
    return bang_danh_gia
