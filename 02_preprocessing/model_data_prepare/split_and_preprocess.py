"""Chia Train/Test (80/20) từ dữ liệu thô và xử lý không rò rỉ."""

import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

_PRE_DIR = str(Path(__file__).resolve().parents[1])
if _PRE_DIR not in sys.path:
    sys.path.insert(0, _PRE_DIR)

from preprocessing import (
    chuan_hoa_gia_ty,
    gom_nhom_noi_that,
    gom_nhom_phap_ly,
    tach_so_tu_chuoi,
    trich_xuat_loai_bds,
    trich_xuat_quan_huyen,
)
from spatial_features import (
    add_cbd_features,
    add_flood_and_elevation_features,
    add_osm_road_features,
    add_transit_and_heritage_features,
    enrich_dimensions_from_text,
)


NUM_IMPUTE_COLS = [
    ("mat_tien_m", "mat_tien_source"),
    ("duong_vao_m", "duong_vao_source"),
    ("so_phong_ngu", None),
    ("so_wc", None),
    ("so_tang", None),
]
OHE_COLS = ["loai_bds", "phap_ly_nhom", "noi_that_nhom"]
LOAI_TIN_ORDER = [
    ["Tin thường", "Tin VIP Bạc", "Tin VIP Vàng", "Tin VIP Kim Cương"]
]


def prepare_valid_raw_data(df_raw):
    """Lọc lỗi crawl, trùng Mã tin, giá Thỏa thuận và tọa độ Hà Nội."""
    df = df_raw.copy()
    df.dropna(axis="index", subset=["Mã tin"], inplace=True)
    df.drop_duplicates(subset=["Mã tin"], keep="first", inplace=True)

    dien_tich = df["Diện tích"].apply(tach_so_tu_chuoi)
    tmp = pd.DataFrame(
        {"Khoảng giá": df["Khoảng giá"], "dien_tich_m2": dien_tich},
        index=df.index,
    )
    gia_ty = tmp.apply(chuan_hoa_gia_ty, axis="columns")
    valid_mask = gia_ty.notna() & (df["Latitude"] <= 12.0)

    df_valid = df.loc[valid_mask].copy().reset_index(drop=True)
    strat_bds = df_valid["Link"].apply(trich_xuat_loai_bds)
    strat_price = pd.qcut(
        gia_ty.loc[valid_mask].reset_index(drop=True),
        q=3,
        labels=["Low", "Mid", "High"],
    ).astype(str)
    strat_key = strat_bds + "_" + strat_price
    return df_valid, strat_key


def extract_rowwise_features(df_sub, cache_dir):
    """Chạy các biến đổi độc lập từng dòng và tra cứu GIS đã cache."""
    df = df_sub.copy()
    drop_cols = [c for c in ["Hướng nhà", "Hướng ban công"] if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)

    # Bước 1: Chuẩn hóa định lượng, phân loại, thời gian từng dòng
    df["dien_tich_m2"] = df["Diện tích"].apply(tach_so_tu_chuoi)
    df["gia_ty"] = df.apply(chuan_hoa_gia_ty, axis="columns")
    df["quan_huyen"] = df["Địa chỉ"].apply(trich_xuat_quan_huyen)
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
    ).dt.strftime("%Y-%m-%d")
    df["ngay_het_han"] = pd.to_datetime(
        df["Ngày hết hạn"], format="%d/%m/%Y", errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    # Bước 2: Tạo cờ missing trước khi điền khuyết
    for col, _ in NUM_IMPUTE_COLS:
        df[f"{col}_missing"] = df[col].isna().astype(int)
    df["phap_ly_missing"] = df["Pháp lý"].isna().astype(int)
    df["noi_that_missing"] = df["Nội thất"].isna().astype(int)
    df["loai_tin_chuan"] = df["Loại tin"].apply(
        lambda x: unicodedata.normalize("NFC", str(x).strip())
        if pd.notna(x) else "Tin thường"
    )

    # Bước 3: Khôi phục kích thước từ văn bản (giữ NaN nếu chưa điền)
    df = enrich_dimensions_from_text(df)
    df.loc[df["mat_tien_source"] == "median", "mat_tien_m"] = np.nan
    df.loc[df["duong_vao_source"] == "median", "duong_vao_m"] = np.nan

    # Bước 4: Bổ sung các biến không gian từ cache data/external/
    df = add_cbd_features(df, cache_dir)
    df = add_transit_and_heritage_features(df, cache_dir)
    df = add_flood_and_elevation_features(df, cache_dir)
    df = add_osm_road_features(df, cache_dir)
    return df


def fit_train_preprocessors(df_train):
    """Học median điền khuyết và bộ mã hóa hoàn toàn trên tập Train."""
    medians = {}
    for col, src_col in NUM_IMPUTE_COLS:
        known = (
            df_train[src_col] != "median"
            if src_col is not None
            else df_train[col].notna()
        )
        medians[col] = {
            "by_bds": df_train.loc[known].groupby("loai_bds")[col].median(),
            "global": float(df_train.loc[known, col].median()),
        }

    ord_enc = OrdinalEncoder(categories=LOAI_TIN_ORDER)
    ord_enc.fit(df_train[["loai_tin_chuan"]])

    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ct = ColumnTransformer(
        transformers=[("ohe", ohe, OHE_COLS)], remainder="drop"
    )
    ct.fit(df_train[OHE_COLS])
    return {"medians": medians, "ord_enc": ord_enc, "ct": ct}


def transform_with_fitted(df_sub, fitted):
    """Áp dụng median và encoder đã fit từ Train lên tập dữ liệu."""
    df = df_sub.copy()
    for col, src_col in NUM_IMPUTE_COLS:
        stats = fitted["medians"][col]
        need_fill = (
            df[src_col] == "median"
            if src_col is not None
            else df[col].isna()
        )
        fill_vals = df.loc[need_fill, "loai_bds"].map(stats["by_bds"])
        df.loc[need_fill, col] = fill_vals.fillna(stats["global"])

    df["loai_tin_ord"] = (
        fitted["ord_enc"]
        .transform(df[["loai_tin_chuan"]])
        .astype(int)
        .ravel()
    )
    x_ohe = fitted["ct"].transform(df[OHE_COLS])
    ohe_names = fitted["ct"].named_transformers_["ohe"].get_feature_names_out(
        OHE_COLS
    )
    df_ohe = pd.DataFrame(x_ohe, columns=ohe_names, index=df.index)
    return pd.concat([df, df_ohe], axis=1)


def main():
    """Chia 80/20, fit trên Train, transform sang Test và xuất CSV."""
    sys.stdout.reconfigure(encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[2]
    raw_path = repo_root / "data" / "raw" / "raw_listings.csv"
    ref_path = repo_root / "data" / "processed" / "clean_listings_spatial.csv"
    cache_dir = repo_root / "data" / "external"
    split_dir = repo_root / "data" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    # Bước 1: Đọc thô, lọc lỗi/trùng và chia phân tầng 80/20
    df_raw = pd.read_csv(raw_path, encoding="utf-8-sig")
    df_valid_raw, strat_key = prepare_valid_raw_data(df_raw)
    train_raw, test_raw = train_test_split(
        df_valid_raw,
        test_size=0.2,
        random_state=42,
        stratify=strat_key,
    )
    train_raw = train_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)
    train_raw.to_csv(
        split_dir / "train_raw.csv", index=False, encoding="utf-8-sig"
    )
    test_raw.to_csv(
        split_dir / "test_raw.csv", index=False, encoding="utf-8-sig"
    )

    # Bước 2: Biến đổi từng dòng và bổ sung không gian từ cache
    train_feat = extract_rowwise_features(train_raw, cache_dir)
    test_feat = extract_rowwise_features(test_raw, cache_dir)

    # Bước 3: Fit median và encoder trên Train rồi transform 2 tập
    fitted = fit_train_preprocessors(train_feat)
    train_proc = transform_with_fitted(train_feat, fitted)
    test_proc = transform_with_fitted(test_feat, fitted)

    # Sắp xếp cột theo chuẩn clean_listings_spatial.csv (75 cột)
    ref_cols = pd.read_csv(ref_path, encoding="utf-8-sig", nrows=0).columns
    train_proc = train_proc[list(ref_cols)]
    test_proc = test_proc[list(ref_cols)]

    train_proc.to_csv(
        split_dir / "train_processed.csv", index=False, encoding="utf-8-sig"
    )
    test_proc.to_csv(
        split_dir / "test_processed.csv", index=False, encoding="utf-8-sig"
    )

    n_drop = len(df_raw) - len(df_valid_raw)
    print(f"Tổng mẫu thô hợp lệ: {len(df_valid_raw)} (loại {n_drop} dòng)")
    print(f"Train raw / processed: {train_raw.shape} / {train_proc.shape}")
    print(f"Test  raw / processed: {test_raw.shape} / {test_proc.shape}")
    print("\nPhân bố loai_bds (%) - Train vs Test:")
    tr_vc = train_proc["loai_bds"].value_counts()
    te_vc = test_proc["loai_bds"].value_counts()
    cmp_bds = pd.DataFrame(
        {
            "Train_n": tr_vc,
            "Train_%": (tr_vc / len(train_proc) * 100).round(2),
            "Test_n": te_vc,
            "Test_%": (te_vc / len(test_proc) * 100).round(2),
        }
    )
    print(cmp_bds)
    print("\nThống kê gia_ty - Train vs Test:")
    print(
        pd.DataFrame(
            {
                "Train": train_proc["gia_ty"].describe(),
                "Test": test_proc["gia_ty"].describe(),
            }
        ).round(3)
    )


if __name__ == "__main__":
    main()
