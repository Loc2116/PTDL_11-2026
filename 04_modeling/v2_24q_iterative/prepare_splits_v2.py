"""Chuẩn bị Train/Test (24 quận + IterativeImputer) không rò rỉ dữ liệu."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

REPO_ROOT = Path(__file__).resolve().parents[2]
PRE_DIR = REPO_ROOT / "02_preprocessing"
PREP_DIR = PRE_DIR / "model_data_prepare"
for p in (str(PRE_DIR), str(PREP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Impute_Iterative import (  # noqa: E402
    fit_iterative_imputer,
    transform_iterative_imputer,
)
from split_and_preprocess import (  # noqa: E402
    LOAI_TIN_ORDER,
    OHE_COLS,
    extract_rowwise_features,
    prepare_valid_raw_data,
)


def fit_encoders_only(df_train):
    """Fit OrdinalEncoder và OneHotEncoder hoàn toàn trên tập Train."""
    ord_enc = OrdinalEncoder(categories=LOAI_TIN_ORDER)
    ord_enc.fit(df_train[["loai_tin_chuan"]])

    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ct = ColumnTransformer(
        transformers=[("ohe", ohe, OHE_COLS)], remainder="drop"
    )
    ct.fit(df_train[OHE_COLS])
    return {"ord_enc": ord_enc, "ct": ct}


def apply_encoders_only(df_sub, fitted_enc):
    """Áp dụng OrdinalEncoder và OneHotEncoder đã fit từ tập Train."""
    df = df_sub.copy()
    df["loai_tin_ord"] = (
        fitted_enc["ord_enc"]
        .transform(df[["loai_tin_chuan"]])
        .astype(int)
        .ravel()
    )
    x_ohe = fitted_enc["ct"].transform(df[OHE_COLS])
    ohe_names = fitted_enc["ct"].named_transformers_["ohe"].get_feature_names_out(
        OHE_COLS
    )
    df_ohe = pd.DataFrame(x_ohe, columns=ohe_names, index=df.index)
    return pd.concat([df, df_ohe], axis=1)


def main():
    """Tạo split 80/20, fit IterativeImputer trên Train và lưu ra splits/."""
    sys.stdout.reconfigure(encoding="utf-8")
    raw_path = REPO_ROOT / "data" / "raw" / "raw_listings.csv"
    ref_path = REPO_ROOT / "data" / "processed" / "clean_listings_spatial.csv"
    cache_dir = REPO_ROOT / "data" / "external"
    out_dir = Path(__file__).resolve().parent / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Bước 1: Đọc raw và chia phân tầng 80/20 đồng nhất random_state=42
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

    # Bước 2: Trích xuất đặc trưng từng dòng (24 quận + regex + GIS cache)
    train_feat = extract_rowwise_features(train_raw, cache_dir)
    test_feat = extract_rowwise_features(test_raw, cache_dir)

    # Bước 3: Fit Encoder & IterativeImputer chỉ trên Train rồi transform
    fitted_enc = fit_encoders_only(train_feat)
    train_enc = apply_encoders_only(train_feat, fitted_enc)
    test_enc = apply_encoders_only(test_feat, fitted_enc)

    fitted_imp = fit_iterative_imputer(train_enc)
    train_proc = transform_iterative_imputer(
        train_enc, fitted_imp, add_flags=True
    )
    test_proc = transform_iterative_imputer(
        test_enc, fitted_imp, add_flags=True
    )

    # Bước 4: Căn chỉnh thứ tự cột theo chuẩn + giữ thêm 2 cờ MNAR hậu regex
    ref_cols = list(
        pd.read_csv(ref_path, encoding="utf-8-sig", nrows=0).columns
    )
    extra_cols = ["is_na_duong_vao", "is_na_so_phong_ngu"]
    ordered_cols = ref_cols + [c for c in extra_cols if c not in ref_cols]
    train_proc = train_proc[ordered_cols]
    test_proc = test_proc[ordered_cols]

    train_proc.to_csv(
        out_dir / "train_processed.csv", index=False, encoding="utf-8-sig"
    )
    test_proc.to_csv(
        out_dir / "test_processed.csv", index=False, encoding="utf-8-sig"
    )

    print("Train v2 shape:", train_proc.shape)
    print("Test  v2 shape:", test_proc.shape)
    print("Số quận/huyện Train:", train_proc["quan_huyen"].nunique())
    print("Số quận/huyện Test :", test_proc["quan_huyen"].nunique())
    print("NaN còn lại (Train / Test):",
          int(train_proc.select_dtypes("number").isna().sum().sum()),
          "/",
          int(test_proc.select_dtypes("number").isna().sum().sum()))


if __name__ == "__main__":
    main()

