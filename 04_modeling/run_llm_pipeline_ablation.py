"""Đối chứng pipeline 5 họ chốt với dữ liệu điền khuyết Qwen3.5-9B & Regex."""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[1]
PRE_DIR = REPO_ROOT / "02_preprocessing"
DELIVERY_DIR = REPO_ROOT / "04_modeling" / "kaggle_final" / "delivery"
OUT_DIR = REPO_ROOT / "04_modeling" / "results" / "llm_pipeline_ablation"

for path_item in (str(PRE_DIR), str(DELIVERY_DIR)):
    if path_item not in sys.path:
        sys.path.insert(0, path_item)

import engine as eng  # noqa: E402
from preprocessing import (  # noqa: E402
    gom_nhom_noi_that,
    gom_nhom_phap_ly,
    tach_so_tu_chuoi,
)
from text_recovery import khoi_phuc_missing_tu_van_ban  # noqa: E402

NUM_COL_MAP = {
    "mat_tien_m": "Mặt tiền",
    "duong_vao_m": "Đường vào",
    "so_phong_ngu": "Số phòng ngủ",
    "so_wc": "Số phòng tắm, vệ sinh",
    "so_tang": "Số tầng",
}
PHAP_LY_OHE = {
    "Hợp đồng mua bán": "phap_ly_nhom_Hợp đồng mua bán",
    "Khác": "phap_ly_nhom_Khác",
    "Sổ đỏ/Sổ hồng": "phap_ly_nhom_Sổ đỏ/Sổ hồng",
    "Đang chờ sổ": "phap_ly_nhom_Đang chờ sổ",
}
NOI_THAT_OHE = {
    "Cơ bản": "noi_that_nhom_Cơ bản",
    "Không nội thất/Thô": "noi_that_nhom_Không nội thất/Thô",
    "Đầy đủ": "noi_that_nhom_Đầy đủ",
}
KINDS = [
    "Simple",
    "OLS",
    "Poly",
    "XGB",
    "XGB_Tweedie",
    "LGBM",
    "LGBM_Tweedie",
]
FAMILY_MAP = dict(
    zip(
        KINDS,
        [
            *eng.FAMILIES[:3],
            eng.FAMILIES[3],
            eng.FAMILIES[3],
            eng.FAMILIES[4],
            eng.FAMILIES[4],
        ],
    )
)
VARIANTS = [
    "01_baseline_v4",
    "02_regex_clean",
    "03_llm_qwen35_only",
    "04_llm_then_regex",
]


def load_base_tables():
    """Đọc bảng rows chuẩn 24 quận, raw splits và output Qwen3.5-9B."""
    rows = pd.read_csv(DELIVERY_DIR / "rows.csv").set_index(
        eng.ID, verify_integrity=True
    )
    raw_all = pd.concat(
        [
            pd.read_csv(REPO_ROOT / "data" / "splits" / "train_raw.csv"),
            pd.read_csv(REPO_ROOT / "data" / "splits" / "test_raw.csv"),
        ]
    ).set_index(eng.ID)
    raw_all = raw_all.loc[rows.index]

    q35_dir = (
        PRE_DIR / "llm_imputation_ddp" / "outputs" / "00_qwen35_9b_baseline"
    )
    q35_all = pd.concat(
        [
            pd.read_csv(q35_dir / "train_filled.csv"),
            pd.read_csv(q35_dir / "test_filled.csv"),
        ]
    ).set_index(eng.ID)
    q35_all = q35_all.loc[rows.index]
    return rows, raw_all, q35_all


def _apply_category_ohe(df_out, phap_ly_raw, noi_that_raw):
    """Cập nhật cột One-Hot Pháp lý và Nội thất giữ đúng schema rows.csv."""
    pl_group = phap_ly_raw.apply(gom_nhom_phap_ly)
    nt_group = noi_that_raw.apply(gom_nhom_noi_that)
    for grp, col in PHAP_LY_OHE.items():
        df_out[col] = (pl_group == grp).astype(float)
    for grp, col in NOI_THAT_OHE.items():
        df_out[col] = (nt_group == grp).astype(float)
    return df_out


def _extract_regex_table(raw_all):
    """Chạy regex text_recovery.py trên 5 cột số của dữ liệu gốc thô."""
    df_tmp = raw_all.copy()
    df_tmp["dien_tich_m2"] = df_tmp["Diện tích"].apply(tach_so_tu_chuoi)
    for num_col, raw_col in NUM_COL_MAP.items():
        df_tmp[num_col] = df_tmp[raw_col].apply(tach_so_tu_chuoi)
    return khoi_phuc_missing_tu_van_ban(df_tmp)


def build_variant_dataframes(rows, raw_all, q35_all):
    """Tạo 4 biến thể bảng dữ liệu trên cùng khung 24 quận cố định."""
    regex_df = _extract_regex_table(raw_all)

    # Nền gốc thô thuần (5 cột số chưa regex, giữ nguyên cờ *_missing gốc)
    base_orig = rows.copy()
    for num_col, raw_col in NUM_COL_MAP.items():
        base_orig[num_col] = raw_all[raw_col].apply(tach_so_tu_chuoi)

    # Biến thể 2: Chỉ Regex trên dữ liệu gốc thô
    df_regex = base_orig.copy()
    for num_col in NUM_COL_MAP:
        df_regex[num_col] = regex_df[num_col]

    # Biến thể 3: Chỉ LLM Qwen3.5-9B (7 trường từ Tiêu đề + Mô tả)
    df_llm = base_orig.copy()
    for num_col, raw_col in NUM_COL_MAP.items():
        orig_na = base_orig[num_col].isna()
        llm_vals = q35_all[raw_col].apply(tach_so_tu_chuoi)
        mask = orig_na & llm_vals.notna()
        df_llm.loc[mask, num_col] = llm_vals.loc[mask]
    df_llm = _apply_category_ohe(df_llm, q35_all["Pháp lý"], q35_all["Nội thất"])

    # Biến thể 4: LLM trước rồi Regex (ưu tiên Original > Regex > LLM)
    df_combo = df_llm.copy()
    for num_col in NUM_COL_MAP:
        orig_na = base_orig[num_col].isna()
        re_vals = regex_df[num_col]
        mask_re = orig_na & re_vals.notna()
        df_combo.loc[mask_re, num_col] = re_vals.loc[mask_re]

    variants = {
        "01_baseline_v4": rows.copy(),
        "02_regex_clean": df_regex,
        "03_llm_qwen35_only": df_llm,
        "04_llm_then_regex": df_combo,
    }
    cov_df = summarize_imputation_sources(
        rows, base_orig, regex_df, q35_all, variants
    )
    return variants, cov_df


def summarize_imputation_sources(rows, base_orig, regex_df, q35_all, variants):
    """Thống kê nguồn giá trị (Original/Regex/LLM/Remaining NaN) từng cột."""
    records = []
    for num_col, raw_col in NUM_COL_MAP.items():
        orig_na = base_orig[num_col].isna()
        re_ok = orig_na & regex_df[num_col].notna()
        llm_ok = orig_na & q35_all[raw_col].apply(tach_so_tu_chuoi).notna()
        combo_still_na = variants["04_llm_then_regex"][num_col].isna()
        records.append(
            {
                "column": num_col,
                "total_rows": len(rows),
                "raw_missing": int(orig_na.sum()),
                "baseline_v4_still_na": int(rows[num_col].isna().sum()),
                "regex_filled": int(re_ok.sum()),
                "llm_filled": int(llm_ok.sum()),
                "llm_extra_over_regex": int((llm_ok & (~re_ok)).sum()),
                "regex_overwrites_llm": int((re_ok & llm_ok).sum()),
                "combo_still_na_to_iter": int(combo_still_na.sum()),
            }
        )
    return pd.DataFrame(records)


def compute_metrics(y_true, y_pred):
    """Tính bộ thước đo giống hệt Cell 16 của DS111_6_phases.ipynb."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = np.abs(y_true - y_pred)
    z_true, z_pred = np.log1p(y_true), np.log1p(y_pred)
    high = y_true >= np.quantile(y_true, 0.9)
    return {
        "n": len(y_true),
        "mae": float(err.mean()),
        "medae": float(np.median(err)),
        "mdape": float(100.0 * np.median(err / y_true)),
        "hit20": float(100.0 * np.mean(err / y_true <= 0.2)),
        "p90_ae": float(np.quantile(err, 0.9)),
        "trim95": float(np.sort(err)[: int(np.ceil(0.95 * len(err)))].mean()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": float(r2_score(y_true, y_pred)),
        "mse_log": float(np.mean((z_true - z_pred) ** 2)),
        "r2_log": float(r2_score(z_true, z_pred)),
        "tail_mae": float(err[high].mean()),
        "tail_bias": float((y_pred - y_true)[high].mean()),
        "mae_gt100": (
            float(err[y_true > 100].mean()) if (y_true > 100).any() else np.nan
        ),
    }


def make_fold_features(df_train_part, df_eval_part):
    """Chuẩn bị 4 tập FS1-FS4 chống rò rỉ trong nội bộ fold hoặc hold-out."""
    state = eng.prepare(df_train_part)
    x_tr = eng.features(df_train_part, state, method="Iterative", train=True)
    x_ev = eng.features(
        df_eval_part.drop(columns=eng.Y), state, method="Iterative", train=False
    )
    return df_train_part, df_eval_part, state, x_tr, x_ev


def evaluate_variant(df_var, variant_name, degree_best, remove_cols):
    """Chạy 5-fold CV và Hold-out Test trên 5 họ x 4 FS cho 1 biến thể."""
    train = df_var[df_var["split"] == "train"].copy()
    test = df_var[df_var["split"] == "test"].copy()
    folds = [
        make_fold_features(train.iloc[tr_i], train.iloc[va_i])
        for tr_i, va_i in KFold(5, shuffle=True, random_state=42).split(train)
    ]
    outer = [make_fold_features(train, test)]

    def _run_parts(parts, split_tag):
        rows_pred = []
        for fold_idx, (a_df, b_df, _, x_map, v_map) in enumerate(parts, 1):
            for fs_name in x_map:
                u = (
                    x_map[fs_name].drop(columns=remove_cols)
                    if fs_name == "FS4"
                    else x_map[fs_name]
                )
                w = (
                    v_map[fs_name].drop(columns=remove_cols)
                    if fs_name == "FS4"
                    else v_map[fs_name]
                )
                for kind in KINDS:
                    bundle = eng.fit_model(kind, u, a_df[eng.Y], degree_best)
                    preds = eng.infer(bundle, w)
                    rows_pred.append(
                        pd.DataFrame(
                            {
                                "variant": variant_name,
                                "split_eval": split_tag,
                                eng.ID: b_df.index,
                                "family": FAMILY_MAP[kind],
                                "kind": kind,
                                "fs": fs_name,
                                "fold": fold_idx,
                                "price": b_df[eng.Y].values,
                                "pred": preds,
                            }
                        )
                    )
        pred_df = pd.concat(rows_pred, ignore_index=True)
        met_df = pd.DataFrame(
            [
                {
                    "variant": variant_name,
                    "split_eval": split_tag,
                    "family": fam,
                    "kind": knd,
                    "fs": fs_n,
                    **compute_metrics(grp["price"], grp["pred"]),
                }
                for (fam, knd, fs_n), grp in pred_df.groupby(
                    ["family", "kind", "fs"]
                )
            ]
        )
        return pred_df, met_df

    oof_pred, cv_met = _run_parts(folds, "oof")
    test_pred, test_met = _run_parts(outer, "test")

    grid = cv_met.sort_values(["mae", "medae", "fs"]).drop_duplicates(
        ["family", "fs"]
    )
    winners = grid.drop_duplicates("family")[["family", "kind", "fs"]].copy()
    summary = grid.merge(
        test_met,
        on=["variant", "family", "kind", "fs"],
        suffixes=("_cv", "_test"),
    )
    winner_summary = summary.merge(winners, on=["family", "kind", "fs"])
    return oof_pred, test_pred, summary, winner_summary


def run_wilcoxon_vs_baselines(all_preds, all_winners):
    """Kiểm định Wilcoxon ghép cặp sai số tuyệt đối giữa các biến thể."""
    fixed_specs = (
        all_winners[all_winners["variant"] == "01_baseline_v4"][
            ["family", "kind", "fs"]
        ]
        .drop_duplicates()
        .to_records(index=False)
    )
    pairs = [
        ("01_baseline_v4", "03_llm_qwen35_only"),
        ("01_baseline_v4", "04_llm_then_regex"),
        ("02_regex_clean", "03_llm_qwen35_only"),
        ("02_regex_clean", "04_llm_then_regex"),
        ("03_llm_qwen35_only", "04_llm_then_regex"),
    ]
    rows = []
    for split_eval in ("oof", "test"):
        sub_sp = all_preds[all_preds["split_eval"] == split_eval]
        for fam, kind, fs_name in fixed_specs:
            sub = sub_sp[
                (sub_sp["family"] == fam)
                & (sub_sp["kind"] == kind)
                & (sub_sp["fs"] == fs_name)
            ]
            piv = sub.pivot(index=eng.ID, columns="variant", values="pred")
            y_true = sub.drop_duplicates(eng.ID).set_index(eng.ID)["price"]
            y_true = y_true.loc[piv.index]
            for v_a, v_b in pairs:
                err_a = np.abs(y_true - piv[v_a])
                err_b = np.abs(y_true - piv[v_b])
                diff = err_b - err_a
                stat = wilcoxon(err_a, err_b, zero_method="wilcox")
                rows.append(
                    {
                        "split_eval": split_eval,
                        "family": fam,
                        "kind": kind,
                        "fs": fs_name,
                        "baseline": v_a,
                        "candidate": v_b,
                        "mae_base": float(err_a.mean()),
                        "mae_cand": float(err_b.mean()),
                        "delta_mae": float(diff.mean()),
                        "wilcoxon_p": float(stat.pvalue),
                    }
                )
    return pd.DataFrame(rows)


def generate_comparison_plots(cov_df, all_winners):
    """Vẽ biểu đồ phủ điền khuyết và đối chứng Test MAE theo 4 biến thể."""
    cov_plot = cov_df.set_index("column")[
        ["regex_filled", "llm_filled", "llm_extra_over_regex"]
    ].rename(
        columns={
            "regex_filled": "Regex đơn lẻ",
            "llm_filled": "Qwen3.5-9B (LLM)",
            "llm_extra_over_regex": "LLM bổ sung thêm ngoài Regex",
        }
    )
    ax1 = cov_plot.plot.bar(figsize=(9.5, 4.8), rot=15)
    ax1.set_title("Số ô khuyết khôi phục thêm theo nguồn (1.818 mẫu)")
    ax1.set_xlabel("Trường thông tin cấu trúc")
    ax1.set_ylabel("Số lượng bản ghi khôi phục")
    ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "imputation_coverage_comparison.png", dpi=180)
    plt.close()

    piv = all_winners.pivot(
        index="family", columns="variant", values="mae_test"
    ).loc[eng.FAMILIES]
    ax2 = piv.plot.bar(figsize=(10.5, 5.2), rot=12)
    ax2.set_title("So sánh Hold-out Test MAE (tỷ VNĐ) của 5 họ mô hình")
    ax2.set_xlabel("Họ mô hình")
    ax2.set_ylabel("Test MAE (tỷ VNĐ) - Thấp hơn là tốt hơn")
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ablation_test_mae_comparison.png", dpi=180)
    plt.close()


def main():
    """Chạy toàn bộ thí nghiệm đối chứng và xuất bảng + biểu đồ."""
    sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lock = json.loads(
        (DELIVERY_DIR / "results" / "selection.json").read_text("utf-8")
    )
    degree_best = int(lock["degree"])
    remove_cols = list(lock["remove"])

    rows, raw_all, q35_all = load_base_tables()
    variants, cov_df = build_variant_dataframes(rows, raw_all, q35_all)
    cov_df.to_csv(
        OUT_DIR / "imputation_coverage.csv", index=False, encoding="utf-8-sig"
    )

    oof_list, test_list, comp_list, win_list = [], [], [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for v_name in VARIANTS:
            print(f"[*] Running variant: {v_name} ...", flush=True)
            oof_p, test_p, comp_df, win_df = evaluate_variant(
                variants[v_name], v_name, degree_best, remove_cols
            )
            oof_list.append(oof_p)
            test_list.append(test_p)
            comp_list.append(comp_df)
            win_list.append(win_df)

    all_preds = pd.concat(oof_list + test_list, ignore_index=True)
    all_comp = pd.concat(comp_list, ignore_index=True)
    all_winners = pd.concat(win_list, ignore_index=True)
    wilcox_df = run_wilcoxon_vs_baselines(all_preds, all_winners)

    all_comp.to_csv(
        OUT_DIR / "comparison_20_by_variant.csv",
        index=False,
        encoding="utf-8-sig",
    )
    all_winners.to_csv(
        OUT_DIR / "winners_by_variant.csv",
        index=False,
        encoding="utf-8-sig",
    )
    wilcox_df.to_csv(
        OUT_DIR / "wilcoxon_paired_tests.csv",
        index=False,
        encoding="utf-8-sig",
    )
    generate_comparison_plots(cov_df, all_winners)

    print("\n=== WINNERS BY VARIANT (Test MAE & R2) ===")
    cols_show = [
        "variant",
        "family",
        "kind",
        "fs",
        "mae_cv",
        "mae_test",
        "r2_test",
        "r2_log_test",
        "tail_mae_test",
    ]
    print(all_winners[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
