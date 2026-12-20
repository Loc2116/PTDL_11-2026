"""Trích xuất đặc trưng không gian vi mô cho dữ liệu BĐS."""

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor,
)

from spatial_geo_utils import (  # noqa: F401
    CBD_BEN_THANH,
    DATASDS_FLOOD_URL,
    DATASDS_WATER_URL,
    EARTH_RADIUS_KM,
    HCMC_BBOX,
    OPEN_METEO_URL,
    OPENTOPO_URL,
    OSRM_TABLE_URL,
    OVERPASS_URLS,
    _classify_osm_highway,
    _elements_to_coords,
    _extract_wkb_coords_recursive,
    _gpkg_wkb_offset,
    _parse_vn_float,
    _parse_wkb_point,
    download_file_cached,
    fetch_overpass_cached,
    haversine_km,
    to_local_meters,
    vn2000_tm3_to_wgs84,
)
from spatial_poi_features import (  # noqa: F401
    add_cbd_features,
    add_flood_and_elevation_features,
    add_transit_and_heritage_features,
)


def load_and_drop_invalid_coords(clean_path, raw_path):
    """Đọc clean_listings và loại bỏ các dòng tọa độ Hà Nội."""
    df_clean = pd.read_csv(clean_path, encoding="utf-8-sig")
    df_raw = pd.read_csv(raw_path, encoding="utf-8-sig")
    mask_hn = df_raw["Latitude"] > 12.0
    ma_tin_hn = set(
        df_raw.loc[mask_hn, "Mã tin"].dropna().astype("int64")
    )
    df = df_clean[~df_clean["Mã tin"].isin(ma_tin_hn)].copy()
    df.reset_index(drop=True, inplace=True)
    return df, len(df_clean) - len(df)


def enrich_dimensions_from_text(df_in):
    """Khôi phục Mặt tiền/Đường vào và tạo cờ vỉa hè/hẻm xe hơi."""
    df = df_in.copy()
    text = (
        df["Tiêu đề"].fillna("") + " " + df["Mô tả"].fillna("")
    ).str.lower()

    # Bước 1: Tạo cờ vỉa hè và hẻm xe hơi từ Tiêu đề + Mô tả
    df["co_via_he"] = text.str.contains(
        r"vỉa hè|via he|lề đường", regex=True
    ).astype(int)
    df["hem_xe_hoi"] = text.str.contains(
        r"hẻm xe hơi|xe tải|xe hơi tránh|hẻm nhựa|ô tô|oto|\bhxh\b",
        regex=True,
    ).astype(int)

    df["mat_tien_source"] = np.where(
        df["mat_tien_m_missing"] == 0, "original", "median"
    )
    df["duong_vao_source"] = np.where(
        df["duong_vao_m_missing"] == 0, "original", "median"
    )

    # Bước 2: Khôi phục mặt tiền cho các dòng missing gốc
    pat_mt = re.compile(
        r"(?:mặt\s*tiền|bề\s*ngang|ngang)\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*m\b"
    )
    pat_dim = re.compile(
        r"\b(\d+(?:[.,]\d+)?)\s*[xX×]\s*(\d+(?:[.,]\d+)?)\b"
    )
    for idx in df.index[df["mat_tien_m_missing"] == 1]:
        t = text.at[idx]
        val = np.nan
        m1 = pat_mt.search(t)
        if m1:
            cand = _parse_vn_float(m1.group(1))
            if 2.0 <= cand <= 62.0:
                val = cand
        if pd.isna(val):
            area = df.at[idx, "dien_tich_m2"]
            for m2 in pat_dim.finditer(t):
                a = _parse_vn_float(m2.group(1))
                b = _parse_vn_float(m2.group(2))
                if 2.0 <= a <= 62.0 and 4.0 <= b <= 150.0:
                    ratio = (a * b) / max(area, 1.0)
                    if 0.35 <= ratio <= 2.8:
                        val = a
                        break
        if pd.notna(val):
            df.at[idx, "mat_tien_m"] = val
            df.at[idx, "mat_tien_source"] = "regex"

    # Bước 3: Khôi phục đường vào (lọc bẫy "cách mặt tiền")
    pat_trap = re.compile(
        r"(?:cách|ra)\s+(?:mặt\s*tiền|đường\s*chính|hẻm)\s+\d+(?:[.,]\d+)?\s*m"
    )
    pat_dv = re.compile(
        r"(?:hẻm|đường\s*trước\s*nhà|đường\s*nhựa|đường|lộ\s*giới)"
        r"\s*(?:rộng|xe\s*hơi)?\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*m\b"
    )
    for idx in df.index[df["duong_vao_m_missing"] == 1]:
        cleaned = pat_trap.sub(" ", text.at[idx])
        m_dv = pat_dv.search(cleaned)
        if m_dv:
            cand = _parse_vn_float(m_dv.group(1))
            if 1.0 <= cand <= 62.0:
                df.at[idx, "duong_vao_m"] = cand
                df.at[idx, "duong_vao_source"] = "regex"

    # Bước 4: Cập nhật median cho các dòng vẫn thiếu trên tập sạch
    for col, src_col in [
        ("mat_tien_m", "mat_tien_source"),
        ("duong_vao_m", "duong_vao_source"),
    ]:
        known = df[src_col] != "median"
        med_map = df.loc[known].groupby("loai_bds")[col].median()
        global_med = df.loc[known, col].median()
        still_med = df[src_col] == "median"
        df.loc[still_med, col] = (
            df.loc[still_med, "loai_bds"].map(med_map).fillna(global_med)
        )

    return df


def add_osm_road_features(df, cache_dir):
    """Tính khoảng cách đường trục chính và cấp đường gần nhất."""
    pts_df = to_local_meters(df["Latitude"], df["Longitude"])
    s, w, n, e = HCMC_BBOX

    # Bước 1: Tải đường trục chính (4 phần tư, out tags center)
    mid_lat = (s + n) / 2.0
    mid_lon = (w + e) / 2.0
    quads = [
        (s, w, mid_lat, mid_lon),
        (s, mid_lon, mid_lat, e),
        (mid_lat, w, n, mid_lon),
        (mid_lat, mid_lon, n, e),
    ]
    maj_verts = []
    maj_tiers = []
    maj_re = "^(motorway|trunk|primary|secondary|tertiary)$"
    for qi, (qs, qw, qn, qe) in enumerate(quads):
        q_str = (
            f'[out:json][timeout:45];way["highway"~"{maj_re}"]'
            f'({qs},{qw},{qn},{qe});out tags center;'
        )
        q_file = cache_dir / f"osm_maj_center_q{qi}.json"
        was_cached = q_file.exists()
        q_data = fetch_overpass_cached(q_str, q_file, timeout=55)
        for el in q_data.get("elements", []):
            ctr = el.get("center")
            if not ctr:
                continue
            hw = el.get("tags", {}).get("highway", "")
            maj_verts.append((ctr["lat"], ctr["lon"]))
            maj_tiers.append(_classify_osm_highway(hw))
        if not was_cached:
            time.sleep(2.5)

    maj_arr = np.asarray(maj_verts, dtype=float)
    maj_tree = cKDTree(to_local_meters(maj_arr[:, 0], maj_arr[:, 1]))
    d_maj, idx_maj = maj_tree.query(pts_df, k=1)
    df["dist_major_road_m"] = np.round(d_maj, 1)

    # Bước 2: Tải đường nội bộ theo ô lưới 0.12 độ (14 ô)
    local_cache = cache_dir / "osm_local_roads_points.json"
    if local_cache.exists():
        with open(local_cache, "r", encoding="utf-8") as f:
            loc_payload = json.load(f)
        loc_verts = loc_payload["verts"]
        loc_tiers = loc_payload["tiers"]
    else:
        step = 0.12
        tiles = sorted(
            {
                (
                    round(math.floor(la / step) * step, 2),
                    round(math.floor(lo / step) * step, 2),
                )
                for la, lo in zip(df["Latitude"], df["Longitude"])
            }
        )
        loc_verts = []
        loc_tiers = []
        loc_re = "^(residential|service|unclassified|living_street)$"
        print(f"Đang tải đường nội bộ OSM cho {len(tiles)} ô lưới...")
        for ti, (ts, tw) in enumerate(tiles):
            tn = round(ts + step, 2)
            te = round(tw + step, 2)
            q_tile = (
                f'[out:json][timeout:45];way["highway"~"{loc_re}"]'
                f'({ts},{tw},{tn},{te});out tags center;'
            )
            t_file = cache_dir / f"osm_loc_tile_{ti}.json"
            was_cached = t_file.exists()
            t_data = fetch_overpass_cached(q_tile, t_file, timeout=55)
            for el in t_data.get("elements", []):
                ctr = el.get("center")
                if not ctr:
                    continue
                hw = el.get("tags", {}).get("highway", "")
                loc_verts.append([ctr["lat"], ctr["lon"]])
                loc_tiers.append(_classify_osm_highway(hw))
            if not was_cached:
                time.sleep(2.5)
        with open(local_cache, "w", encoding="utf-8") as f:
            json.dump(
                {"verts": loc_verts, "tiers": loc_tiers},
                f,
                ensure_ascii=False,
            )

    loc_arr = np.asarray(loc_verts, dtype=float)
    loc_tree = cKDTree(to_local_meters(loc_arr[:, 0], loc_arr[:, 1]))
    d_loc, idx_loc = loc_tree.query(pts_df, k=1)

    tiers_out = []
    for i in range(len(df)):
        if d_maj[i] <= 100.0 and d_maj[i] <= d_loc[i]:
            tiers_out.append(maj_tiers[idx_maj[i]])
        elif d_loc[i] <= 100.0:
            tiers_out.append(loc_tiers[idx_loc[i]])
        else:
            tiers_out.append("Chưa xác định (>100m)")
    df["osm_road_tier"] = tiers_out
    print(
        f"OSM Roads: {len(maj_arr)} tâm trục chính, "
        f"{len(loc_arr)} tâm đường nội bộ"
    )
    return df


def check_multicollinearity(df):
    """In tương quan với Log_gia_ty, cặp |r| > 0.70 và bảng VIF."""
    num_cols = [
        "dien_tich_m2",
        "mat_tien_m",
        "duong_vao_m",
        "so_phong_ngu",
        "so_wc",
        "so_tang",
        "loai_tin_ord",
        "co_via_he",
        "hem_xe_hoi",
        "dist_cbd_km",
        "dist_cbd_road_km",
        "duration_cbd_min",
        "dist_metro_km",
        "metro_proximity_2km",
        "dist_bus_m",
        "bus_stops_500m",
        "dist_heritage_km",
        "heritage_count_1km",
        "dist_chronic_flood_m",
        "flood_score_1km",
        "dist_water_m",
        "elevation_m",
        "dist_major_road_m",
    ]
    y_log = np.log1p(df["gia_ty"])
    corr_y = df[num_cols].apply(lambda s: s.corr(y_log)).sort_values()
    print("\n=== TƯƠNG QUAN PEARSON VỚI log1p(gia_ty) ===")
    for col, val in corr_y.items():
        print(f"  {col:24s}: {val:+.4f}")

    corr_mat = df[num_cols].corr().abs()
    print("\n=== CẶP ĐẶC TRƯNG TƯƠNG QUAN CAO (|r| > 0.70) ===")
    found_pair = False
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            r_val = corr_mat.iloc[i, j]
            if r_val > 0.70:
                found_pair = True
                print(f"  {num_cols[i]} <-> {num_cols[j]}: |r|={r_val:.4f}")
    if not found_pair:
        print("  Không có cặp nào vượt 0.70.")

    # Tính VIF cho tập đầy đủ và tập gọn tránh trùng CBD/Metro
    for title, cols_vif in [
        ("VIF TOÀN BỘ BIẾN SỐ (CÓ THỂ TRÙNG CBD/ROAD/METRO)", num_cols),
        (
            "VIF TẬP ĐỀ XUẤT CHO HỒI QUY (GIỮ dist_cbd_road_km, "
            "metro_proximity_2km)",
            [
                c
                for c in num_cols
                if c
                not in {
                    "dist_cbd_km",
                    "duration_cbd_min",
                    "dist_metro_km",
                }
            ],
        ),
    ]:
        x_mat = df[cols_vif].astype(float).copy()
        x_mat.insert(0, "const", 1.0)
        arr = x_mat.to_numpy()
        vifs = []
        for k in range(1, len(x_mat.columns)):
            vifs.append(
                (x_mat.columns[k], variance_inflation_factor(arr, k))
            )
        vifs.sort(key=lambda t: t[1], reverse=True)
        print(f"\n=== {title} ===")
        for name, v in vifs:
            flag = " [VIF>10]" if v > 10 else (" [VIF>5]" if v > 5 else "")
            print(f"  {name:24s}: {v:8.2f}{flag}")


def main():
    """Chạy toàn bộ pipeline tạo đặc trưng không gian PTDL_11-2026."""
    sys.stdout.reconfigure(encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[2]
    clean_path = repo_root / "data" / "processed" / "clean_listings.csv"
    raw_path = repo_root / "data" / "raw" / "raw_listings.csv"
    cache_dir = repo_root / "data" / "external"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = repo_root / "data" / "processed" / "clean_listings_spatial.csv"

    # Bước 1: Đọc dữ liệu và loại bỏ dòng tọa độ lỗi Hà Nội
    df, dropped_hn = load_and_drop_invalid_coords(clean_path, raw_path)
    print(f"Đã loại {dropped_hn} dòng tọa độ Hà Nội; còn {len(df)} dòng.")

    # Bước 2: Khôi phục Mặt tiền/Đường vào từ Tiêu đề + Mô tả
    df = enrich_dimensions_from_text(df)
    mt_rx = int((df["mat_tien_source"] == "regex").sum())
    dv_rx = int((df["duong_vao_source"] == "regex").sum())
    print(
        f"Regex text: khôi phục {mt_rx} Mặt tiền, {dv_rx} Đường vào; "
        f"co_via_he={int(df['co_via_he'].sum())}, "
        f"hem_xe_hoi={int(df['hem_xe_hoi'].sum())}"
    )

    # Bước 3: Khoảng cách CBD Chợ Bến Thành (Haversine + OSRM)
    df = add_cbd_features(df, cache_dir)

    # Bước 4: Metro số 1 (14 ga), trạm xe buýt và di tích lịch sử
    df = add_transit_and_heritage_features(df, cache_dir)

    # Bước 5: Vùng ngập lụt (DataSuds), sông/kênh và cao độ DEM
    df = add_flood_and_elevation_features(df, cache_dir)

    # Bước 6: Cấp đường OSM highway và khoảng cách trục đường lớn
    df = add_osm_road_features(df, cache_dir)

    # Bước 7: Xuất kết quả và kiểm tra đa cộng tuyến (VIF)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nĐã xuất {out_path} ({df.shape[0]} dòng x {df.shape[1]} cột)")
    check_multicollinearity(df)


if __name__ == "__main__":
    main()
