"""Trích xuất đặc trưng không gian vi mô cho dữ liệu BĐS."""

import json
import math
import os
import re
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor,
)


CBD_BEN_THANH = (10.7725, 106.6980)
HCMC_BBOX = (10.38, 106.48, 11.05, 107.12)
OVERPASS_URLS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]
OSRM_TABLE_URL = "https://router.project-osrm.org/table/v1/driving"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/elevation"
OPENTOPO_URL = "https://api.opentopodata.org/v1/srtm30m"
DATASDS_FLOOD_URL = "https://dataverse.ird.fr/api/access/datafile/50143"
DATASDS_WATER_URL = "https://dataverse.ird.fr/api/access/datafile/50145"
EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Tính khoảng cách Haversine (km) giữa các tọa độ WGS84."""
    r_lat1 = np.radians(lat1)
    r_lon1 = np.radians(lon1)
    r_lat2 = np.radians(lat2)
    r_lon2 = np.radians(lon2)
    dlat = r_lat2 - r_lat1
    dlon = r_lon2 - r_lon1
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(r_lat1) * np.cos(r_lat2) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def to_local_meters(lat, lon, ref_lat=10.7725, ref_lon=106.6980):
    """Chiếu tọa độ WGS84 sang mét phẳng cục bộ quanh TP.HCM."""
    m_per_deg_lat = 110574.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(ref_lat))
    x = (np.asarray(lon, dtype=float) - ref_lon) * m_per_deg_lon
    y = (np.asarray(lat, dtype=float) - ref_lat) * m_per_deg_lat
    return np.column_stack([x, y])


def vn2000_tm3_to_wgs84(easting, northing, lon0_deg=105.75, k0=0.9999):
    """Đổi tọa độ phẳng VN-2000 TM-3 (EPSG:9210) sang WGS84 (lat, lon)."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = 2.0 * f - f * f
    ep2 = e2 / (1.0 - e2)
    sq = math.sqrt(1.0 - e2)
    e1 = (1.0 - sq) / (1.0 + sq)
    x = easting - 500000.0
    mu = (northing / k0) / (
        a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0)
    )
    phi1 = (
        mu
        + (1.5 * e1 - 27.0 * e1**3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * math.sin(8.0 * mu)
    )
    sp, cp, tp = math.sin(phi1), math.cos(phi1), math.tan(phi1)
    n1 = a / math.sqrt(1.0 - e2 * sp**2)
    t1 = tp**2
    c1 = ep2 * cp**2
    r1 = a * (1.0 - e2) / ((1.0 - e2 * sp**2) ** 1.5)
    d = x / (n1 * k0)
    lat = phi1 - (n1 * tp / r1) * (
        d**2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1**2 - 9.0 * ep2)
        * d**4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1**2 - 252.0 * ep2)
        * d**6 / 720.0
    )
    lon = math.radians(lon0_deg) + (
        d
        - (1.0 + 2.0 * t1 + c1) * d**3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1**2 + 8.0 * ep2 + 24.0 * t1**2)
        * d**5 / 120.0
    ) / cp
    return math.degrees(lat), math.degrees(lon)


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


def _parse_vn_float(token):
    """Chuyển chuỗi số kiểu Việt Nam sang float."""
    return float(token.replace(",", "."))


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

    # Bước 4: Cập nhật lại median cho các dòng vẫn thiếu trên tập sạch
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


def fetch_overpass_cached(query, cache_path, timeout=50):
    """Truy vấn Overpass API (có fallback mirror) và lưu cache JSON."""
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    last_err = None
    for _ in range(2):
        for ep in OVERPASS_URLS:
            try:
                resp = requests.post(
                    ep,
                    data={"data": query},
                    headers={"User-Agent": "DS111-Spatial/1.0"},
                    timeout=timeout,
                )
                resp.raise_for_status()
                ctype = resp.headers.get("Content-Type", "")
                is_json = resp.text.lstrip().startswith("{")
                if "json" not in ctype and not is_json:
                    raise ValueError(f"Non-JSON response ({ctype})")
                data = resp.json()
                if "elements" not in data:
                    raise ValueError("Missing 'elements' in Overpass JSON")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
                return data
            except Exception as err:
                last_err = err
                time.sleep(1.5)
    raise RuntimeError(f"Overpass thất bại ({cache_path.name}): {last_err}")


def download_file_cached(url, cache_path, timeout=45):
    """Tải tệp nhị phân một lần về thư mục cache nếu chưa có."""
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(
        url, headers={"User-Agent": "DS111-Spatial/1.0"}, timeout=timeout
    )
    resp.raise_for_status()
    cache_path.write_bytes(resp.content)
    return cache_path


def add_cbd_features(df, cache_dir):
    """Tính khoảng cách Haversine và đường bộ OSRM tới Chợ Bến Thành."""
    lat = df["Latitude"].to_numpy()
    lon = df["Longitude"].to_numpy()
    cbd_lat, cbd_lon = CBD_BEN_THANH
    dist_km = haversine_km(lat, lon, cbd_lat, cbd_lon)
    df["dist_cbd_km"] = np.round(dist_km, 4)
    df["log_dist_cbd"] = np.round(np.log1p(dist_km), 4)

    cache_path = cache_dir / "osrm_cbd_cache.csv"
    cached = {}
    if cache_path.exists():
        c_df = pd.read_csv(cache_path)
        for row in c_df.itertuples(index=False):
            cached[int(row.ma_tin)] = (row.road_km, row.dur_min)

    missing_idx = [
        i for i in df.index if int(df.at[i, "Mã tin"]) not in cached
    ]
    batch_size = 80
    for start in range(0, len(missing_idx), batch_size):
        chunk = missing_idx[start:start + batch_size]
        coords = [f"{cbd_lon:.6f},{cbd_lat:.6f}"]
        for i in chunk:
            lo_i = df.at[i, "Longitude"]
            la_i = df.at[i, "Latitude"]
            coords.append(f"{lo_i:.6f},{la_i:.6f}")
        url = (
            f"{OSRM_TABLE_URL}/{';'.join(coords)}"
            f"?destinations=0&annotations=distance,duration"
        )
        try:
            r = requests.get(
                url, headers={"User-Agent": "DS111-Spatial/1.0"}, timeout=20
            )
            r.raise_for_status()
            res = r.json()
            dists = res.get("distances", [])
            durs = res.get("durations", [])
            for pos, idx in enumerate(chunk):
                mt = int(df.at[idx, "Mã tin"])
                d_val = dists[pos + 1][0] if len(dists) > pos + 1 else None
                t_val = durs[pos + 1][0] if len(durs) > pos + 1 else None
                if d_val is not None and t_val is not None:
                    cached[mt] = (d_val / 1000.0, t_val / 60.0)
        except Exception:
            pass
        time.sleep(0.2)

    if cached:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [(k, v[0], v[1]) for k, v in cached.items()],
            columns=["ma_tin", "road_km", "dur_min"],
        ).to_csv(cache_path, index=False)

    road_km = []
    dur_min = []
    osrm_fallback = 0
    for i in df.index:
        mt = int(df.at[i, "Mã tin"])
        if mt in cached:
            road_km.append(round(cached[mt][0], 4))
            dur_min.append(round(cached[mt][1], 2))
        else:
            est_km = df.at[i, "dist_cbd_km"] * 1.25
            road_km.append(round(est_km, 4))
            dur_min.append(round(est_km / 25.0 * 60.0, 2))
            osrm_fallback += 1

    df["dist_cbd_road_km"] = road_km
    df["duration_cbd_min"] = dur_min
    print(f"OSRM CBD: {len(df) - osrm_fallback}/{len(df)} OK, "
          f"fallback={osrm_fallback}")
    return df


def _elements_to_coords(elements):
    """Trích tọa độ (lat, lon) từ node/way/relation Overpass."""
    pts = []
    for e in elements:
        lat = e.get("lat") or e.get("center", {}).get("lat")
        lon = e.get("lon") or e.get("center", {}).get("lon")
        if lat is not None and lon is not None:
            pts.append((float(lat), float(lon)))
    return np.asarray(pts, dtype=float)


def add_transit_and_heritage_features(df, cache_dir):
    """Thêm đặc trưng khoảng cách tới Metro Line 1, Bus và Di tích."""
    s, w, n, e = HCMC_BBOX
    bbox = f"{s},{w},{n},{e}"
    pts_df = to_local_meters(df["Latitude"], df["Longitude"])

    # Bước 1: 14 ga Tuyến Metro số 1 đang hoạt động
    m_bbox = "10.76,106.69,10.89,106.83"
    q_metro = (
        f'[out:json][timeout:30];('
        f'node["station"="subway"]'
        f'["network"="Ho Chi Minh City Metro"]({m_bbox});'
        f'way["station"="subway"]'
        f'["network"="Ho Chi Minh City Metro"]({m_bbox});'
        f');out center;'
    )
    m_data = fetch_overpass_cached(
        q_metro, cache_dir / "osm_metro_active.json"
    )
    m_pts = _elements_to_coords(m_data.get("elements", []))
    d_metro = haversine_km(
        df["Latitude"].to_numpy()[:, None],
        df["Longitude"].to_numpy()[:, None],
        m_pts[None, :, 0],
        m_pts[None, :, 1],
    ).min(axis=1)
    df["dist_metro_km"] = np.round(d_metro, 4)
    df["near_metro_2km"] = (d_metro <= 2.0).astype(int)
    df["metro_proximity_2km"] = np.round(np.maximum(0.0, 2.0 - d_metro), 4)

    # Bước 2: Trạm xe buýt (cKDTree mét phẳng)
    q_bus = (
        f'[out:json][timeout:25];'
        f'node["highway"="bus_stop"]({bbox});out body;'
    )
    b_data = fetch_overpass_cached(q_bus, cache_dir / "osm_bus_stops.json")
    b_pts = _elements_to_coords(b_data.get("elements", []))
    b_tree = cKDTree(to_local_meters(b_pts[:, 0], b_pts[:, 1]))
    d_bus, _ = b_tree.query(pts_df, k=1)
    cnt_bus = b_tree.query_ball_point(pts_df, r=500.0)
    df["dist_bus_m"] = np.round(d_bus, 1)
    df["bus_stops_500m"] = [len(c) for c in cnt_bus]

    # Bước 3: Di tích lịch sử / bảo tàng (lọc trùng tọa độ < 30m)
    q_her = (
        f'[out:json][timeout:30];('
        f'node["historic"]({bbox});way["historic"]({bbox});'
        f'relation["historic"]({bbox});node["heritage"]({bbox});'
        f'way["heritage"]({bbox});node["tourism"="museum"]({bbox});'
        f'way["tourism"="museum"]({bbox}););out center;'
    )
    h_data = fetch_overpass_cached(q_her, cache_dir / "osm_heritage.json")
    seen_ids = set()
    uniq_els = []
    for el in h_data.get("elements", []):
        key = (el.get("type"), el.get("id"))
        if key not in seen_ids:
            seen_ids.add(key)
            uniq_els.append(el)
    h_raw = _elements_to_coords(uniq_els)
    h_m = to_local_meters(h_raw[:, 0], h_raw[:, 1])
    keep = []
    for idx_h in range(len(h_m)):
        if not keep:
            keep.append(idx_h)
        else:
            d2 = np.linalg.norm(h_m[keep] - h_m[idx_h], axis=1)
            if d2.min() >= 30.0:
                keep.append(idx_h)
    h_pts = h_raw[keep]
    h_tree = cKDTree(h_m[keep])
    d_her_m, _ = h_tree.query(pts_df, k=1)
    cnt_her = h_tree.query_ball_point(pts_df, r=1000.0)
    df["dist_heritage_km"] = np.round(d_her_m / 1000.0, 4)
    df["heritage_count_1km"] = [len(c) for c in cnt_her]
    print(
        f"Transit & Heritage: {len(m_pts)} ga Metro, "
        f"{len(b_pts)} trạm bus, {len(h_pts)} di tích"
    )
    return df


def _gpkg_wkb_offset(blob):
    """Tìm vị trí bắt đầu chuẩn WKB bên trong header GeoPackage."""
    if blob is None or len(blob) < 8 or blob[:2] != b"GP":
        return None
    flags = blob[3]
    env_ind = (flags >> 1) & 0x07
    env_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    return 8 + env_sizes.get(env_ind, 0)


def _parse_wkb_point(blob):
    """Giải mã tọa độ (lon, lat) từ GeoPackage Point WKB."""
    off = _gpkg_wkb_offset(blob)
    if off is None or len(blob) < off + 21:
        return None
    endian = "<" if blob[off] == 1 else ">"
    gtype = struct.unpack(endian + "I", blob[off + 1:off + 5])[0] & 0xFF
    if gtype != 1:
        return None
    x, y = struct.unpack(endian + "dd", blob[off + 5:off + 21])
    return y, x


def _extract_wkb_coords_recursive(buf, pos, coords_out):
    """Đọc đệ quy toàn bộ đỉnh tọa độ từ WKB Polygon/MultiPolygon."""
    endian = "<" if buf[pos] == 1 else ">"
    gtype = struct.unpack(endian + "I", buf[pos + 1:pos + 5])[0] & 0xFF
    pos += 5
    if gtype == 1:
        x, y = struct.unpack(endian + "dd", buf[pos:pos + 16])
        coords_out.append((y, x))
        return pos + 16
    if gtype == 2:
        n_pts = struct.unpack(endian + "I", buf[pos:pos + 4])[0]
        pos += 4
        for _ in range(n_pts):
            x, y = struct.unpack(endian + "dd", buf[pos:pos + 16])
            coords_out.append((y, x))
            pos += 16
        return pos
    if gtype == 3:
        n_rings = struct.unpack(endian + "I", buf[pos:pos + 4])[0]
        pos += 4
        for _ in range(n_rings):
            n_pts = struct.unpack(endian + "I", buf[pos:pos + 4])[0]
            pos += 4
            for _ in range(n_pts):
                x, y = struct.unpack(endian + "dd", buf[pos:pos + 16])
                coords_out.append((y, x))
                pos += 16
        return pos
    if gtype in (4, 5, 6, 7):
        n_sub = struct.unpack(endian + "I", buf[pos:pos + 4])[0]
        pos += 4
        for _ in range(n_sub):
            pos = _extract_wkb_coords_recursive(buf, pos, coords_out)
        return pos
    return len(buf)


def add_flood_and_elevation_features(df, cache_dir):
    """Thêm đặc trưng ngập lụt (DataSuds), sông/kênh và cao độ DEM."""
    pts_df = to_local_meters(df["Latitude"], df["Longitude"])

    # Bước 1: Đọc DataSuds HCMC_Floods_BDD.gpkg (425 quan sát ngập)
    flood_gpkg = download_file_cached(
        DATASDS_FLOOD_URL, cache_dir / "HCMC_Floods_BDD.gpkg"
    )
    con = sqlite3.connect(flood_gpkg)
    rows = con.execute(
        "SELECT Shape, Location_name, Water_height_max_cm "
        "FROM Flood_event_locations"
    ).fetchall()
    con.close()

    loc_counts = {}
    for _, loc, _ in rows:
        if loc:
            loc_counts[loc] = loc_counts.get(loc, 0) + 1

    all_pts = []
    all_weights = []
    chronic_pts = []
    for blob, loc, depth in rows:
        pt = _parse_wkb_point(blob)
        if pt is None:
            continue
        py, px = pt
        if abs(px) > 180.0 or abs(py) > 90.0:
            py, px = vn2000_tm3_to_wgs84(px, py)
        pt = (py, px)
        w = float(depth) / 30.0 if depth is not None else 1.0
        w = max(0.5, min(w, 3.0))
        all_pts.append(pt)
        all_weights.append(w)
        if loc and loc_counts.get(loc, 0) >= 2:
            chronic_pts.append(pt)

    all_pts_arr = np.asarray(all_pts, dtype=float)
    chronic_arr = np.asarray(chronic_pts, dtype=float)
    w_arr = np.asarray(all_weights, dtype=float)

    chronic_tree = cKDTree(
        to_local_meters(chronic_arr[:, 0], chronic_arr[:, 1])
    )
    d_chronic, _ = chronic_tree.query(pts_df, k=1)
    df["dist_chronic_flood_m"] = np.round(d_chronic, 1)

    all_tree = cKDTree(
        to_local_meters(all_pts_arr[:, 0], all_pts_arr[:, 1])
    )
    neighbors = all_tree.query_ball_point(pts_df, r=1000.0)
    df["flood_score_1km"] = [
        round(float(w_arr[idxs].sum()), 2) if idxs else 0.0
        for idxs in neighbors
    ]

    # Bước 2: Đọc DataSuds HCMC_water.gpkg (sông/kênh gần nhất)
    water_gpkg = download_file_cached(
        DATASDS_WATER_URL, cache_dir / "HCMC_water.gpkg"
    )
    con_w = sqlite3.connect(water_gpkg)
    w_rows = con_w.execute(
        "SELECT Shape FROM Rivers__main_canals_and_water_bodies"
    ).fetchall()
    con_w.close()

    water_verts = []
    for (blob,) in w_rows:
        off = _gpkg_wkb_offset(blob)
        if off is not None:
            _extract_wkb_coords_recursive(blob, off, water_verts)
    w_arr_pts = np.asarray(water_verts, dtype=float)
    w_tree = cKDTree(to_local_meters(w_arr_pts[:, 0], w_arr_pts[:, 1]))
    d_water, _ = w_tree.query(pts_df, k=1)
    df["dist_water_m"] = np.round(d_water, 1)

    # Bước 3: Cao độ địa hình từ Open-Meteo Elevation API
    elev_cache = cache_dir / "elevation_cache.csv"
    elev_map = {}
    if elev_cache.exists():
        e_df = pd.read_csv(elev_cache)
        for r in e_df.itertuples(index=False):
            elev_map[int(r.ma_tin)] = r.elevation_m

    miss = [i for i in df.index if int(df.at[i, "Mã tin"]) not in elev_map]
    for start in range(0, len(miss), 100):
        chunk = miss[start:start + 100]
        lats = ",".join(f"{df.at[i, 'Latitude']:.6f}" for i in chunk)
        lons = ",".join(f"{df.at[i, 'Longitude']:.6f}" for i in chunk)
        vals = None
        for wait_s in (2.0, 5.0, 10.0):
            try:
                resp = requests.get(
                    OPEN_METEO_URL,
                    params={"latitude": lats, "longitude": lons},
                    headers={"User-Agent": "DS111-Spatial/1.0"},
                    timeout=20,
                )
                if resp.status_code == 429:
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                vals = resp.json().get("elevation", [])
                break
            except Exception:
                time.sleep(wait_s)
        if vals is None:
            locs = "|".join(
                f"{df.at[i, 'Latitude']:.6f},{df.at[i, 'Longitude']:.6f}"
                for i in chunk
            )
            r2 = requests.post(
                OPENTOPO_URL,
                json={"locations": locs},
                headers={"User-Agent": "DS111-Spatial/1.0"},
                timeout=25,
            )
            r2.raise_for_status()
            vals = [x.get("elevation") for x in r2.json().get("results", [])]
        for pos, idx in enumerate(chunk):
            if pos < len(vals) and vals[pos] is not None:
                elev_map[int(df.at[idx, "Mã tin"])] = float(vals[pos])
        elev_cache.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [(k, v) for k, v in elev_map.items()],
            columns=["ma_tin", "elevation_m"],
        ).to_csv(elev_cache, index=False)
        time.sleep(1.1)

    df["elevation_m"] = [
        elev_map.get(int(df.at[i, "Mã tin"]), np.nan) for i in df.index
    ]
    df["elevation_m"] = df["elevation_m"].fillna(df["elevation_m"].median())
    print(
        f"Flood & DEM: {len(all_pts_arr)} điểm ngập ({len(chronic_arr)} "
        f"lặp lại), {len(w_arr_pts)} đỉnh sông/kênh"
    )
    return df


def _classify_osm_highway(hw):
    """Gom nhóm tag highway trên OSM thành 4 bậc đường rõ nghĩa."""
    if hw in {"motorway", "trunk", "primary"}:
        return "Trục chính (trunk/primary)"
    if hw in {"secondary", "tertiary"}:
        return "Liên khu (secondary/tertiary)"
    if hw in {"residential", "living_street"}:
        return "Khu dân cư (residential)"
    return "Hẻm/Nội bộ (service/unclassified)"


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

    # Bước 2: Tải đường nội bộ theo ô lưới 0.12 độ (14 ô, out center)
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
                {"verts": loc_verts, "tiers": loc_tiers}, f, ensure_ascii=False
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
    repo_root = Path(__file__).resolve().parents[1]
    clean_path = repo_root / "data" / "processed" / "clean_listings.csv"
    raw_path = repo_root / "data" / "raw" / "raw_listings.csv"
    cache_dir = repo_root / "data" / "external"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = repo_root / "data" / "processed" / "clean_listings_spatial.csv"

    # Bước 1: Đọc dữ liệu và loại bỏ 22 dòng tọa độ lỗi Hà Nội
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

    # Bước 3: Khoảng cách CBD Chợ Bến Thành (Haversine + OSRM đường bộ)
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
