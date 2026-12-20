"""Đặc trưng không gian theo POI: CBD, Metro, Bus, Di tích, Ngập."""

import sqlite3
import time

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from spatial_geo_utils import (
    CBD_BEN_THANH,
    DATASDS_FLOOD_URL,
    DATASDS_WATER_URL,
    HCMC_BBOX,
    OPEN_METEO_URL,
    OPENTOPO_URL,
    OSRM_TABLE_URL,
    _elements_to_coords,
    _extract_wkb_coords_recursive,
    _gpkg_wkb_offset,
    _parse_wkb_point,
    download_file_cached,
    fetch_overpass_cached,
    haversine_km,
    to_local_meters,
    vn2000_tm3_to_wgs84,
)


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
    print(
        f"OSRM CBD: {len(df) - osrm_fallback}/{len(df)} OK, "
        f"fallback={osrm_fallback}"
    )
    return df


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

