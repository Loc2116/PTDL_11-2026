"""Hằng số, phép chiếu tọa độ, cache API và parser hình học GIS."""

import json
import math
import struct
import time

import numpy as np
import requests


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
    """Đổi tọa độ phẳng VN-2000 TM-3 (EPSG:9210) sang WGS84."""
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
        * d**4
        / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1**2 - 252.0 * ep2)
        * d**6
        / 720.0
    )
    lon = math.radians(lon0_deg) + (
        d
        - (1.0 + 2.0 * t1 + c1) * d**3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1**2 + 8.0 * ep2 + 24.0 * t1**2)
        * d**5
        / 120.0
    ) / cp
    return math.degrees(lat), math.degrees(lon)


def _parse_vn_float(token):
    """Chuyển chuỗi số kiểu Việt Nam sang float."""
    return float(token.replace(",", "."))


def fetch_overpass_cached(query, cache_path, timeout=50):
    """Truy vấn Overpass API (fallback mirror) và lưu cache JSON."""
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


def _elements_to_coords(elements):
    """Trích tọa độ (lat, lon) từ node/way/relation Overpass."""
    pts = []
    for e in elements:
        lat = e.get("lat") or e.get("center", {}).get("lat")
        lon = e.get("lon") or e.get("center", {}).get("lon")
        if lat is not None and lon is not None:
            pts.append((float(lat), float(lon)))
    return np.asarray(pts, dtype=float)


def _gpkg_wkb_offset(blob):
    """Tìm vị trí bắt đầu chuẩn WKB bên trong header GeoPackage."""
    if blob is None or len(blob) < 8 or blob[:2] != b"GP":
        return None
    flags = blob[3]
    env_ind = (flags >> 1) & 0x07
    env_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    return 8 + env_sizes.get(env_ind, 0)


def _parse_wkb_point(blob):
    """Giải mã tọa độ (lat, lon) từ GeoPackage Point WKB."""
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


def _classify_osm_highway(hw):
    """Gom nhóm tag highway trên OSM thành 4 bậc đường rõ nghĩa."""
    if hw in {"motorway", "trunk", "primary"}:
        return "Trục chính (trunk/primary)"
    if hw in {"secondary", "tertiary"}:
        return "Liên khu (secondary/tertiary)"
    if hw in {"residential", "living_street"}:
        return "Khu dân cư (residential)"
    return "Hẻm/Nội bộ (service/unclassified)"

