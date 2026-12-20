"""Khôi phục thông số bị thiếu từ Tiêu đề và Mô tả bằng regex."""

import math
import re

import numpy as np

# Bộ mẫu regex khôi phục giá trị thiếu từ Tiêu đề & Mô tả
PAT_TRAP_MT = re.compile(
    r"(?:cách|ra|tới|đến)\s+(?:mặt\s*tiền|\bmt\b)\s*"
    r"\d+(?:[.,]\d+)?\s*(?:m|mét)\b"
    r"|(?:mặt\s*tiền|\bmt\b)\s+(?:đường|hẻm|trước|sau)\s*"
    r"(?:rộng|lớn)?\s*\d+(?:[.,]\d+)?\s*(?:m|mét)\b"
)
PAT_MT_KW = re.compile(
    r"(?<!đường\s)(?<!hẻm\s)(?<!ngõ\s)(?<!lề\s)"
    r"(?:mặt\s*tiền|bề\s*ngang|ngang|\bmt\b)\s*"
    r"(?:nhà|đất|lớn|rộng|đẹp|chuẩn|vuông)?\s*[:=]?\s*"
    r"(\d+(?:[.,]\d+)?)\s*(?:m|mét)\b"
)
PAT_MT_DIM = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(?:m|mét)?\s*[x×*]\s*"
    r"(\d+(?:[.,]\d+)?)\s*(?:m|mét)?\b"
)
PAT_MT_RONG = re.compile(
    r"(?<!mở\s)(?<!đường\s)(?<!sá\s)(?<!hẻm\s)(?<!ngõ\s)"
    r"(?<!vỉa\s)(?<!lề\s)(?<!hành\s)(?<!nhựa\s)"
    r"\brộng\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*(?:m|mét)\b"
)

PAT_TRAP_DV = re.compile(
    r"(?:cách|ra|tới|đến)\s+(?:mặt\s*tiền\s+đường|mặt\s*tiền|\bmt\b|"
    r"đường(?:\s+[^\d,.\n]{1,25})?|hẻm|ngã\s*\w+)\s*"
    r"\d+(?:[.,]\d+)?\s*(?:m|mét)\b"
    r"|(?:cách|ra)\s+\d+(?:[.,]\d+)?\s*(?:m|mét)\b"
    r"|(?:dự\s*phóng|quy\s*hoạch|tương\s*lai|mở\s*rộng)\s+"
    r"(?:đường(?:\s+trước\s*nhà)?|mặt\s*đường)?\s*"
    r"\d+(?:[.,]\d+)?\s*(?:m|mét)\b"
)
PAT_DV_RULES = [
    (
        "hem_hxh_ngo",
        re.compile(
            r"(?:hẻm\s*(?:xe\s*hơi|xe\s*tải|ô\s*tô|oto|nhựa|"
            r"bê\s*tông|betong|bt|thông|hông|trước\s*nhà|rộng|lớn)?|"
            r"\b(?:hxh|ngõ)\b)\s*"
            r"(?:rộng|hơn|khoảng|tầm|trên|tới|gần)?\s*[:=]?\s*"
            r"(\d+(?:[.,]\d+)?)\s*(?:m|mét)\b"
        ),
    ),
    (
        "duong_lo_gioi",
        re.compile(
            r"(?:đường\s*(?:trước\s*nhà|nhựa|bê\s*tông|betong|"
            r"đôi|chính|lớn|rộng|hông|sá|mặt\s*tiền)?|lộ\s*giới|\blg\b)\s*"
            r"(?:rộng|hơn|khoảng|tầm|trên|tới|gần)?\s*[:=]?\s*"
            r"(\d+(?:[.,]\d+)?)\s*(?:m|mét)\b"
        ),
    ),
    (
        "duong_ten_rong",
        re.compile(
            r"\bđường\s+(?:[^,.\d\n]{1,25}\s+)?rộng\s*"
            r"(?:khoảng|tầm|hơn|trên)?\s*(\d+(?:[.,]\d+)?)\s*(?:m|mét)\b"
        ),
    ),
]

PAT_TANG_RULES = [
    (
        "tret_n_lau",
        re.compile(r"(?:1\s*)?trệt\s*(?:\+|và|,|\s)*(\d+)\s*lầu\b"),
    ),
    (
        "tret_n_lau_viet_tat",
        re.compile(r"\b1\s*t\s*[+,]?\s*(\d+)\s*l\b"),
    ),
    (
        "tret_lau_don",
        re.compile(r"\b(?:1\s*)?trệt\s*(?:\+|và|,)?\s*(?:1\s*)?lầu\b"),
    ),
    ("n_tang", re.compile(r"\b(\d+)\s*tầng\b")),
    ("n_lau", re.compile(r"\b(\d+)\s*lầu\b")),
    ("n_tam", re.compile(r"\b(\d+(?:[.,]5)?)\s*tấm\b")),
    ("cap_4_nha_tret", re.compile(r"\b(?:cấp\s*4|nhà\s*trệt)\b")),
]

PAT_PN_RULES = [
    (
        "pn_phong_ngu",
        re.compile(r"\b(\d+)\s*(?:pn|p\.?\s*ngủ|ph[oò]ng\s*ngủ|ngủ)\b"),
    ),
    (
        "phong_chdv_tong",
        re.compile(
            r"\b(\d+)\s*ph[oò]ng(?!\s*(?:tắm|vệ\s*sinh|khách|bếp|thờ|"
            r"ăn|giặt|kho|học|làm\s*việc|sinh\s*hoạt|karaoke|xông|máy))\b"
        ),
    ),
]

PAT_WC_RULES = [
    ("wc_toilet", re.compile(r"\b(\d+)\s*(?:wc|toilet|tolet)\b")),
    (
        "ve_sinh_phong_tam",
        re.compile(
            r"\b(\d+)\s*(?:nhà\s*vệ\s*sinh|phòng\s*vệ\s*sinh|"
            r"p\.?\s*vệ\s*sinh|vệ\s*sinh|phòng\s*tắm|nvs|vs)\b"
        ),
    ),
]


def _parse_decimal_vn(val):
    """Chuyển chuỗi số thập phân (dấu phẩy hoặc chấm) sang float."""
    try:
        return float(str(val).strip().replace(",", "."))
    except ValueError:
        return np.nan


def trich_xuat_mat_tien_text(text, area):
    """Trích xuất bề ngang mặt tiền (m) từ Tiêu đề/Mô tả."""
    cleaned = PAT_TRAP_MT.sub(" ", text)
    m_kw = PAT_MT_KW.search(cleaned)
    if m_kw:
        v = _parse_decimal_vn(m_kw.group(1))
        if 2.0 <= v <= 62.0:
            return v, "kw_mat_tien_ngang", m_kw.group(0).strip()
    for m_dim in PAT_MT_DIM.finditer(cleaned):
        a = _parse_decimal_vn(m_dim.group(1))
        b = _parse_decimal_vn(m_dim.group(2))
        if 2.0 <= a <= 62.0 and 4.0 <= b <= 150.0:
            ratio = (a * b) / max(area, 1.0)
            if 0.35 <= ratio <= 2.8:
                return a, "dim_nx_d", m_dim.group(0).strip()
    m_rg = PAT_MT_RONG.search(cleaned)
    if m_rg:
        v = _parse_decimal_vn(m_rg.group(1))
        if 2.0 <= v <= 62.0:
            return v, "kw_rong", m_rg.group(0).strip()
    return np.nan, None, None


def trich_xuat_duong_vao_text(text):
    """Trích xuất độ rộng đường/hẻm (m) từ Tiêu đề/Mô tả."""
    cleaned = PAT_TRAP_DV.sub(" ", text)
    for rule_name, pat in PAT_DV_RULES:
        m = pat.search(cleaned)
        if m:
            v = _parse_decimal_vn(m.group(1))
            if 1.0 <= v <= 62.0:
                return v, rule_name, m.group(0).strip()
    return np.nan, None, None


def trich_xuat_so_tang_text(text):
    """Trích xuất số tầng (trệt + N lầu, tầng, cấp 4) từ văn bản."""
    for rule_name, pat in PAT_TANG_RULES:
        m = pat.search(text)
        if not m:
            continue
        if rule_name in ("tret_n_lau", "tret_n_lau_viet_tat", "n_lau"):
            v = int(m.group(1)) + 1
        elif rule_name == "tret_lau_don":
            v = 2
        elif rule_name == "n_tang":
            v = int(m.group(1))
        elif rule_name == "n_tam":
            v = math.ceil(_parse_decimal_vn(m.group(1)))
        else:
            v = 1
        if 1 <= v <= 15:
            return float(v), rule_name, m.group(0).strip()
    return np.nan, None, None


def _trich_xuat_dem_text(text, rules, max_val=70):
    """Trích xuất số lượng phòng ngủ hoặc WC theo danh sách rule."""
    for rule_name, pat in rules:
        m = pat.search(text)
        if m:
            v = int(m.group(1))
            if 1 <= v <= max_val:
                return float(v), rule_name, m.group(0).strip()
    return np.nan, None, None


def trich_xuat_so_pn_text(text):
    """Trích xuất số phòng ngủ từ Tiêu đề/Mô tả."""
    return _trich_xuat_dem_text(text, PAT_PN_RULES)


def trich_xuat_so_wc_text(text):
    """Trích xuất số WC/phòng tắm từ Tiêu đề/Mô tả."""
    return _trich_xuat_dem_text(text, PAT_WC_RULES)


def khoi_phuc_missing_tu_van_ban(df_in):
    """Khôi phục giá trị thiếu thật ở 5 cột số bằng regex từ văn bản."""
    df = df_in.copy()
    texts = (
        df["Tiêu đề"].fillna("") + " | " + df["Mô tả"].fillna("")
    ).str.lower()

    mask_mt = df["mat_tien_m"].isna()
    df.loc[mask_mt, "mat_tien_m"] = [
        trich_xuat_mat_tien_text(texts.at[i], df.at[i, "dien_tich_m2"])[0]
        for i in df.index[mask_mt]
    ]

    extractors = [
        ("duong_vao_m", trich_xuat_duong_vao_text),
        ("so_tang", trich_xuat_so_tang_text),
        ("so_phong_ngu", trich_xuat_so_pn_text),
        ("so_wc", trich_xuat_so_wc_text),
    ]
    for col, fn in extractors:
        mask = df[col].isna()
        df.loc[mask, col] = [fn(texts.at[i])[0] for i in df.index[mask]]

    return df

