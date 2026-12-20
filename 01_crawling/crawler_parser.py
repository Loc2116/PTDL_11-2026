"""Trích xuất URL, thuộc tính chi tiết và suy đoán từ mô tả BĐS."""

from datetime import datetime, timezone
import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from crawler_net import BASE_URL, QUERY, fetch_page_with_retry
from crawler_storage import logger


LEGAL_MAP = {
    "sổ hồng": "Sổ hồng",
    "sổ đỏ": "Sổ đỏ",
    "shr": "Sổ hồng",
    "hợp đồng mua bán": "HĐMB",
    "hdmb": "HĐMB",
    "giấy tờ tay": "Giấy tay",
    "giấy tay": "Giấy tay",
    "chờ sổ": "Chờ sổ",
    "đang làm sổ": "Chờ sổ",
}

DIRECTIONS = (
    r"(đông[\s-]?nam|đông[\s-]?bắc|tây[\s-]?nam|tây[\s-]?bắc"
    r"|đông|tây|nam|bắc)"
)


def extract_from_desc(desc: Any) -> Dict[str, Any]:
    """Trích xuất thuộc tính phụ trợ từ mô tả văn bản tự do."""
    if not isinstance(desc, str) or not desc.strip():
        return {}
    txt = desc.lower()
    res: Dict[str, Any] = {}

    # 1. Diện tích đất
    m = re.search(r"\((\d+[,.]?\d*)\s*m[²2]", txt)
    if not m:
        m = re.search(
            r"di[eệ]n t[ií]ch(?:\s+(?:đ[aấ]t|khu[ôo]n đ[aấ]t|thực tế))?"
            r"[:\s]*(\d+[,.]?\d*)\s*m",
            txt,
        )
    res["DT đất (desc)"] = m.group(1).replace(",", ".") if m else np.nan

    # 2. Kích thước (Ngang x Dài)
    m_dim = re.search(
        r"(?:ngang[:\s]*)?\(?([,\d\.]+)\s*[x×]\s*([,\d\.]+)\s*m?\)?", txt
    )
    res["Ngang (desc)"] = (
        m_dim.group(1).replace(",", ".") if m_dim else np.nan
    )
    res["Dài (desc)"] = (
        m_dim.group(2).replace(",", ".") if m_dim else np.nan
    )

    # 3. Số tầng
    m_floor = re.search(r"(\d+[,.]?\d*)\s*t[aầ]ng", txt)
    if m_floor:
        res["Số tầng (desc)"] = m_floor.group(1)
    else:
        m_tret = re.search(r"(\d+)\s*tr[eệ]t", txt)
        m_lau = re.search(r"(\d+)\s*l[aầ]u", txt)
        if m_tret and m_lau:
            res["Số tầng (desc)"] = str(
                int(m_tret.group(1)) + int(m_lau.group(1))
            )
        elif m_tret:
            res["Số tầng (desc)"] = m_tret.group(1)
        elif m_lau:
            res["Số tầng (desc)"] = str(int(m_lau.group(1)) + 1)
        else:
            res["Số tầng (desc)"] = np.nan

    # 4. Phòng ngủ và phòng vệ sinh
    m_pn = re.search(r"(\d+)\s*(?:phòng[\s-]?ngủ|pn\b|bedroom)", txt)
    res["Số PN (desc)"] = m_pn.group(1) if m_pn else np.nan

    m_wc = re.search(
        r"(\d+)\s*(?:toilet|wc\b|nhà vệ sinh|phòng tắm\b)", txt
    )
    res["Số WC (desc)"] = m_wc.group(1) if m_wc else np.nan

    # 5. Hướng nhà
    m_dir = re.search(
        r"hướng(?:\s+(?:cửa chính|nhà|chính))?[:\s]*" + DIRECTIONS, txt
    )
    res["Hướng nhà (desc)"] = m_dir.group(1).title() if m_dir else np.nan

    # 6. Pháp lý
    res["Pháp lý (desc)"] = np.nan
    for k, v in LEGAL_MAP.items():
        if k in txt:
            res["Pháp lý (desc)"] = v
            break

    # 7. Nội thất
    if re.search(
        r"full n[oộ]i th[aấ]t|đầy đủ n[oộ]i th[aấ]t|"
        r"n[oộ]i th[aấ]t cao c[aấ]p",
        txt,
    ):
        res["Nội thất (desc)"] = "Đầy đủ"
    elif re.search(r"n[oộ]i th[aấ]t c[oơ] b[aả]n|c[oơ] b[aả]n", txt):
        res["Nội thất (desc)"] = "Cơ bản"
    elif re.search(r"không n[oộ]i th[aấ]t|bàn giao thô|nhà thô", txt):
        res["Nội thất (desc)"] = "Không"
    else:
        res["Nội thất (desc)"] = np.nan

    return res


def fill_specs_with_desc(df: pd.DataFrame) -> pd.DataFrame:
    """Điền khuyết các thông số từ kết quả phân tích cột Mô tả."""
    if "Mô tả" not in df.columns or df.empty:
        return df
    df_res = df.copy()
    desc_extra = pd.DataFrame(
        df_res["Mô tả"].apply(extract_from_desc).tolist()
    )

    mapping = {
        "Diện tích": "DT đất (desc)",
        "Số tầng": "Số tầng (desc)",
        "Số phòng ngủ": "Số PN (desc)",
        "Số phòng tắm, vệ sinh": "Số WC (desc)",
        "Hướng nhà": "Hướng nhà (desc)",
        "Pháp lý": "Pháp lý (desc)",
        "Nội thất": "Nội thất (desc)",
        "Mặt tiền": "Ngang (desc)",
    }

    for target_col, desc_col in mapping.items():
        if target_col in df_res.columns and desc_col in desc_extra.columns:
            df_res[target_col] = df_res[target_col].fillna(
                desc_extra[desc_col]
            )

    return df_res


def get_listing_urls(page: int = 1, fetcher: Any = None) -> List[str]:
    """Lấy danh sách URL tin rao từ một trang danh mục."""
    page_suffix = f"/p{page}" if page > 1 else ""
    url = f"{BASE_URL}{page_suffix}{QUERY}"
    logger.info(f"Scanning catalog page {page}: {url}")

    resp = fetch_page_with_retry(url, fetcher_override=fetcher)
    if resp is None:
        return []

    link_sel = ".re__srp-list .js__product-link-for-product-id::attr(href)"
    try:
        rel_links = resp.css(link_sel).getall()
    except Exception as exc:
        logger.warning(f"Could not parse CSS selector on page {page}: {exc}")
        return []

    full_links = []
    for link in rel_links:
        if not link:
            continue
        full_url = (
            f"https://batdongsan.com.vn{link}"
            if link.startswith("/")
            else link
        )
        if "?" not in full_url:
            full_url += "?vrs=1"
        elif "vrs=1" not in full_url:
            full_url += "&vrs=1"
        full_links.append(full_url)

    logger.info(f"Page {page} discovered {len(full_links)} listings.")
    return full_links


def extract_property_details(
    url: str,
    fetcher: Any = None,
) -> Dict[str, Any]:
    """Trích xuất chi tiết tin rao bất động sản từ trang chi tiết."""
    utc_timestamp = datetime.now(timezone.utc).isoformat()
    info: Dict[str, Any] = {
        "Link": url,
        "Mã tin": np.nan,
        "Tiêu đề": np.nan,
        "Địa chỉ": np.nan,
        "Khoảng giá": np.nan,
        "Diện tích": np.nan,
        "Mặt tiền": np.nan,
        "Đường vào": np.nan,
        "Số phòng ngủ": np.nan,
        "Số phòng tắm, vệ sinh": np.nan,
        "Số tầng": np.nan,
        "Hướng nhà": np.nan,
        "Hướng ban công": np.nan,
        "Pháp lý": np.nan,
        "Nội thất": np.nan,
        "Ngày đăng": np.nan,
        "Ngày hết hạn": np.nan,
        "Loại tin": np.nan,
        "Latitude": np.nan,
        "Longitude": np.nan,
        "Mô tả": np.nan,
        "crawled_at": utc_timestamp,
    }

    page = fetch_page_with_retry(url, fetcher_override=fetcher)
    if page is None:
        return info

    # 1. Tiêu đề
    title = page.css("h1::text, .re__pr-title::text").get()
    if title:
        info["Tiêu đề"] = title.strip()

    # 2. Địa chỉ
    addr = page.css(".re__address-line-1::text, .js__pr-address::text").get()
    if addr:
        info["Địa chỉ"] = addr.strip()

    # 3. Tọa độ GPS từ iframe bản đồ
    iframe_src = page.css("iframe.lazyload::attr(data-src)").get()
    if iframe_src and "q=" in iframe_src:
        try:
            coords = iframe_src.split("q=")[1].split("&")[0].split(",")
            info["Latitude"] = float(coords[0].strip())
            info["Longitude"] = float(coords[1].strip())
        except Exception:
            pass

    # 4. Bảng thông số kỹ thuật
    for item in page.css(".re__pr-specs-content-item"):
        t = item.css(".re__pr-specs-content-item-title::text").get()
        v = item.css(".re__pr-specs-content-item-value::text").get()
        if t and v:
            t_key = t.strip()
            if t_key in info:
                info[t_key] = v.strip()

    # 5. Metadata (ngày đăng, loại tin, mã tin)
    for si in page.css(".re__pr-short-info-item"):
        t = si.css(".title::text").get()
        v = si.css(".value::text").get()
        if t and v:
            t_clean = " ".join(t.split())
            if t_clean in {"Ngày đăng", "Ngày hết hạn", "Loại tin", "Mã tin"}:
                info[t_clean] = v.strip()

    # 6. Mô tả chi tiết
    desc_sel = ".re__section-body.re__detail-content::text"
    desc_elements = page.css(desc_sel).getall()
    if desc_elements:
        desc_text = " ".join(desc_elements).strip()
        info["Mô tả"] = desc_text if desc_text else np.nan

    return info

