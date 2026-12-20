"""Cấu hình mạng, HTTP fetcher chống chặn và retry/rate limit."""

import random
import time
from typing import Any, Dict, Optional

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_random,
)

from crawler_storage import logger


_SCRAPLING_IMPORT_ERROR = None
Fetcher = None

# Ưu tiên curl_cffi giả lập TLS Chrome để vượt WAF/Cloudflare HTTP 403
try:
    from curl_cffi import requests as c_requests

    try:
        from scrapling import Selector as _ParserClass
    except ImportError:
        try:
            from scrapling.parser import Selector as _ParserClass
        except ImportError:
            try:
                from scrapling import Adaptor as _ParserClass
            except ImportError:
                from parsel import Selector as _ParserClass

    class _AdaptiveHTTPFetcher:
        """HTTP Fetcher giả lập vân tay TLS Chrome qua curl_cffi."""

        @classmethod
        def get(
            cls,
            url: str,
            headers: Optional[Dict[str, str]] = None,
            stealthy_headers: bool = True,
            timeout: float = 20.0,
            **kwargs,
        ) -> Any:
            """Gửi GET impersonate chrome124 và bọc vào Selector."""
            resp_obj = c_requests.get(
                url,
                headers=headers,
                impersonate="chrome124",
                timeout=timeout,
            )
            page = _ParserClass(resp_obj.text)
            status = getattr(resp_obj, "status_code", 200)
            setattr(page, "status", status)
            setattr(page, "status_code", status)
            return page

    Fetcher = _AdaptiveHTTPFetcher
except Exception as _err_cffi:
    try:
        from scrapling.fetchers import Fetcher
    except Exception as _err1:
        try:
            from scrapling.fetchers.requests import Fetcher
        except Exception as _err2:
            Fetcher = None
            _SCRAPLING_IMPORT_ERROR = _err2 or _err1 or _err_cffi


BASE_URL = "https://batdongsan.com.vn/ban-nha-dat-tp-hcm"
QUERY = "?avrs=1"

USER_AGENTS = [
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) "
        "Gecko/20100101 Firefox/125.0"
    ),
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0"
    ),
    (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4_1) AppleWebKit/605.1.15 "
        "(KHTML, like Gecko) Version/17.4.1 Safari/605.1.15"
    ),
]

DEFAULT_EARLY_STOP_THRESHOLD = 100
DEFAULT_BATCH_FLUSH = 10
DEFAULT_MAX_BAD_PAGES = 3
REQUEST_TIMEOUT = 20.0
MAX_RETRY_ATTEMPTS = 4
RETRYABLE_STATUS = (403, 429, 500, 502, 503, 504)


class RetryableHTTPError(Exception):
    """Ngoại lệ cho lỗi HTTP tạm thời (403, 429, 5xx) hoặc mất mạng."""


def get_random_headers(
    custom_user_agent: Optional[str] = None,
) -> Dict[str, str]:
    """Tạo bộ HTTP headers đầy đủ kèm User-Agent xoay vòng."""
    ua = custom_user_agent or random.choice(USER_AGENTS)
    return {
        "User-Agent": ua,
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "image/avif,image/webp,*/*;q=0.8"
        ),
        "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
        "Accept-Encoding": "gzip, deflate, br",
        "Referer": "https://www.google.com/",
        "Cache-Control": "max-age=0",
        "DNT": "1",
        "Sec-Ch-Ua": (
            '"Chromium";v="124", "Google Chrome";v="124", '
            '"Not-A.Brand";v="99"'
        ),
        "Sec-Ch-Ua-Mobile": "?0",
        "Sec-Ch-Ua-Platform": '"Windows"',
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "cross-site",
        "Sec-Fetch-User": "?1",
        "Upgrade-Insecure-Requests": "1",
    }


def _log_retry_attempt(retry_state) -> None:
    """Ghi log chi tiết mỗi khi tenacity kích hoạt backoff retry."""
    exc = (
        retry_state.outcome.exception()
        if retry_state.outcome
        else "Unknown error"
    )
    url = (
        retry_state.args[0]
        if (retry_state.args and len(retry_state.args) > 0)
        else retry_state.kwargs.get("url", "unknown_url")
    )
    sleep_time = getattr(retry_state.next_action, "sleep", 0.0)
    logger.warning(
        f"Retry {retry_state.attempt_number}/{MAX_RETRY_ATTEMPTS} for "
        f"URL: '{url}' after failure: {exc}. "
        f"Backoff wait: {sleep_time:.2f}s"
    )


@retry(
    stop=stop_after_attempt(MAX_RETRY_ATTEMPTS),
    wait=(
        wait_exponential(multiplier=1.0, min=2.0, max=20.0)
        + wait_random(0, 2.0)
    ),
    retry=retry_if_exception_type(
        (RetryableHTTPError, ConnectionError, TimeoutError, OSError)
    ),
    reraise=True,
    before_sleep=_log_retry_attempt,
)
def fetch_page_with_retry(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    fetcher_override: Any = None,
) -> Any:
    """Tải trang web tối đa 4 lần thử, exponential backoff + jitter."""
    fetcher = fetcher_override or Fetcher
    if fetcher is None:
        raise RuntimeError(
            "Scrapling is not installed (pip install scrapling) and no "
            "fetcher was provided."
        )
    req_headers = headers or get_random_headers()

    try:
        try:
            response = fetcher.get(
                url,
                headers=req_headers,
                stealthy_headers=True,
                timeout=REQUEST_TIMEOUT,
            )
        except TypeError as te:
            if "timeout" not in str(te):
                raise
            response = fetcher.get(
                url, headers=req_headers, stealthy_headers=True
            )
    except Exception as exc:
        logger.warning(f"Network error while requesting '{url}': {exc}")
        raise RetryableHTTPError(f"Network failure for {url}: {exc}") from exc

    status = getattr(response, "status", None) or getattr(
        response, "status_code", 200
    )

    if status in RETRYABLE_STATUS:
        msg = f"HTTP {status} transient error received from '{url}'"
        logger.warning(msg)
        raise RetryableHTTPError(msg)

    if status != 200:
        logger.warning(
            f"HTTP {status} received from '{url}' (non-retryable client "
            "error)."
        )

    return response


def apply_rate_limit(min_delay: float = 1.5, max_delay: float = 3.5) -> float:
    """Chờ ngẫu nhiên giữa các request để hạn chế bị chặn."""
    delay = random.uniform(min_delay, max_delay)
    logger.debug(f"Rate limiting: sleeping for {delay:.2f}s...")
    time.sleep(delay)
    return delay

