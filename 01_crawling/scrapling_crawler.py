"""Pipeline thu thập BĐS batdongsan.com.vn incremental ra Parquet."""

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from crawler_net import (  # noqa: F401
    BASE_URL,
    DEFAULT_BATCH_FLUSH,
    DEFAULT_EARLY_STOP_THRESHOLD,
    DEFAULT_MAX_BAD_PAGES,
    MAX_RETRY_ATTEMPTS,
    QUERY,
    REQUEST_TIMEOUT,
    RETRYABLE_STATUS,
    USER_AGENTS,
    Fetcher,
    RetryableHTTPError,
    _SCRAPLING_IMPORT_ERROR,
    _log_retry_attempt,
    apply_rate_limit,
    fetch_page_with_retry,
    get_random_headers,
)
from crawler_parser import (  # noqa: F401
    DIRECTIONS,
    LEGAL_MAP,
    extract_from_desc,
    extract_property_details,
    fill_specs_with_desc,
    get_listing_urls,
)
from crawler_storage import (  # noqa: F401
    PROJECT_ROOT,
    CrawlStats,
    IncrementalStateManager,
    _atomic_write_parquet,
    _backup_corrupt,
    _find_project_root,
    _prepare_dataframe,
    _resolve_project_path,
    _write_parquet,
    get_hive_partition_path,
    get_logger,
    logger,
    setup_crawler_logger,
)


def _finalize_session(
    records: List[Dict[str, Any]],
    parquet_file: Path,
    state: IncrementalStateManager,
    stats: CrawlStats,
    upload_b2: bool,
    b2_mgr: Any,
    b2_state_key: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Lưu Parquet cuối phiên, đồng bộ state/B2 và in thống kê."""
    df_raw, df_filled = pd.DataFrame(), pd.DataFrame()
    try:
        if records:
            df_written = _write_parquet(records, parquet_file)
            if df_written is not None:
                df_raw = df_written
                logger.info(
                    f"Persisted {len(df_raw)} listings to Parquet: "
                    f"'{parquet_file}'."
                )
                try:
                    df_filled = fill_specs_with_desc(df_raw)
                except Exception as exc:
                    logger.error(
                        f"Failed to fill specs from description: {exc}",
                        exc_info=True,
                    )
                state.save()

                if upload_b2:
                    try:
                        if b2_mgr is None:
                            from storage_b2 import get_b2_manager

                            b2_mgr = get_b2_manager()
                        uploaded_key = b2_mgr.upload_partitioned_parquet(
                            local_path=parquet_file,
                            prefix="raw",
                            overwrite=False,
                        )
                        if uploaded_key:
                            logger.info(
                                "B2 Parquet ready at "
                                f"b2://{b2_mgr.bucket_name}/{uploaded_key}"
                            )
                    except Exception as b2_err:
                        logger.error(
                            f"Failed to auto-upload to B2: {b2_err}",
                            exc_info=True,
                        )
            else:
                logger.error(
                    f"Failed to write Parquet '{parquet_file}'. "
                    "State not updated to avoid data loss."
                )
        else:
            logger.info(
                "No new listings collected. Parquet file not created."
            )
            state.save()

        if upload_b2:
            try:
                if b2_mgr is None:
                    from storage_b2 import get_b2_manager

                    b2_mgr = get_b2_manager()
                state.upload_to_b2(b2_manager=b2_mgr, s3_key=b2_state_key)
            except Exception as b2_state_err:
                logger.error(
                    f"Failed to upload state checkpoint to B2: "
                    f"{b2_state_err}",
                    exc_info=True,
                )
    except BaseException as exc:
        logger.error(f"Final persistence failed: {exc}", exc_info=True)
    try:
        stats.log_summary()
    except Exception:
        pass
    return df_raw, df_filled


def crawl_pipeline(
    target_samples: int = 50,
    output_dir: Union[str, Path] = "data_1/Raw",
    state_file: Union[str, Path] = "state.json",
    early_stop_threshold: int = DEFAULT_EARLY_STOP_THRESHOLD,
    start_page: int = 1,
    min_delay: float = 1.5,
    max_delay: float = 3.5,
    batch_flush: int = DEFAULT_BATCH_FLUSH,
    fetcher: Any = None,
    max_bad_pages: int = DEFAULT_MAX_BAD_PAGES,
    log_file: Optional[Union[str, Path]] = "crawler.log",
    early_stopping_limit: Optional[int] = None,
    session_dt: Optional[datetime] = None,
    upload_b2: bool = False,
    b2_state_key: str = "state/state.json",
) -> Tuple[pd.DataFrame, pd.DataFrame, CrawlStats]:
    """Chạy pipeline crawl incremental chịu lỗi, xuất Hive Parquet."""
    resolved_log = _resolve_project_path(log_file) if log_file else None
    get_logger(str(resolved_log) if resolved_log else None)
    if early_stopping_limit is not None:
        early_stop_threshold = early_stopping_limit
    batch_flush = max(1, int(batch_flush))
    early_stop_threshold = max(0, int(early_stop_threshold))
    max_bad_pages = max(1, int(max_bad_pages))
    start_page = max(1, int(start_page))

    if fetcher is None and Fetcher is None:
        raise ImportError(
            f"Scrapling Fetcher unavailable ({_SCRAPLING_IMPORT_ERROR}). "
            'Run: pip install "scrapling[fetchers]"'
        )

    stats = CrawlStats()
    out_path = _resolve_project_path(output_dir)
    resolved_state = _resolve_project_path(state_file)
    state = IncrementalStateManager(
        state_file=resolved_state, data_dir=out_path
    )

    b2_mgr = None
    if upload_b2:
        try:
            from storage_b2 import get_b2_manager

            b2_mgr = get_b2_manager()
            state.sync_from_b2(b2_manager=b2_mgr, s3_key=b2_state_key)
        except Exception as b2_init_err:
            logger.warning(
                f"Could not init B2 for pre-crawl sync: {b2_init_err}"
            )

    run_dt = session_dt or datetime.now()
    partition_dir, parquet_filename = get_hive_partition_path(
        base_dir=out_path, dt=run_dt
    )
    parquet_file = partition_dir / parquet_filename

    records: List[Dict[str, Any]] = []
    consecutive_dups = 0
    consecutive_bad = 0
    last_flush = 0
    stop_reason: Optional[str] = None
    page = start_page
    max_pages = max(page + 100, page + (target_samples // 20) + 20)

    logger.info(
        f"Starting crawl: Target={target_samples} | "
        f"EarlyStop={early_stop_threshold} | Output={parquet_file} | "
        f"Delay=[{min_delay}s, {max_delay}s]"
    )

    try:
        while (
            stats.new_collected < target_samples
            and page <= max_pages
            and stop_reason is None
        ):
            try:
                apply_rate_limit(min_delay, max_delay)
                page_urls = get_listing_urls(page=page, fetcher=fetcher)
            except Exception as exc:
                stats.failed_errors += 1
                consecutive_bad += 1
                logger.error(f"Failed catalog page {page}: {exc}.")
                if consecutive_bad >= max_bad_pages:
                    stop_reason = (
                        f"{consecutive_bad} consecutive catalog failures"
                    )
                    logger.warning(f"Halting crawler: {stop_reason}.")
                page += 1
                continue

            if not page_urls:
                consecutive_bad += 1
                logger.info(f"Catalog page {page} returned 0 URLs.")
                if consecutive_bad >= max_bad_pages:
                    stop_reason = (
                        f"{consecutive_bad} consecutive empty catalog pages"
                    )
                    break
                page += 1
                continue
            consecutive_bad = 0

            for url in page_urls:
                stats.total_scanned += 1
                if state.is_seen(url):
                    consecutive_dups += 1
                    stats.skipped_duplicates += 1
                    lim = (
                        str(early_stop_threshold)
                        if early_stop_threshold > 0
                        else "disabled"
                    )
                    logger.info(
                        f"[DUPLICATE] '{url}' ({consecutive_dups}/{lim})"
                    )
                    if (
                        early_stop_threshold > 0
                        and consecutive_dups >= early_stop_threshold
                    ):
                        stop_reason = (
                            "early stopping (consecutive duplicates)"
                        )
                        logger.warning(f"Early stopping: {stop_reason}.")
                        break
                    continue

                consecutive_dups = 0
                try:
                    apply_rate_limit(min_delay, max_delay)
                    details = extract_property_details(
                        url=url, fetcher=fetcher
                    )
                    has_core = details and (
                        pd.notna(details.get("Tiêu đề"))
                        or pd.notna(details.get("Địa chỉ"))
                        or pd.notna(details.get("Mô tả"))
                    )
                    if has_core:
                        records.append(details)
                        state.mark_seen(url)
                        stats.new_collected += 1
                        title_snip = str(
                            details.get("Tiêu đề", "No Title")
                        )[:45]
                        logger.info(
                            f"[{stats.new_collected}/{target_samples}] "
                            f"Scraped: {title_snip}..."
                        )
                    else:
                        logger.warning(f"Empty details for '{url}'.")
                        stats.failed_errors += 1
                except Exception as exc:
                    logger.error(
                        f"Error extracting '{url}': {exc}", exc_info=True
                    )
                    stats.failed_errors += 1

                if stats.new_collected - last_flush >= batch_flush:
                    written = _write_parquet(records, parquet_file)
                    if written is not None and state.save():
                        last_flush = stats.new_collected
                        logger.info(
                            f"Checkpoint saved: {len(records)} listings "
                            f"-> '{parquet_file}'."
                        )

                if stats.new_collected >= target_samples:
                    logger.info(
                        f"Reached target {target_samples}. Stopping."
                    )
                    break
            page += 1

        stop_reason = stop_reason or (
            "target reached"
            if stats.new_collected >= target_samples
            else "max pages reached"
        )
    except KeyboardInterrupt:
        stop_reason = "interrupted by user (KeyboardInterrupt)"
        logger.warning("Interrupted by user. Saving collected data...")
    except Exception as exc:
        stop_reason = f"unexpected error: {type(exc).__name__}: {exc}"
        logger.error(
            f"Unexpected error, saving data: {exc}", exc_info=True
        )
    finally:
        stats.stop_reason = stop_reason or "aborted"
        df_raw, df_filled = _finalize_session(
            records=records,
            parquet_file=parquet_file,
            state=state,
            stats=stats,
            upload_b2=upload_b2,
            b2_mgr=b2_mgr,
            b2_state_key=b2_state_key,
        )

    return df_raw, df_filled, stats


def build_arg_parser() -> argparse.ArgumentParser:
    """Tạo CLI parser cho script crawl bất động sản TP.HCM."""
    parser = argparse.ArgumentParser(
        description="HCMC Real Estate Incremental Parquet Crawler"
    )
    parser.add_argument(
        "--samples", type=int, default=20, help="Target new listings"
    )
    parser.add_argument(
        "--start-page", type=int, default=1, help="Catalog start page"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data_1/Raw",
        help="Base output directory for Hive Parquet files",
    )
    parser.add_argument(
        "--state-file",
        type=str,
        default="state.json",
        help="Path to state tracking JSON file",
    )
    parser.add_argument(
        "--early-stop",
        type=int,
        default=DEFAULT_EARLY_STOP_THRESHOLD,
        help="Consecutive duplicates limit (0 to disable)",
    )
    parser.add_argument(
        "--min-delay", type=float, default=1.5, help="Min delay (seconds)"
    )
    parser.add_argument(
        "--max-delay", type=float, default=3.5, help="Max delay (seconds)"
    )
    parser.add_argument(
        "--batch-flush",
        type=int,
        default=DEFAULT_BATCH_FLUSH,
        help="Checkpoint every N new listings",
    )
    parser.add_argument(
        "--max-bad-pages",
        type=int,
        default=DEFAULT_MAX_BAD_PAGES,
        help="Stop after N consecutive failed/empty catalog pages",
    )
    parser.add_argument(
        "--log-file", type=str, default="crawler.log", help="Log file path"
    )
    parser.add_argument(
        "--upload-b2",
        action="store_true",
        default=False,
        help="Upload crawled Parquet file to Backblaze B2",
    )
    parser.add_argument(
        "--b2-state-key",
        type=str,
        default="state/state.json",
        help="Backblaze B2 object key for state tracker",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Điểm vào dòng lệnh cho pipeline thu thập dữ liệu."""
    args = build_arg_parser().parse_args(argv)
    get_logger(args.log_file)
    _, _, stats = crawl_pipeline(
        target_samples=args.samples,
        output_dir=args.output_dir,
        state_file=args.state_file,
        early_stop_threshold=args.early_stop,
        start_page=args.start_page,
        min_delay=args.min_delay,
        max_delay=args.max_delay,
        batch_flush=args.batch_flush,
        max_bad_pages=args.max_bad_pages,
        log_file=args.log_file,
        upload_b2=args.upload_b2,
        b2_state_key=args.b2_state_key,
    )
    if stats.stop_reason.startswith("interrupted"):
        return 130
    if stats.stop_reason.startswith("unexpected error"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
