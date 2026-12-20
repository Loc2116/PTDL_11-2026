"""Quản lý đường dẫn, logging, thống kê, Parquet và state."""

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import pandas as pd


def _find_project_root() -> Path:
    """Tìm thư mục gốc dự án cho cả CLI và Jupyter Notebook."""
    current = Path(__file__).resolve().parent
    markers = (".env", "storage_b2.py", "CODEBOOK.md")
    for parent in [current] + list(current.parents):
        if any((parent / m).exists() for m in markers):
            return parent
    return Path(__file__).resolve().parents[1]


PROJECT_ROOT = _find_project_root()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _resolve_project_path(path: Union[str, Path]) -> Path:
    """Chuẩn hóa đường dẫn tương đối theo PROJECT_ROOT."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def setup_crawler_logger(
    log_file: Optional[str] = "crawler.log",
) -> logging.Logger:
    """Cấu hình logger ra console và file (idempotent)."""
    lg = logging.getLogger("bds_crawler")
    lg.setLevel(logging.INFO)
    lg.propagate = False

    if not lg.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(logging.INFO)
        lg.addHandler(console_handler)

        if log_file:
            try:
                file_handler = logging.FileHandler(
                    log_file, encoding="utf-8"
                )
                file_handler.setFormatter(formatter)
                file_handler.setLevel(logging.INFO)
                lg.addHandler(file_handler)
            except Exception as exc:
                lg.warning(
                    f"Could not initialize file logger '{log_file}': {exc}"
                )

    return lg


def get_logger(
    log_file: Optional[str] = "crawler.log",
) -> logging.Logger:
    """Trả về logger của crawler, chỉ cấu hình khi chưa có handler."""
    lg = logging.getLogger("bds_crawler")
    if not lg.handlers:
        setup_crawler_logger(log_file)
    return lg


logger = logging.getLogger("bds_crawler")


class CrawlStats:
    """Theo dõi thống kê của một phiên thu thập dữ liệu."""

    def __init__(self):
        """Khởi tạo bộ đếm và mốc thời gian phiên crawl."""
        self.total_scanned: int = 0
        self.new_collected: int = 0
        self.skipped_duplicates: int = 0
        self.failed_errors: int = 0
        self.start_time: float = time.time()
        self.end_time: Optional[float] = None
        self.stop_reason: str = "running"

    def finish(self) -> None:
        """Đánh dấu thời điểm kết thúc phiên crawl."""
        self.end_time = time.time()

    @property
    def duration_seconds(self) -> float:
        """Trả về tổng thời gian chạy (giây)."""
        end = self.end_time or time.time()
        return round(end - self.start_time, 2)

    def log_summary(self) -> None:
        """Ghi log tổng kết có cấu trúc cho phiên crawl."""
        self.finish()
        logger.info("=" * 60)
        logger.info("CRAWL SESSION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total listings scanned  : {self.total_scanned}")
        logger.info(f"New listings collected  : {self.new_collected}")
        logger.info(f"Skipped (duplicates)    : {self.skipped_duplicates}")
        logger.info(f"Failed (errors)         : {self.failed_errors}")
        logger.info(f"Duration                : {self.duration_seconds}s")
        logger.info(f"Stop reason             : {self.stop_reason}")
        if self.duration_seconds > 0:
            speed = self.new_collected / self.duration_seconds
            logger.info(
                f"Speed                   : {speed:.2f} new listings/sec"
            )
        logger.info("=" * 60)


def get_hive_partition_path(
    base_dir: Union[str, Path] = "data_1/Raw",
    dt: Optional[datetime] = None,
) -> Tuple[Path, str]:
    """Sinh thư mục Hive partition và tên file Parquet theo giờ."""
    if dt is None:
        dt = datetime.now()

    year = dt.strftime("%Y")
    month = dt.strftime("%m")
    day = dt.strftime("%d")
    ts = dt.strftime("%Y%m%d_%H%M%S")

    partition_dir = (
        Path(base_dir) / f"year={year}" / f"month={month}" / f"day={day}"
    )
    filename = f"listings_{ts}.parquet"
    return partition_dir, filename


def _backup_corrupt(path: Path) -> None:
    """Sao lưu tệp hỏng để tránh bị ghi đè mất dấu vết."""
    try:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        bak = path.with_name(f"{path.name}.corrupt-{stamp}")
        shutil.copy2(path, bak)
        logger.warning(f"Backed up unreadable file '{path}' to '{bak}'.")
    except Exception as exc:
        logger.error(f"Could not back up unreadable file '{path}': {exc}")


def _prepare_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Chuẩn hóa schema DataFrame trước khi ghi Parquet."""
    df = pd.DataFrame(records)
    if df.empty:
        return df

    utc_now_iso = datetime.now(timezone.utc).isoformat()
    if "crawled_at" not in df.columns:
        df["crawled_at"] = utc_now_iso
    else:
        df["crawled_at"] = df["crawled_at"].fillna(utc_now_iso).astype(
            "string"
        )

    numeric_cols = {"Latitude", "Longitude"}
    for col in df.columns:
        if col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(
                "float64"
            )
        else:
            df[col] = df[col].astype("string")

    return df


def _atomic_write_parquet(
    df: pd.DataFrame,
    path: Path,
) -> Optional[pd.DataFrame]:
    """Ghi DataFrame ra Parquet nguyên tử (.tmp -> replace)."""
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        df.to_parquet(
            tmp, index=False, engine="pyarrow", compression="snappy"
        )
        os.replace(tmp, path)
        return df
    except Exception as exc:
        logger.error(
            f"Failed to write Parquet file '{path}': {exc}", exc_info=True
        )
        return None


def _write_parquet(
    records: List[Dict[str, Any]],
    parquet_file: Path,
) -> Optional[pd.DataFrame]:
    """Chuyển danh sách bản ghi và ghi nguyên tử ra file Parquet."""
    if not records:
        return pd.DataFrame()
    try:
        df = _prepare_dataframe(records)
        return _atomic_write_parquet(df, parquet_file)
    except Exception as exc:
        logger.error(
            f"Failed to prepare/serialize Parquet for '{parquet_file}': "
            f"{exc}",
            exc_info=True,
        )
        return None


class IncrementalStateManager:
    """Quản lý trạng thái ID/URL đã crawl với kiểm tra trùng O(1)."""

    def __init__(
        self,
        state_file: Union[str, Path] = "state.json",
        data_dir: Optional[Union[str, Path]] = "data_1/Raw",
    ):
        """Khởi tạo và nạp state từ JSON, Parquet và CSV cũ."""
        self.state_file = _resolve_project_path(state_file)
        self.data_dir = _resolve_project_path(data_dir) if data_dir else None
        self.seen_urls: Set[str] = set()
        self.seen_ids: Set[str] = set()
        self.load()

    def extract_id(self, url: str) -> str:
        """Trích mã tin duy nhất từ URL batdongsan (vd 'pr45066335')."""
        match = re.search(r"pr(\d+)", url)
        if match:
            return match.group(1)
        return url.strip().lower()

    def _load_json_state(self) -> None:
        """Nạp state từ tệp state.json cục bộ nếu tồn tại."""
        if not self.state_file.exists():
            logger.info(
                f"No existing state file at '{self.state_file}'. "
                "Creating new state tracker."
            )
            return
        try:
            with open(self.state_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.seen_urls = set(data.get("seen_urls", []))
                self.seen_ids = set(data.get("seen_ids", []))
            logger.info(
                f"Loaded state from '{self.state_file}': "
                f"{len(self.seen_urls)} URLs, {len(self.seen_ids)} IDs."
            )
        except Exception as exc:
            logger.warning(
                f"Failed to read state file '{self.state_file}': {exc}. "
                "Starting fresh."
            )
            _backup_corrupt(self.state_file)
            self.seen_urls = set()
            self.seen_ids = set()

    def _load_parquet_state(self) -> None:
        """Quét toàn bộ partition Parquet cũ để chống trùng."""
        if not self.data_dir or not self.data_dir.exists():
            return
        parquet_files = [
            p
            for p in self.data_dir.rglob("*.parquet")
            if not (p.name.endswith(".tmp") or ".tmp." in p.name)
        ]
        parquet_links = 0
        for pfile in parquet_files:
            try:
                df_p = pd.read_parquet(pfile, columns=["Link"])
            except Exception:
                try:
                    df_p = pd.read_parquet(pfile)
                except Exception as err:
                    logger.warning(
                        f"Could not read parquet '{pfile}' for state: {err}"
                    )
                    continue
            if "Link" in df_p.columns:
                for link in df_p["Link"].dropna():
                    self.mark_seen(str(link))
                    parquet_links += 1
            if "Mã tin" in df_p.columns:
                for pid in df_p["Mã tin"].dropna():
                    self.seen_ids.add(str(pid).strip())

        if parquet_files:
            logger.info(
                f"Loaded {parquet_links} listings from "
                f"{len(parquet_files)} Parquet partition files in "
                f"'{self.data_dir}'."
            )

    def _load_legacy_csv_state(self) -> None:
        """Quét thêm CSV legacy nếu tồn tại trong data_dir."""
        if not self.data_dir or not self.data_dir.exists():
            return
        legacy_csv = self.data_dir / "data_bds_scrapling_raw.csv"
        if not legacy_csv.exists():
            return
        try:
            df_csv = pd.read_csv(
                legacy_csv,
                usecols=lambda c: c in ["Link", "Mã tin"],
                encoding="utf-8-sig",
            )
            csv_links = 0
            if "Link" in df_csv.columns:
                for link in df_csv["Link"].dropna():
                    self.mark_seen(str(link))
                    csv_links += 1
            if "Mã tin" in df_csv.columns:
                for pid in df_csv["Mã tin"].dropna():
                    self.seen_ids.add(str(pid).strip())
            logger.info(
                f"Loaded {csv_links} legacy listings from '{legacy_csv}'."
            )
        except Exception as err:
            logger.warning(
                f"Could not read legacy CSV '{legacy_csv}': {err}"
            )

    def load(self) -> None:
        """Nạp state từ state.json, Parquet partitions và CSV legacy."""
        self._load_json_state()
        self._load_parquet_state()
        self._load_legacy_csv_state()

    def is_seen(self, url: str) -> bool:
        """Kiểm tra URL hoặc mã tin đã được crawl chưa."""
        norm_url = url.strip()
        prop_id = self.extract_id(norm_url)
        return norm_url in self.seen_urls or prop_id in self.seen_ids

    def mark_seen(self, url: str) -> None:
        """Đánh dấu URL và mã tin đã được crawl."""
        norm_url = url.strip()
        prop_id = self.extract_id(norm_url)
        self.seen_urls.add(norm_url)
        self.seen_ids.add(prop_id)

    def save(self) -> bool:
        """Lưu state.json nguyên tử xuống đĩa."""
        data = {
            "updated_at": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
            ),
            "total_seen_urls": len(self.seen_urls),
            "total_seen_ids": len(self.seen_ids),
            "seen_urls": sorted(self.seen_urls),
            "seen_ids": sorted(self.seen_ids),
        }
        temp_file = self.state_file.with_suffix(".tmp")
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_file, self.state_file)
            logger.debug(
                f"Saved state to '{self.state_file}' "
                f"({len(self.seen_urls)} URLs)."
            )
            return True
        except Exception as exc:
            logger.error(
                f"Failed to save state to '{self.state_file}': {exc}"
            )
            return False

    def sync_from_b2(
        self,
        b2_manager: Optional[Any] = None,
        s3_key: str = "state/state.json",
    ) -> bool:
        """Tải state checkpoint từ Backblaze B2 và hợp nhất cục bộ."""
        try:
            if b2_manager is None:
                from storage_b2 import get_b2_manager

                b2_manager = get_b2_manager()

            if not b2_manager.object_exists(s3_key):
                logger.info(
                    "No remote state object found at "
                    f"b2://{b2_manager.bucket_name}/{s3_key}. "
                    "Using local state."
                )
                return False

            logger.info(
                "Downloading remote state checkpoint from "
                f"b2://{b2_manager.bucket_name}/{s3_key}..."
            )
            temp_dl = self.state_file.with_name(
                f"b2_{self.state_file.name}.tmp"
            )
            b2_manager.download_file(s3_key=s3_key, local_path=temp_dl)
            if temp_dl.exists():
                with open(temp_dl, "r", encoding="utf-8") as f:
                    data = json.load(f)
                b2_urls = set(data.get("seen_urls", []))
                b2_ids = set(data.get("seen_ids", []))
                prev_cnt = len(self.seen_urls)
                self.seen_urls.update(b2_urls)
                self.seen_ids.update(b2_ids)
                added = len(self.seen_urls) - prev_cnt
                logger.info(
                    f"Synced state from B2: {len(b2_urls)} URLs loaded. "
                    f"Total seen URLs: {len(self.seen_urls)} (+{added})."
                )
                try:
                    temp_dl.unlink(missing_ok=True)
                except Exception:
                    pass
                self.save()
                return True
            return False
        except Exception as exc:
            logger.warning(
                f"Could not sync state checkpoint from Backblaze B2: {exc}"
            )
            return False

    def upload_to_b2(
        self,
        b2_manager: Optional[Any] = None,
        s3_key: str = "state/state.json",
    ) -> bool:
        """Đẩy state.json hiện tại lên Backblaze B2."""
        try:
            self.save()
            if not self.state_file.exists():
                logger.warning(
                    f"Cannot upload state to B2: '{self.state_file}' "
                    "does not exist."
                )
                return False

            if b2_manager is None:
                from storage_b2 import get_b2_manager

                b2_manager = get_b2_manager()

            logger.info(
                f"Uploading latest state ({len(self.seen_urls)} URLs, "
                f"{len(self.seen_ids)} IDs) -> "
                f"b2://{b2_manager.bucket_name}/{s3_key}..."
            )
            b2_manager.upload_file(
                local_path=self.state_file, s3_key=s3_key
            )
            logger.info(
                "State checkpoint uploaded to "
                f"b2://{b2_manager.bucket_name}/{s3_key}."
            )
            return True
        except Exception as exc:
            logger.error(
                f"Failed to upload state checkpoint to B2: {exc}",
                exc_info=True,
            )
            return False

