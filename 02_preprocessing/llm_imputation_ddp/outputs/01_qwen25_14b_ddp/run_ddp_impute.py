"""DDP LLM Data Imputation for Kaggle 2x Tesla T4 (strided slicing + all_gather_object)."""

import argparse
import datetime
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

# 1. Thiet lap moi truong chong OOM & deadlock truoc khi import PyTorch
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

ENV_GLOBAL_RANK = int(os.environ.get("RANK", "0"))
ENV_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
ENV_LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))

# Co lap 1 GPU vat ly rieng cho moi DDP worker ke ca khi container dat san CUDA_VISIBLE_DEVICES=0,1
if ENV_WORLD_SIZE > 1:
    visible = [
        x.strip()
        for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if x.strip()
    ]
    if visible and ENV_LOCAL_RANK < len(visible):
        os.environ["CUDA_VISIBLE_DEVICES"] = visible[ENV_LOCAL_RANK]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(ENV_LOCAL_RANK)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def init_distributed() -> Tuple[bool, int, int, int]:
    """Khoi tao process group gloo khi chay duoi torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        dist.init_process_group(
            backend="gloo",
            init_method="env://",
            world_size=world_size,
            rank=rank,
            timeout=datetime.timedelta(hours=2),
        )
        return True, rank, local_rank, world_size
    return False, 0, 0, 1


IS_DDP, GLOBAL_RANK, LOCAL_RANK, WORLD_SIZE = init_distributed()


def is_main() -> bool:
    return GLOBAL_RANK == 0


def barrier() -> None:
    if IS_DDP and dist.is_initialized():
        dist.barrier()


def print_rank0(*args: Any, **kwargs: Any) -> None:
    if is_main():
        print(*args, **kwargs)
        sys.stdout.flush()


TARGET_COLS = [
    "Mặt tiền",
    "Đường vào",
    "Số phòng ngủ",
    "Số phòng tắm, vệ sinh",
    "Số tầng",
    "Hướng nhà",
    "Hướng ban công",
    "Pháp lý",
    "Nội thất",
]
NUMERIC_CANDIDATE_COLS = {
    "Mặt tiền",
    "Đường vào",
    "Số phòng ngủ",
    "Số phòng tắm, vệ sinh",
    "Số tầng",
}
VALID_DIRECTIONS = {
    "Đông", "Tây", "Nam", "Bắc",
    "Đông - Bắc", "Đông - Nam", "Tây - Bắc", "Tây - Nam",
}
VALID_LEGAL = {
    "Sổ đỏ/ Sổ hồng",
    "Hợp đồng mua bán",
    "Đang chờ sổ",
    "Vi bằng",
    "Sổ đỏ/ Sổ hồng ( sử dụng chung)",
    "Giấy tờ tay kê khai",
}
VALID_FURNITURE = {"Đầy đủ", "Cơ bản", "Không nội thất"}

SYSTEM_PROMPT = """Bạn là hệ thống trích xuất thông tin bất động sản tiếng Việt cực kỳ chính xác.
Nhiệm vụ: Dựa vào TIÊU ĐỀ, MÔ TẢ và URL của tin rao bán nhà/đất, trích xuất CHÍNH XÁC các trường được yêu cầu trong danh sách "CÁC TRƯỜNG CẦN TRÍCH XUẤT".

NGUYÊN TẮC BẮT BUỘC:
1. Chỉ trả về MỘT đối tượng JSON hợp lệ duy nhất, KHÔNG giải thích, KHÔNG markdown ```json, KHÔNG thêm chữ ngoài JSON.
2. Chỉ trả về đúng các key có trong danh sách "CÁC TRƯỜNG CẦN TRÍCH XUẤT".
3. KHÔNG ĐOÁN, KHÔNG SUY DIỄN khi không có căn cứ rõ ràng trong văn bản. Nếu không đề cập hoặc mơ hồ, BẮT BUỘC trả về null.

QUY TẮC TRÍCH XUẤT CHI TIẾT TỪNG TRƯỜNG:
- "Mặt tiền": (số thực dương, đơn vị mét) Bề rộng mặt tiền/chiều ngang của căn nhà hoặc lô đất.
  + Ví dụ: "4.5x20m" hoặc "4,5 x 20" -> 4.5; "ngang 4m2" -> 4.2; "MT 5m" -> 5; "ngang 4m nở hậu 4.8m" -> 4.
  + KHÔNG lấy độ rộng đường/hẻm trước nhà (vd: "nhà mặt tiền đường 12m" thì 12 là "Đường vào", KHÔNG phải "Mặt tiền").
- "Đường vào": (số thực dương, đơn vị mét) Bề rộng mặt đường/hẻm/lộ giới trước nhà.
  + Ví dụ: "đường 10m" -> 10; "HXH 6m" -> 6; "hẻm nhựa 3,5m" -> 3.5; "lộ giới 20m" -> 20.
  + Nếu chỉ ghi "hẻm xe hơi", "mặt tiền", "đường rộng" mà KHÔNG có số mét cụ thể -> trả về null.
- "Số phòng ngủ": (số nguyên dương) Tổng số phòng ngủ (hoặc số phòng cho thuê nếu là CHDV/nhà trọ ghi rõ số phòng ở, vd: "CHDV 40 phòng" -> 40; "3PN" -> 3). Không cộng phòng khách, bếp, phòng thờ.
- "Số phòng tắm, vệ sinh": (số nguyên dương) Tổng số phòng tắm/WC/toilet (vd: "4WC" -> 4; "5 toilet" -> 5).
- "Số tầng": (số nguyên dương) Tổng số tầng của KẾT CẤU HIỆN TRẠNG:
  + Quy đổi chuẩn miền Nam: "1 trệt 1 lầu" -> 2; "1 trệt 2 lầu" -> 3; "1 trệt 3 lầu" -> 4; "trệt 2 lầu sân thượng" -> 4; "1 trệt 1 lửng 2 lầu" -> 4; "cấp 4" hoặc "1 trệt" -> 1.
  + Nếu tin ghi nhà cũ kèm giấy phép xây dựng tương lai (vd: "nhà cũ trệt lầu, GPXD hầm 6 tầng") -> CHỈ lấy hiện trạng là 2.
  + Nếu là đất trống hoặc không nêu rõ kết cấu tầng -> null.
- "Hướng nhà": Chỉ được chọn 1 trong đúng 8 giá trị:
  ["Đông", "Tây", "Nam", "Bắc", "Đông - Bắc", "Đông - Nam", "Tây - Bắc", "Tây - Nam"] hoặc null.
  + Lưu ý: "Đông Tứ Trạch" / "Tây Tứ Trạch" là nhóm nhiều hướng -> trả về null. Nếu ghi 2 hướng nhà (lô góc) mà không rõ hướng chính -> ưu tiên hướng đầu tiên được nêu.
- "Hướng ban công": Chỉ được chọn 1 trong đúng 8 giá trị như "Hướng nhà" hoặc null.
  + CHỈ điền khi văn bản nhắc rõ hướng ban công / view ban công. KHÔNG tự sao chép từ "Hướng nhà".
- "Pháp lý": Chuẩn hóa về ĐÚNG 1 trong các giá trị sau hoặc null:
  + "Sổ đỏ/ Sổ hồng": khi có "sổ hồng", "sổ đỏ", "SHR", "sổ hồng riêng", "đã hoàn công", "công chứng sang tên ngay", "pháp lý chuẩn có sổ".
  + "Hợp đồng mua bán": khi ghi "HĐMB", "hợp đồng mua bán".
  + "Đang chờ sổ": khi ghi "đang chờ sổ", "chưa ra sổ", "đang làm sổ".
  + "Sổ đỏ/ Sổ hồng ( sử dụng chung)": khi ghi "sổ chung", "đồng sở hữu", "sử dụng chung".
  + "Vi bằng": khi ghi "vi bằng", "công chứng vi bằng".
  + "Giấy tờ tay kê khai": khi ghi "giấy tay", "kê khai 99".
- "Nội thất": Chuẩn hóa về ĐÚNG 1 trong 3 giá trị sau hoặc null:
  + "Đầy đủ": khi ghi "full nội thất", "đầy đủ nội thất", "nội thất cao cấp", "tặng toàn bộ nội thất", "chỉ việc xách vali vào ở" kèm liệt kê đồ đạc.
  + "Cơ bản": khi ghi "nội thất cơ bản", "nội thất dính tường", "hoàn thiện cơ bản".
  + "Không nội thất": khi ghi "nhà thô", "bàn giao thô", "nhà trống", "không nội thất", "chưa có nội thất".
"""

FIELD_HINTS = {
    "Mặt tiền": "float (mét) hoặc null",
    "Đường vào": "float (mét) hoặc null",
    "Số phòng ngủ": "int hoặc null",
    "Số phòng tắm, vệ sinh": "int hoặc null",
    "Số tầng": "int hoặc null",
    "Hướng nhà": "1 trong 8 hướng chuẩn hoặc null",
    "Hướng ban công": "1 trong 8 hướng chuẩn hoặc null",
    "Pháp lý": "1 trong 6 nhãn pháp lý chuẩn hoặc null",
    "Nội thất": '"Đầy đủ" | "Cơ bản" | "Không nội thất" | null',
}


def find_split_files() -> Tuple[str, str]:
    """Tu dong tim train_processed.csv va test_processed.csv trong /kaggle/input."""
    root = Path("/kaggle/input")
    trains = sorted(root.rglob("train_processed.csv"))
    tests = sorted(root.rglob("test_processed.csv"))
    if not trains or not tests:
        raise FileNotFoundError(
            f"Khong tim thay train_processed.csv/test_processed.csv trong {root}"
        )
    return str(trains[0]), str(tests[0])


def clean_url_slug(url: Any) -> str:
    if pd.isna(url) or not str(url).strip():
        return ""
    parsed = urlparse(str(url).strip())
    path = parsed.path.strip("/")
    return re.sub(r"-pr\d+$", "", path)


def build_user_prompt(row: pd.Series, missing_fields: List[str]) -> str:
    title = "" if pd.isna(row["Tiêu đề"]) else str(row["Tiêu đề"]).strip()
    desc = "" if pd.isna(row["Mô tả"]) else str(row["Mô tả"]).strip()
    url_slug = clean_url_slug(row["Link"])
    fields_spec = "\n".join([f'- "{f}": {FIELD_HINTS[f]}' for f in missing_fields])
    return (
        f"URL SLUG: {url_slug}\n"
        f"TIÊU ĐỀ: {title}\n"
        f"MÔ TẢ: {desc}\n\n"
        f"CÁC TRƯỜNG CẦN TRÍCH XUẤT (chỉ trả về JSON chứa đúng các key này):\n"
        f"{fields_spec}"
    )


def build_chat_prompt(tokenizer: Any, user_content: str, max_prompt_tokens: int) -> str:
    def _apply(text: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    prompt = _apply(user_content)
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(token_ids) > max_prompt_tokens:
        ratio = max_prompt_tokens / max(1, len(token_ids))
        cut_len = max(256, int(len(user_content) * ratio * 0.85))
        prompt = _apply(user_content[:cut_len])
    return prompt


def parse_json_output(raw_text: str) -> Dict[str, Any]:
    if not raw_text:
        return {}
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def parse_number(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().lower().replace(",", ".")
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else None


def normalize_direction(val: Any) -> Optional[str]:
    if val is None or not isinstance(val, str):
        return None
    s = re.sub(r"\s+", " ", val.strip())
    mapping = {
        "đông": "Đông", "tây": "Tây", "nam": "Nam", "bắc": "Bắc",
        "đông bắc": "Đông - Bắc", "đông - bắc": "Đông - Bắc", "đông-bắc": "Đông - Bắc",
        "đông nam": "Đông - Nam", "đông - nam": "Đông - Nam", "đông-nam": "Đông - Nam",
        "tây bắc": "Tây - Bắc", "tây - bắc": "Tây - Bắc", "tây-bắc": "Tây - Bắc",
        "tây nam": "Tây - Nam", "tây - nam": "Tây - Nam", "tây-nam": "Tây - Nam",
    }
    res = mapping.get(s.lower())
    return res if res in VALID_DIRECTIONS else None


def format_vietnamese_meters(num: float) -> str:
    if abs(num - round(num)) < 1e-6:
        return f"{int(round(num))} m"
    formatted = f"{num:.2f}".rstrip("0").rstrip(".").replace(".", ",")
    return f"{formatted} m"


def format_extracted_value(col: str, val: Any, as_numeric: bool = False) -> Any:
    if val is None or str(val).strip().lower() in {"", "null", "none", "nan", "không rõ", "n/a"}:
        return np.nan

    if col in ("Mặt tiền", "Đường vào"):
        num = parse_number(val)
        if num is None or num <= 0 or num > 150:
            return np.nan
        return float(round(num, 2)) if as_numeric else format_vietnamese_meters(num)

    if col in ("Số phòng ngủ", "Số phòng tắm, vệ sinh"):
        num = parse_number(val)
        if num is None or num < 1 or num > 100 or abs(num - round(num)) > 1e-6:
            return np.nan
        return int(round(num)) if as_numeric else f"{int(round(num))} phòng"

    if col == "Số tầng":
        num = parse_number(val)
        if num is None or num < 1 or num > 50 or abs(num - round(num)) > 1e-6:
            return np.nan
        return int(round(num)) if as_numeric else f"{int(round(num))} tầng"

    if col in ("Hướng nhà", "Hướng ban công"):
        norm = normalize_direction(str(val))
        return norm if norm is not None else np.nan

    if col == "Pháp lý":
        s = str(val).strip()
        if s in VALID_LEGAL:
            return s
        sl = s.lower()
        if "sử dụng chung" in sl or "sổ chung" in sl or "đồng sở hữu" in sl:
            return "Sổ đỏ/ Sổ hồng ( sử dụng chung)"
        if "vi bằng" in sl:
            return "Vi bằng"
        if "hợp đồng" in sl or "hđmb" in sl:
            return "Hợp đồng mua bán"
        if "chờ sổ" in sl:
            return "Đang chờ sổ"
        if ("giấy" in sl and "tay" in sl) or "kê khai" in sl:
            return "Giấy tờ tay kê khai"
        if "sổ" in sl or "shr" in sl:
            return "Sổ đỏ/ Sổ hồng"
        return np.nan

    if col == "Nội thất":
        s = str(val).strip()
        if s in VALID_FURNITURE:
            return s
        sl = s.lower()
        if "không" in sl or "thô" in sl or "trống" in sl:
            return "Không nội thất"
        if "đầy đủ" in sl or "full" in sl or "cao cấp" in sl:
            return "Đầy đủ"
        if "cơ bản" in sl or "căn bản" in sl:
            return "Cơ bản"
        return np.nan

    return np.nan


def detect_numeric_cols(df: pd.DataFrame, cols: List[str]) -> Dict[str, bool]:
    return {
        c: (
            bool(pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any())
            if c in NUMERIC_CANDIDATE_COLS
            else False
        )
        for c in cols
    }


def load_checkpoint(ckpt_path: str) -> Dict[int, Dict[str, Any]]:
    done: Dict[int, Dict[str, Any]] = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    done[int(rec["row_idx"])] = rec["extracted"]
    return done


class InferenceBackend:
    """Bo boc thong nhat vLLM hoac Transformers 4-bit cho moi DDP worker."""

    def __init__(
        self,
        model_id: str,
        fallback_model_id: str,
        quant_mode: str,
        max_model_len: int,
        max_tokens: int,
        tp_size: int = 1,
        sub_batch_size: int = 6,
    ) -> None:
        self.model_id = model_id
        self.fallback_model_id = fallback_model_id
        self.quant_mode = quant_mode
        self.max_model_len = max_model_len
        self.max_tokens = max_tokens
        self.tp_size = tp_size
        self.sub_batch_size = max(1, int(sub_batch_size))
        self.engine_name = "unknown"
        self.active_model = model_id
        self.llm = None
        self.hf_model = None
        self.tokenizer = None
        self._load()

    def _download_rank0_first(self, repo_id: str) -> None:
        from huggingface_hub import snapshot_download

        if is_main():
            print_rank0(f"[*] Rank 0 downloading snapshot for {repo_id}...")
            snapshot_download(repo_id=repo_id)
        barrier()

    def _load(self) -> None:
        if self.quant_mode == "transformers_4bit":
            pass
        else:
            try:
                from vllm import LLM, SamplingParams
                self.SamplingParams = SamplingParams
            except Exception:
                pass
        attempts: List[Tuple[str, str, Dict[str, Any]]] = []

        if self.quant_mode == "awq" and False:
            attempts.append((
                f"vllm_awq_tp{self.tp_size}",
                self.model_id,
                {
                    "dtype": "half",
                    "quantization": "awq",
                    "tensor_parallel_size": self.tp_size,
                    "gpu_memory_utilization": 0.90,
                    "max_model_len": self.max_model_len,
                    "enforce_eager": True,
                    "trust_remote_code": True,
                },
            ))
        if self.quant_mode != "transformers_4bit" and self.fallback_model_id:
            attempts.append((
                f"vllm_bnb_4bit_tp{self.tp_size}",
                self.fallback_model_id,
                {
                    "dtype": "half",
                    "quantization": "bitsandbytes",
                    "load_format": "bitsandbytes",
                    "tensor_parallel_size": self.tp_size,
                    "gpu_memory_utilization": 0.90,
                    "max_model_len": self.max_model_len,
                    "enforce_eager": True,
                    "trust_remote_code": True,
                },
            ))
        if self.quant_mode == "fp16_or_bnb":
            attempts.append((
                f"vllm_bnb_4bit_tp{self.tp_size}",
                self.model_id,
                {
                    "dtype": "half",
                    "quantization": "bitsandbytes",
                    "load_format": "bitsandbytes",
                    "tensor_parallel_size": self.tp_size,
                    "gpu_memory_utilization": 0.90,
                    "max_model_len": self.max_model_len,
                    "enforce_eager": True,
                    "trust_remote_code": True,
                },
            ))

        for tag, repo, kwargs in attempts:
            try:
                self._download_rank0_first(repo)
                print(f"[Rank {GLOBAL_RANK}] Initializing {tag} ({repo})...", flush=True)
                self.llm = LLM(model=repo, **kwargs)
                self.tokenizer = self.llm.get_tokenizer()
                self.engine_name = tag
                self.active_model = repo
                return
            except Exception as exc:
                print(f"[Rank {GLOBAL_RANK}] {tag} failed: {exc}", flush=True)
                self.llm = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        hf_repo = (
            self.fallback_model_id
            if (self.quant_mode == "awq" and self.fallback_model_id)
            else self.model_id
        )
        self._download_rank0_first(hf_repo)
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        print(f"[Rank {GLOBAL_RANK}] Fallback to transformers_4bit_nf4 ({hf_repo})...", flush=True)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(hf_repo, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.hf_model = AutoModelForCausalLM.from_pretrained(
            hf_repo,
            quantization_config=bnb_cfg,
            torch_dtype=torch.float16,
            device_map={"": 0},
            trust_remote_code=True,
        )
        self.hf_model.eval()
        self.engine_name = f"transformers_4bit_nf4_ddp{WORLD_SIZE}"
        self.active_model = hf_repo

    def _generate_chunk_safe(
        self, chunk: List[str], temperature: float, max_len_override: Optional[int] = None
    ) -> List[str]:
        if not chunk:
            return []
        max_prompt_len = max_len_override or (self.max_model_len - self.max_tokens)
        enc = None
        gen_ids = None
        try:
            enc = self.tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_prompt_len,
            ).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": self.max_tokens,
                "do_sample": temperature > 0.0,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "use_cache": True,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
            with torch.inference_mode():
                gen_ids = self.hf_model.generate(**enc, **gen_kwargs)
            decoded = [
                self.tokenizer.decode(row_ids[in_len:], skip_special_tokens=True)
                for row_ids in gen_ids
            ]
            del enc, gen_ids
            return decoded
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if "out of memory" not in str(exc).lower() and not isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            if enc is not None:
                del enc
            if gen_ids is not None:
                del gen_ids
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(chunk) > 1:
                mid = len(chunk) // 2
                print(
                    f"[Rank {GLOBAL_RANK}] CUDA OOM at sub_bs={len(chunk)}, backing off to {mid} + {len(chunk) - mid}",
                    flush=True,
                )
                return self._generate_chunk_safe(chunk[:mid], temperature, max_len_override) + self._generate_chunk_safe(
                    chunk[mid:], temperature, max_len_override
                )
            if max_prompt_len > 768:
                shorter_len = max(768, int(max_prompt_len * 0.65))
                print(
                    f"[Rank {GLOBAL_RANK}] CUDA OOM at sub_bs=1, retrying truncated max_length={shorter_len}",
                    flush=True,
                )
                return self._generate_chunk_safe(chunk, temperature, max_len_override=shorter_len)
            raise

    def generate(self, prompts: List[str], temperature: float = 0.0) -> List[str]:
        if self.llm is not None:
            params = self.SamplingParams(temperature=temperature, max_tokens=self.max_tokens)
            outputs = self.llm.generate(prompts, params, use_tqdm=False)
            return [o.outputs[0].text for o in outputs]

        texts: List[str] = []
        sub_bs = self.sub_batch_size
        for i in range(0, len(prompts), sub_bs):
            chunk = prompts[i : i + sub_bs]
            texts.extend(self._generate_chunk_safe(chunk, temperature))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return texts


def run_split_ddp(
    df: pd.DataFrame,
    split_name: str,
    backend: InferenceBackend,
    ckpt_dir: str,
    batch_size: int,
    max_prompt_tokens: int,
    deadline_ts: float,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    df_out = df.copy()
    cols_to_fill = [c for c in TARGET_COLS if c in df_out.columns]
    col_is_numeric = detect_numeric_cols(df_out, cols_to_fill)

    for c in cols_to_fill:
        if not col_is_numeric[c] and pd.api.types.is_numeric_dtype(df_out[c]):
            df_out[c] = df_out[c].astype(object)

    merged_ckpt_path = os.path.join(ckpt_dir, f"{split_name.lower()}_extracted.jsonl")
    rank_ckpt_path = os.path.join(ckpt_dir, f"{split_name.lower()}_rank{GLOBAL_RANK}.jsonl")

    existing_done = load_checkpoint(merged_ckpt_path)
    existing_done.update(load_checkpoint(rank_ckpt_path))

    todo_all: List[Tuple[int, List[str], str]] = []
    for idx, row in df_out.iterrows():
        missing_fields = [c for c in cols_to_fill if pd.isna(row[c])]
        if not missing_fields or int(idx) in existing_done:
            continue
        todo_all.append((int(idx), missing_fields, build_user_prompt(row, missing_fields)))

    # DDP Strided Slicing (Pattern 2): GPU 0 xu ly idx chan, GPU 1 xu ly idx le
    local_todo = todo_all[GLOBAL_RANK::WORLD_SIZE]
    local_todo.sort(key=lambda x: len(x[2]))  # Nhom do dai gan nhau de giam padding khi batching
    print(
        f"[{split_name}][Rank {GLOBAL_RANK}/{WORLD_SIZE}] Total rows={len(df_out)} | "
        f"Cached={len(existing_done)} | Local todo={len(local_todo)}/{len(todo_all)}",
        flush=True,
    )

    local_done: Dict[int, Dict[str, Any]] = {}
    json_ok = 0
    raw_count = 0
    t0 = time.perf_counter()

    with open(rank_ckpt_path, "a", encoding="utf-8") as ckpt_f:
        for start in range(0, len(local_todo), batch_size):
            if time.time() >= deadline_ts:
                print(
                    f"[{split_name}][Rank {GLOBAL_RANK}] Soft time limit reached cleanly; saving progress.",
                    flush=True,
                )
                break

            batch = local_todo[start : start + batch_size]
            prompts = [
                build_chat_prompt(backend.tokenizer, item[2], max_prompt_tokens)
                for item in batch
            ]
            raw_texts = backend.generate(prompts, temperature=0.0)

            retry_indices: List[int] = []
            batch_parsed: List[Dict[str, Any]] = []
            for i, raw_text in enumerate(raw_texts):
                raw_count += 1
                parsed = parse_json_output(raw_text)
                if parsed:
                    json_ok += 1
                elif raw_text.strip():
                    retry_indices.append(i)
                batch_parsed.append(parsed)

            if retry_indices and time.time() < deadline_ts:
                retry_prompts = [
                    build_chat_prompt(
                        backend.tokenizer,
                        batch[i][2]
                        + "\n\nLƯU Ý QUAN TRỌNG: CHỈ TRẢ VỀ JSON HỢP LỆ, KHÔNG VIẾT BẤT KỲ CHỮ NÀO KHÁC.",
                        max_prompt_tokens,
                    )
                    for i in retry_indices
                ]
                retry_texts = backend.generate(retry_prompts, temperature=0.2)
                for idx_in_batch, r_txt in zip(retry_indices, retry_texts):
                    parsed_retry = parse_json_output(r_txt)
                    if parsed_retry:
                        batch_parsed[idx_in_batch] = parsed_retry
                        json_ok += 1

            for (row_idx, missing_fields, _), parsed in zip(batch, batch_parsed):
                cleaned_record: Dict[str, Any] = {}
                for col in missing_fields:
                    val = format_extracted_value(
                        col, parsed.get(col), as_numeric=col_is_numeric[col]
                    )
                    cleaned_record[col] = None if pd.isna(val) else val
                local_done[row_idx] = cleaned_record
                ckpt_f.write(
                    json.dumps(
                        {"row_idx": int(row_idx), "extracted": cleaned_record},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            ckpt_f.flush()

            done_so_far = min(start + len(batch), len(local_todo))
            print(
                f"[{split_name}][Rank {GLOBAL_RANK}] {done_so_far}/{len(local_todo)} rows "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    local_elapsed = max(time.perf_counter() - t0, 1e-6)
    local_payload = {
        "done": local_done,
        "json_ok": json_ok,
        "raw_count": raw_count,
        "elapsed_sec": local_elapsed,
    }

    barrier()
    if IS_DDP:
        gathered: List[Optional[Dict[str, Any]]] = [None for _ in range(WORLD_SIZE)]
        dist.all_gather_object(gathered, local_payload)
    else:
        gathered = [local_payload]

    metrics: Dict[str, Any] = {}
    if is_main():
        full_done = dict(existing_done)
        total_json_ok = 0
        total_raw = 0
        max_worker_sec = 0.0
        for g in gathered:
            if not g:
                continue
            full_done.update(g["done"])
            total_json_ok += int(g["json_ok"])
            total_raw += int(g["raw_count"])
            max_worker_sec = max(max_worker_sec, float(g["elapsed_sec"]))

        with open(merged_ckpt_path, "w", encoding="utf-8") as mf:
            for r_idx in sorted(full_done):
                mf.write(
                    json.dumps(
                        {"row_idx": int(r_idx), "extracted": full_done[r_idx]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        filled_counts = {c: 0 for c in cols_to_fill}
        for row_idx, extracted in full_done.items():
            if row_idx not in df_out.index:
                continue
            for col, val in extracted.items():
                if col in df_out.columns and pd.isna(df_out.at[row_idx, col]) and val is not None:
                    df_out.at[row_idx, col] = val
                    filled_counts[col] += 1

        col_stats: Dict[str, Dict[str, Any]] = {}
        print_rank0(f"\n=== Ket qua dien khuyet ({split_name}) ===")
        for col in cols_to_fill:
            before_na = int(df[col].isna().sum())
            after_na = int(df_out[col].isna().sum())
            pct = (filled_counts[col] / before_na * 100.0) if before_na > 0 else 0.0
            col_stats[col] = {
                "filled": int(filled_counts[col]),
                "before_na": before_na,
                "after_na": after_na,
                "fill_rate_pct": round(pct, 2),
            }
            print_rank0(
                f"  - {col:<24}: {filled_counts[col]:>4}/{before_na:<4} ({pct:5.1f}%) | con khuyet: {after_na}"
            )

        metrics = {
            "total_rows": int(len(df_out)),
            "rows_processed_new": int(total_raw),
            "json_valid_count": int(total_json_ok),
            "json_valid_rate": round(total_json_ok / max(1, total_raw), 4),
            "wall_sec": round(max_worker_sec, 2),
            "rows_per_sec": round(total_raw / max(1e-6, max_worker_sec), 2),
            "columns": col_stats,
        }
    barrier()
    return df_out, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="DDP LLM Imputation on Kaggle 2x T4")
    parser.add_argument("--model", required=True)
    parser.add_argument("--fallback-model", default="")
    parser.add_argument("--quant-mode", default="awq", choices=["awq", "fp16_or_bnb", "transformers_4bit"])
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sub-batch-size", type=int, default=6)
    parser.add_argument("--max-model-len", type=int, default=1920)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--max-wall-sec", type=int, default=3250)
    parser.add_argument("--output-dir", default="/kaggle/working")
    args = parser.parse_args()

    run_start = time.perf_counter()
    deadline_ts = time.time() + args.max_wall_sec

    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    if is_main():
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)
    barrier()

    train_in, test_in = find_split_files()
    train_df = pd.read_csv(train_in)
    test_df = pd.read_csv(test_in)
    print_rank0(
        f"[*] Start {args.run_tag} | model={args.model} | world_size={WORLD_SIZE} | "
        f"sub_bs={args.sub_batch_size} | train={train_df.shape} | test={test_df.shape}"
    )

    backend = InferenceBackend(
        model_id=args.model,
        fallback_model_id=args.fallback_model,
        quant_mode=args.quant_mode,
        max_model_len=args.max_model_len,
        max_tokens=args.max_tokens,
        tp_size=1,
        sub_batch_size=args.sub_batch_size,
    )
    max_prompt_tokens = args.max_model_len - args.max_tokens - 64

    # Chay TEST (258 dong missing) truoc de bao dam 100% tap danh gia hoan tat, sau do danh thoi gian con lai cho TRAIN
    test_filled, test_metrics = run_split_ddp(
        test_df, "TEST", backend, ckpt_dir, args.batch_size, max_prompt_tokens, deadline_ts
    )
    train_filled, train_metrics = run_split_ddp(
        train_df, "TRAIN", backend, ckpt_dir, args.batch_size, max_prompt_tokens, deadline_ts
    )

    if is_main():
        train_out = os.path.join(args.output_dir, "train_filled.csv")
        test_out = os.path.join(args.output_dir, "test_filled.csv")
        train_filled.to_csv(train_out, index=False, encoding="utf-8-sig")
        test_filled.to_csv(test_out, index=False, encoding="utf-8-sig")

        summary = {
            "run_tag": args.run_tag,
            "requested_model": args.model,
            "active_model": backend.active_model,
            "engine": backend.engine_name,
            "world_size": WORLD_SIZE,
            "total_wall_sec": round(time.perf_counter() - run_start, 2),
            "train": train_metrics,
            "test": test_metrics,
        }
        summary_path = os.path.join(args.output_dir, "benchmark_summary.json")
        with open(summary_path, "w", encoding="utf-8") as sf:
            json.dump(summary, sf, ensure_ascii=False, indent=2)

        bundle_dir = os.path.join(args.output_dir, "_bundle")
        os.makedirs(os.path.join(bundle_dir, "checkpoints"), exist_ok=True)
        for fname in ["train_filled.csv", "test_filled.csv", "benchmark_summary.json"]:
            shutil.copy2(os.path.join(args.output_dir, fname), os.path.join(bundle_dir, fname))
        for fname in os.listdir(ckpt_dir):
            if fname.endswith(".jsonl"):
                shutil.copy2(os.path.join(ckpt_dir, fname), os.path.join(bundle_dir, "checkpoints", fname))

        zip_base = os.path.join(args.output_dir, "experiment_outputs")
        shutil.make_archive(zip_base, "zip", bundle_dir)
        shutil.rmtree(bundle_dir, ignore_errors=True)
        print_rank0(f"[+] Hoan tat! Output dong goi tai {zip_base}.zip | total={summary['total_wall_sec']}s")
    barrier()


if __name__ == "__main__":
    try:
        main()
    finally:
        if IS_DDP and dist.is_initialized():
            dist.destroy_process_group()
