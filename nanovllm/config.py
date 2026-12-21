import os
from dataclasses import dataclass
from typing import Literal
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    decode_first: bool = False
    enable_kv_reservation: bool = False  # Decode 优先时，为下一轮可能跨块的请求预留空间
    # 仅控制本轮新产生的前缀，之前已完成的 KV 缓存始终可以复用。
    prefix_sharing: Literal["off", "defer", "in_batch"] = "defer"

    def __post_init__(self):
        if self.prefix_sharing not in ("off", "defer", "in_batch"):
            raise ValueError("prefix_sharing 必须是 off、defer 或 in_batch")
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
