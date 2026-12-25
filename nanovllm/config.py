import os
from dataclasses import dataclass
from typing import Literal
import torch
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
    # KV Cache 写时复制后端，默认保留 PyTorch 的逐任务复制。
    cow_backend: Literal["torch", "cuda", "cuda_prefix"] = "torch"
    kv_cache_dtype: Literal["auto", "int8"] = "auto"

    def __post_init__(self):
        if self.kv_cache_dtype not in ("auto", "int8"):
            raise ValueError("kv_cache_dtype 必须是 auto 或 int8")
        if self.prefix_sharing not in ("off", "defer", "in_batch"):
            raise ValueError("prefix_sharing 必须是 off、defer 或 in_batch")
        if self.cow_backend not in ("torch", "cuda", "cuda_prefix"):
            raise ValueError("cow_backend 必须是 torch、cuda 或 cuda_prefix")
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        if self.kv_cache_dtype == "int8":
            hf = self.hf_config
            dim = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
            if hf.dtype != torch.bfloat16 or dim != 128:
                raise ValueError("INT8 KV Cache 目前需要 BF16 模型且 head_dim=128")
            group, extra = divmod(hf.num_attention_heads, hf.num_key_value_heads)
            if extra or not 1 <= group <= 32 or hf.num_key_value_heads % self.tensor_parallel_size:
                raise ValueError("INT8 KV Cache 需要每卡完整 KV 头，且每个 KV 头对应 1 到 32 个 Q 头")
            if min(self.max_num_seqs, self.max_num_batched_tokens) > 65535:
                raise ValueError("INT8 Decode 的并发数超过 Grid Y 上限")
            # 每轮的任务指针和 Grid 都可能变化，不能重放固定形状的 Decode 图。
            self.enforce_eager = True
