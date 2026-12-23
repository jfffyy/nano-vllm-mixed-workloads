"""逐 token、逐 KV 头的 INT8 量化与分页读写参考实现。每层的 K 和 V 分别调用。"""

import torch


def quantize_kv(
    x: torch.Tensor, *, check_finite: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """输入 [..., heads, head_dim]，返回同形状的 INT8 数据和 [..., heads, 1] 的 FP32 scale。"""
    xf = x.float()
    if check_finite:
        # 读取异常位置会让 CPU 等待 GPU，仅在调试时开启。
        invalid = (~torch.isfinite(xf)).nonzero()
        if invalid.numel():
            raise ValueError(f"KV 输入在索引 {tuple(invalid[0].tolist())} 处含有 NaN 或 Inf")

    # 每个头只沿最后一维求最大绝对值，保留该维便于广播。
    peak = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak > 0, peak / 127.0, torch.ones_like(peak))

    # 先缩放和取整，再限制到对称范围。全零向量的 scale 为 1。
    q = (xf / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_kv(
    q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """先用 FP32 还原近似值，再按需转回 BF16 或 FP16。"""
    if scale.shape != q.shape[:-1] + (1,):
        raise ValueError("每个 KV 头需要一个 scale，且最后一维必须为 1")
    return (q.float() * scale).to(dtype)


def _check_pools(cache: torch.Tensor, scale_cache: torch.Tensor, indices: torch.Tensor) -> None:
    if cache.ndim != 4 or cache.shape[1] == 0:
        raise ValueError("单层 K 或 V 缓存的形状应为 [物理块数, 块大小, KV 头数, 头维度]")
    if scale_cache.shape != cache.shape[:-1] + (1,):
        raise ValueError("scale 池的前三维应与数据池一致，最后一维应为 1")
    if cache.dtype != torch.int8 or scale_cache.dtype != torch.float32:
        raise TypeError("数据池应为 INT8，scale 池应为 FP32")
    if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("槽位映射或单条请求的块表应为一维整数张量")
    if cache.device != scale_cache.device or indices.device != cache.device:
        raise ValueError("数据池、scale 池和索引必须在同一设备上")


@torch.no_grad()
def write_kv_cache(
    x: torch.Tensor,
    cache: torch.Tensor,
    scale_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """将 [token 数, KV 头数, 头维度] 的输入写入对应物理槽位，跳过 -1。"""
    _check_pools(cache, scale_cache, slot_mapping)
    num_blocks, block_size, heads, head_dim = cache.shape
    if x.shape != (slot_mapping.numel(), heads, head_dim) or x.device != cache.device:
        raise ValueError("输入的 token 数、KV 头形状或设备与写入目标不匹配")

    # -1 是补齐用的占位符，直接用它做索引会覆盖最后一个槽位。
    mask = slot_mapping != -1
    slots = slot_mapping[mask]
    if slots.numel() == 0:
        return
    if ((slots < 0) | (slots >= num_blocks * block_size)).any():
        raise ValueError("物理槽位越界")
    if slots.unique().numel() != slots.numel():
        raise ValueError("同一批不能重复写入同一物理槽位")

    q, scale = quantize_kv(x[mask])
    # view 共享原始存储。两次索引赋值使用同一组槽位。
    flat_cache = cache.view(-1, heads, head_dim)
    flat_scale = scale_cache.view(-1, heads, 1)
    flat_cache[slots] = q
    flat_scale[slots] = scale


def read_kv_cache(
    cache: torch.Tensor,
    scale_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """按单条请求的逻辑顺序还原前 seq_len 个 token，忽略块表末尾的补齐项。"""
    _check_pools(cache, scale_cache, block_table)
    num_blocks, block_size = cache.shape[:2]
    if not 0 <= seq_len <= block_table.numel() * block_size:
        raise ValueError("请求长度超出块表可表示的范围")
    used = block_table[:(seq_len + block_size - 1) // block_size]
    if ((used < 0) | (used >= num_blocks)).any():
        raise ValueError("有效块表中包含非法物理块号")

    positions = torch.arange(seq_len, device=cache.device)
    physical_blocks = used[positions // block_size]
    offsets = positions % block_size
    # 配对索引只取实际需要的行，避免读入最后一页里上个请求遗留的内容。
    q = cache[physical_blocks, offsets]
    scale = scale_cache[physical_blocks, offsets]
    return dequantize_kv(q, scale, dtype)
