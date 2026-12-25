"""分页 INT8 Split-KV Attention，每层每个请求计算最后一个 query。"""

from ctypes import c_char_p, c_float, c_int, c_void_p
from functools import cache, lru_cache
from math import isfinite
from pathlib import Path

import torch

from ._build import load_kernels

TILE_SIZES = (4, 8, 16, 32)
SPLIT_SIZES = (256, 128, 64, 32, 16)


def select_tile_size(group_size: int, kv_heads: int, seq_len: int, split_size: int) -> int:
    """按 GQA 分组和第一阶段线程块数量选择 TILE，阈值来自 RTX 5070 Ti 上的扫描。"""
    if type(group_size) is not int or not 1 <= group_size <= 32:
        raise ValueError("每个 KV 头应对应 1 到 32 个完整的 Q 头")
    if min(kv_heads, seq_len, split_size) < 1:
        raise ValueError("KV 头数、上下文长度和分段长度必须为正数")
    blocks = kv_heads * ((seq_len - 1) // split_size + 1)
    return _tile_for_grid(group_size, blocks, min(seq_len, split_size))


def _tile_for_grid(group_size: int, blocks: int, max_segment: int) -> int:
    # 线程块少时增大 TILE 可以减少同步次数。大分组优先控制寄存器占用。
    limit = 128 if group_size < 4 else 256
    if group_size > 8 or blocks > 2 * limit:
        target = 8
    elif blocks > limit:
        target = 16
    else:
        target = 32
    # 短分段避免分配远多于有效位置的线程组，XOR 归约只支持 2 的幂。
    cap = min(target, max_segment)
    return max((tile for tile in TILE_SIZES if tile <= cap), default=4)


# 同一步的各层通常使用相同形状。区分 int 和 float，避免缓存命中跳过类型校验。
@lru_cache(maxsize=256, typed=True)
def select_attention_config(
    group_size: int, kv_heads: int, seq_len: int, *,
    split_size: int | None = None, tile_size: int | None = None,
) -> tuple[int, int]:
    """返回实际的 (split_size, tile_size)。只使用 CPU 上的形状信息，支持分别指定参数。"""
    if type(group_size) is not int or not 1 <= group_size <= 32:
        raise ValueError("每个 KV 头应对应 1 到 32 个完整的 Q 头")
    if type(kv_heads) is not int or kv_heads < 1 or type(seq_len) is not int or not 1 <= seq_len < 2**31:
        raise ValueError("KV 头数和序列长度须为正整数，长度应在 int32 范围内")
    if tile_size is not None and (type(tile_size) is not int or tile_size not in TILE_SIZES):
        raise ValueError(f"tile_size 需为 None 或 {TILE_SIZES} 中的整数")
    if split_size is None:
        # 5070 Ti 实测的目标 Block 数。段越多，第一阶段越容易并行，但第二阶段合并越贵。
        if tile_size is not None:
            target = {4: 512, 8: 512, 16: 256, 32: 128}[tile_size]
        elif group_size >= 4:
            target = 128
        elif group_size > 1 and seq_len * kv_heads <= 2048 * 8:
            target = 256
        else:
            target = 512

        # 用向上取整后的真实 Block 数比较，避免刚跨过整段时直接把段长翻倍。
        # 分数相同优先长段，减少临时存储。手动指定 TILE 时无需比它更短的段。
        candidates = (size for size in SPLIT_SIZES if size >= (tile_size or 1))
        split_size = min(candidates, key=lambda size: abs(kv_heads * ((seq_len - 1) // size + 1) - target))
    elif type(split_size) is not int or not 1 <= split_size < 2**31:
        raise ValueError("split_size 需为正的 int32")
    if (seq_len - 1) // split_size + 1 > 65535:
        raise ValueError("Split 数量超出 Grid Y 上限，请增大 split_size")
    if tile_size is None:
        tile_size = select_tile_size(group_size, kv_heads, seq_len, split_size)
    return split_size, tile_size


@cache
def _load_attention(device: torch.device, large_group: bool, tile_size: int):
    # 32 个 Warp 共用一个 Block 时，编译器需要限制每个线程使用的寄存器数。
    defines = f"#define KV_TILE {tile_size}\n".encode()
    if large_group:
        defines += b"#define LARGE_GQA\n"
    lib, kernels = load_kernels(
        Path(__file__).with_suffix(".cu"), torch.cuda.get_device_capability(device), ("split_kv", "merge_kv"),
        defines,
    )
    launch = lib.launch_kv_attention
    launch.argtypes = [
        c_void_p, c_void_p,                       # 两个 CUDA 函数
        c_void_p, c_void_p, c_void_p,             # Q, K, V
        c_void_p, c_void_p, c_void_p,             # 两个 scale 池及块表
        c_void_p, c_void_p,                       # workspace, output
        c_int, c_int, c_int, c_int, c_int, c_int, # 页数、页大小、KV 头数、分组、长度、Split 大小
        c_float, c_int,                           # softmax_scale、是否输出 FP32
        c_void_p, c_void_p, c_void_p,             # 任务表、槽位到输入行、各行分段信息
        c_int, c_int, c_int, c_void_p,             # 块表宽度、请求数、总段数、当前流
    ]
    launch.restype = c_char_p
    return launch, kernels


def int8_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: int,
    *,
    softmax_scale: float = 128 ** -0.5,
    split_size: int | None = None,
    tile_size: int | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
    check_table: bool = True,
) -> torch.Tensor:
    """对已写入缓存的 [0, seq_len) 计算一次 Decode，包括当前 token。

    q 与输出为 [Q 头数, 128]，K/V 池形状 [物理块数, 块大小, KV 头数, 128]，
    两个 scale 池最后一维为 1。用于对照时可输出舍入前的 FP32 结果。
    split_size 控制每个线程块的分段长度。tile_size 控制分段内每轮处理的位置数，
    两者默认联合选择。固定 split_size 时沿用原来的 TILE 规则，也可单独指定 tile_size。
    默认检查有效页号，会同步 GPU。已校验块表的热路径可传 check_table=False，
    此时非法页由内核屏蔽并产生 NaN。调用方负责跨流的写后读依赖。
    """
    return _decode(q, k_cache, v_cache, k_scale, v_scale, block_table, seq_len,
                   softmax_scale, split_size, tile_size, output_dtype, check_table)


def _decode(
    q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    k_scale: torch.Tensor, v_scale: torch.Tensor, block_table: torch.Tensor,
    seq_len: int, softmax_scale: float, split_size: int | None, tile_size: int | None,
    output_dtype: torch.dtype, check_table: bool,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """两种入口共用参数校验和 CUDA 实现。多请求时 seq_len 表示该批的最大长度。"""
    tensors = (q, k_cache, v_cache, k_scale, v_scale, block_table)
    if not q.is_cuda or any(t.device != q.device or not t.is_contiguous() or t.requires_grad for t in tensors):
        raise ValueError("输入须为同一 CUDA 设备上的连续张量，且不参与梯度计算")
    if q.dtype != torch.bfloat16 or output_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("Q 须为 BF16，输出须为 BF16 或 FP32")
    if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
        raise TypeError("K/V 数据池须为 INT8")
    if k_cache.data_ptr() % 16 or v_cache.data_ptr() % 16:
        raise ValueError("K/V 数据池首地址须按 16 字节对齐")
    if k_scale.dtype != torch.float32 or v_scale.dtype != torch.float32:
        raise TypeError("K/V scale 须为 FP32")
    if block_table.ndim != (1 if batch is None else 2) or block_table.dtype != torch.int32:
        raise TypeError("块表须为 INT32，单请求为一维，多请求为二维")
    if q.ndim != block_table.ndim + 1 or q.size(-1) != 128 or k_cache.ndim != 4 or k_cache.size(-1) != 128:
        raise ValueError("Q 需匹配块表的批次维度，K/V 池需为四维，head_dim 固定为 128")
    if k_cache.shape != v_cache.shape or k_cache.numel() == 0:
        raise ValueError("K/V 池必须非空且形状相同")
    if k_scale.shape != k_cache.shape[:-1] + (1,) or v_scale.shape != k_scale.shape:
        raise ValueError("每个 token 的每个 KV 头需要独立的 K/V scale")
    pages, page_size, heads, _ = k_cache.shape
    group, remainder = divmod(q.size(-2), heads)
    if remainder or not 1 <= group <= 32:
        raise ValueError("每个 KV 头应对应 1 到 32 个完整的 Q 头")
    width = block_table.size(-1)
    if type(seq_len) is not int or not 1 <= seq_len <= width * page_size:
        raise ValueError("seq_len 超出块表可表示的长度")
    if max(pages, page_size, q.size(-2), seq_len, width) >= 2**31:
        raise ValueError("索引超出 int32 范围")
    if not isfinite(softmax_scale) or not 0 < softmax_scale <= torch.finfo(torch.float32).max:
        raise ValueError("softmax_scale 需为有限正数")
    if batch is None:
        split_size, tile_size = select_attention_config(
            group, heads, seq_len, split_size=split_size, tile_size=tile_size,
        )
        splits = (seq_len - 1) // split_size + 1
        batch_size = 1
        metadata = (None, None, None)
    else:
        tasks, slot_to_row, requests = batch
        batch_size, splits = requests.size(0), tasks.size(0)
        if q.size(0) != batch_size or block_table.size(0) != batch_size:
            raise ValueError("Q、块表和已准备的请求数不一致")
        if q.device != tasks.device:
            raise ValueError("批次和 Q 必须在同一 CUDA 设备上")
        assert split_size is not None  # prepare 已按此段长构建任务表
        if tile_size is None:
            tile_size = _tile_for_grid(group, heads * splits, min(seq_len, split_size))
        elif type(tile_size) is not int or tile_size not in TILE_SIZES:
            raise ValueError(f"tile_size 需为 None 或 {TILE_SIZES} 中的整数")
        metadata = (tasks.data_ptr(), slot_to_row.data_ptr(), requests.data_ptr())
    if check_table:
        used = block_table[..., :(seq_len - 1) // page_size + 1]
        invalid = (used < 0) | (used >= pages)
        if batch is not None:
            # 短请求尾部允许 -1 填充。只检查每行真正使用的页。
            starts = torch.arange(used.size(1), device=q.device) * page_size
            invalid &= starts < batch[2][:, :1]
        if invalid.any():
            raise ValueError("有效物理页号越界")

    with torch.cuda.device(q.device):
        launch, kernels = _load_attention(q.device, group > 8, tile_size)
        stream = torch.cuda.current_stream()
        workspace = torch.empty((q.size(-2), splits, 130), device=q.device, dtype=torch.float32)
        output = torch.empty_like(q, dtype=output_dtype)
        for tensor in tensors:
            tensor.record_stream(stream)
        if batch is not None:
            for tensor in batch:
                tensor.record_stream(stream)
        error = launch(
            *kernels, *(t.data_ptr() for t in tensors), workspace.data_ptr(), output.data_ptr(),
            pages, page_size, heads, group, seq_len, split_size, softmax_scale,
            int(output_dtype == torch.float32), *metadata, width, batch_size, splits, stream.cuda_stream,
        )
        if error is not None:
            raise RuntimeError("Split-KV Attention 启动失败\n" + error.decode(errors="replace"))
        return output
