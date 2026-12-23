"""在 PyTorch 当前 CUDA 流中批量执行 KV Cache 写时复制。"""

import ctypes
from ctypes import c_char_p, c_int, c_void_p
from functools import cache
from pathlib import Path

import torch

from ._build import load_library

CopyTasks = tuple[tuple[int, int, int], ...]
_THREADS_PER_BLOCK = 256


def _check(error: bytes | None) -> None:
    if error is not None:
        raise RuntimeError("KV Cache CUDA 复制失败\n" + error.decode(errors="replace"))


@cache
def _load_kernel(device: torch.device, use_vectorized: bool, use_prefix: bool, scale_bytes: int):
    # 调用方已切换到 cache 所在的设备，函数句柄只在这个 CUDA 上下文中使用。
    lib = load_library()
    lib.load_copy_kv.argtypes = [c_char_p, c_char_p, ctypes.POINTER(c_void_p)]
    lib.load_copy_kv.restype = c_char_p
    lib.launch_copy_kv.argtypes = [
        c_void_p, c_void_p, c_void_p, c_void_p,  # kernel, cache, scales, tasks
        c_int,                           # scale_units_per_token
        c_int, c_int, c_int,             # block_size, units_per_token, num_blocks
        c_int, c_int, c_int,             # max_count, num_layers, num_tasks
        c_int, c_int, c_void_p,          # prefix_blocks, threads, stream
    ]
    lib.launch_copy_kv.restype = c_char_p

    major, minor = torch.cuda.get_device_capability(device)
    arch = f"--gpu-architecture=sm_{major}{minor}".encode()
    source = Path(__file__).with_suffix(".cu").read_bytes()
    # 按设备、复制宽度和任务布局分别编译与缓存。
    source = f"#define KV_COPY_SCALE_BYTES {scale_bytes}\n".encode() + source
    if use_vectorized:
        source = b"#define KV_COPY_VEC16\n" + source
    if use_prefix:
        source = b"#define KV_COPY_PREFIX\n" + source
    kernel = c_void_p()
    _check(lib.load_copy_kv(source, arch, ctypes.byref(kernel)))
    return lib.launch_copy_kv, kernel


def _validate_tasks(tasks: CopyTasks, num_blocks: int, block_size: int) -> int:
    """在 CPU 端排除越界和同一批次的读写冲突，返回最长任务的 token 数。"""
    sources = set()
    destinations = set()
    max_count = 0
    for src, dst, count in tasks:
        if type(src) is not int or type(dst) is not int or type(count) is not int:
            raise TypeError("任务的 src、dst 和 count 必须是整数")
        if not (0 <= src < num_blocks and 0 <= dst < num_blocks):
            raise ValueError("物理块编号越界")
        if not 1 <= count <= block_size:
            raise ValueError("复制长度必须在 1 到 block_size 之间")
        if dst in destinations:
            raise ValueError("同一批任务不能写入同一个目标块")
        sources.add(src)
        destinations.add(dst)
        max_count = max(max_count, count)
    if sources & destinations:
        raise ValueError("同一批任务的源块和目标块不能重叠")
    return max_count


def _build_block_prefix(tasks: CopyTasks, units_per_token: int) -> list[int]:
    """按任务分别向上取整，保证同一个 CUDA 线程块只服务一个复制任务。"""
    prefix = [0]
    for _, _, count in tasks:
        units = count * units_per_token
        blocks = (units + _THREADS_PER_BLOCK - 1) // _THREADS_PER_BLOCK
        prefix.append(prefix[-1] + blocks)
    if prefix[-1] >= 2**31:
        raise ValueError("复制任务的线程块总数超出 Grid X 的范围")
    return prefix


def _scale_copy_bytes(kv_cache: torch.Tensor, scale_cache: torch.Tensor | None) -> int:
    """按 FP32 scale 的首地址和每个 token 的字节数选择复制宽度。"""
    if kv_cache.dtype != torch.int8:
        if scale_cache is not None:
            raise ValueError("只有 INT8 KV Cache 需要 scale 池")
        return 0
    if scale_cache is None or scale_cache.shape != kv_cache.shape[:-1] + (1,):
        raise ValueError("INT8 KV Cache 需要同布局、最后一维为 1 的 scale 池")
    if scale_cache.dtype != torch.float32:
        raise TypeError("scale 池必须为 FP32")
    if scale_cache.device != kv_cache.device or not scale_cache.is_contiguous() or scale_cache.requires_grad:
        raise ValueError("scale 池必须连续、不参与梯度计算，且与 KV Cache 在同一设备上")
    start, scale_start = kv_cache.data_ptr(), scale_cache.data_ptr()
    if start < scale_start + scale_cache.nbytes and scale_start < start + kv_cache.nbytes:
        raise ValueError("INT8 数据池和 scale 池不能重叠")
    token_bytes = scale_cache.size(-2) * scale_cache.element_size()
    for width in (16, 8, 4):
        if scale_start % width == 0 and token_bytes % width == 0:
            return width
    raise ValueError("scale 池的首地址必须按 4 字节对齐")


class CudaBlockCopier:
    """批量复制各层的 K/V 前缀。INT8 数据和对应的 FP32 scale 在同一内核中复制。"""

    def __init__(
        self, kv_cache: torch.Tensor, max_num_seqs: int, *,
        use_prefix: bool = False, scale_cache: torch.Tensor | None = None,
    ):
        if not kv_cache.is_cuda or not kv_cache.is_contiguous() or kv_cache.requires_grad:
            raise ValueError("需要连续且不参与梯度计算的 CUDA KV Cache")
        if kv_cache.dtype not in (torch.float16, torch.bfloat16, torch.int8):
            raise TypeError("KV Cache 仅支持 FP16、BF16 和 INT8")
        if kv_cache.ndim != 6 or kv_cache.size(0) != 2 or kv_cache.numel() == 0:
            raise ValueError("KV Cache 形状应为 [2, layers, blocks, block_size, heads, head_dim]")
        _, layers, blocks, block_size, heads, head_dim = kv_cache.shape
        token_size = heads * head_dim
        if 2 * layers > 65535 or max(blocks, block_size * token_size) >= 2**31:
            raise ValueError("KV Cache 超出 Grid 或 32 位索引范围")
        if not 1 <= max_num_seqs < 2**31:
            raise ValueError("任务容量必须为正且能用 int32 表示")
        if not use_prefix and max_num_seqs > 65535:
            raise ValueError("任务容量超出 Grid Z 的范围")

        self._cache = kv_cache
        self._scale_cache = scale_cache
        self._scale_bytes = _scale_copy_bytes(kv_cache, scale_cache)
        self._scale_units_per_token = heads * 4 // self._scale_bytes if self._scale_bytes else 0
        self._capacity = max_num_seqs
        self._use_prefix = use_prefix
        # 一个 uint4 可容纳 16 个 INT8 或 8 个 FP16/BF16 元素。
        token_bytes = token_size * kv_cache.element_size()
        self._use_vectorized = kv_cache.data_ptr() % 16 == 0 and token_bytes % 16 == 0
        self._units_per_token = token_bytes // 16 if self._use_vectorized else token_size
        self._buffers: dict[int, torch.Tensor] = {}
        with torch.cuda.device(kv_cache.device):
            self._launch_units, self._kernel = _load_kernel(
                kv_cache.device, self._use_vectorized, use_prefix, self._scale_bytes,
            )
            self._task_buffer(torch.cuda.current_stream())

    def _task_buffer(self, stream: torch.cuda.Stream) -> torch.Tensor:
        # 同一条流上，下一轮上传一定排在上一轮内核之后。不同流分别分配。
        if stream.cuda_stream not in self._buffers:
            self._buffers[stream.cuda_stream] = torch.empty(
                (self._capacity, 4 if self._use_prefix else 3), dtype=torch.int32, device=self._cache.device
            )
        return self._buffers[stream.cuda_stream]

    @torch.inference_mode()
    def copy_blocks(self, copy_tasks: CopyTasks) -> None:
        """原地复制各层 K 和 V 的指定前缀。跨流使用同一缓存时由调用方建立依赖。"""
        if not copy_tasks:
            return
        if len(copy_tasks) > self._capacity:
            raise ValueError("复制任务数超过 max_num_seqs")
        kv_cache = self._cache
        _, layers, blocks, block_size, _, _ = kv_cache.shape
        max_count = _validate_tasks(copy_tasks, blocks, block_size)
        prefix_blocks = 0
        rows: tuple[tuple[int, ...], ...] = copy_tasks
        if self._use_prefix:
            prefix = _build_block_prefix(copy_tasks, self._units_per_token)
            # 第四列是任务 i 的起始线程块 prefix[i]，与任务一起上传。
            # 最后一项是 Grid X 的大小，CPU 启动内核时直接使用。
            rows = tuple((*task, prefix[i]) for i, task in enumerate(copy_tasks))
            prefix_blocks = prefix[-1]

        with torch.cuda.device(kv_cache.device):
            stream = torch.cuda.current_stream()
            # 只上传任务描述。每次创建独立的锁页源张量，避免 CPU 改写还在传输的数据。
            host = torch.tensor(rows, dtype=torch.int32, device="cpu", pin_memory=True)
            tasks = self._task_buffer(stream)[:len(copy_tasks)]
            tasks.copy_(host, non_blocking=True)

            # 原始指针交给 CUDA 驱动，两个缓存池都要在当前流执行完成前保持有效。
            kv_cache.record_stream(stream)
            scale_ptr = None
            if self._scale_cache is not None:
                self._scale_cache.record_stream(stream)
                scale_ptr = self._scale_cache.data_ptr()
            _check(self._launch_units(
                self._kernel, kv_cache.data_ptr(), scale_ptr, tasks.data_ptr(),
                self._scale_units_per_token,
                block_size, self._units_per_token, blocks,
                max_count, layers, len(copy_tasks), prefix_blocks, _THREADS_PER_BLOCK, stream.cuda_stream,
            ))
