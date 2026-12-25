"""把 CPU 上的 Split 映射同步到一张常驻显存的 int32 表。"""

from ctypes import c_char_p, c_int, c_void_p
from functools import cache
from pathlib import Path

import torch

from nanovllm.engine.split_task_manager import SplitTaskManager
from ._build import load_kernels


@cache
def _load_scatter(device: torch.device):
    lib, (kernel,) = load_kernels(
        Path(__file__).with_suffix(".cu"), torch.cuda.get_device_capability(device), ("scatter_splits",),
    )
    launch = lib.launch_split_scatter
    launch.argtypes = [c_void_p, c_void_p, c_void_p, c_int, c_void_p]
    launch.restype = c_char_p
    return launch, kernel


class CudaSplitTable:
    """一个管理器对应一张 GPU 表，由 sync 独占消费它的脏下标。

    在 PyTorch 当前流上提交更新。跨流时，调用方需保证上轮读取结束后再改写。
    预计节省的传输字节数超过 min_saved_bytes 时使用 Scatter，默认值来自本机 WSL 实测。
    """

    def __init__(
        self, manager: SplitTaskManager, capacity: int, device: str | torch.device = "cuda",
        *, min_saved_bytes: int = 4096,
    ):
        if type(capacity) is not int or not 1 <= capacity < 2**31:
            raise ValueError("capacity 必须是正的 int32")
        if type(min_saved_bytes) is not int or min_saved_bytes < 0:
            raise ValueError("min_saved_bytes 必须是非负整数")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Split 任务表需要 CUDA 设备")
        self._manager = manager
        self._min_saved_bytes = min_saved_bytes
        self._table = torch.empty((capacity, 2), device=device, dtype=torch.int32)
        self._updates = torch.empty((capacity, 3), device=device, dtype=torch.int32)
        self._initialized = False
        with torch.cuda.device(self._table.device):
            self._launch, self._kernel = _load_scatter(self._table.device)

    def sync(self) -> torch.Tensor:
        """返回 [有效任务数, 2] 的视图。两列分别是请求编号和局部分段编号。

        只在调度更新后调用一次，各层可复用返回值。下次同步会原地改写此表。
        """
        manager = self._manager
        count = len(manager.tasks)
        if count > self._table.size(0):
            raise ValueError("Split 任务数超过 GPU 表容量")
        active = self._table[:count]
        dirty = len(manager.dirty_indices)
        if count == 0 or (self._initialized and dirty == 0):
            # 删除表尾只改变有效长度，旧数据可以保留在视图之外。
            self._initialized = True
            return active

        with torch.cuda.device(active.device):
            stream = torch.cuda.current_stream()
            active.record_stream(stream)
            # 增量每行 3 个 int32，全量每行 2 个。小表节省的传输时间可能抵不过启动开销。
            saved_bytes = count * 8 - dirty * 12
            if not self._initialized or saved_bytes <= self._min_saved_bytes:
                rows = [(task.seq_id, task.local_split) for task in manager.tasks]
                host = torch.tensor(rows, device="cpu", dtype=torch.int32, pin_memory=True)
                active.copy_(host, non_blocking=True)
            else:
                _, updates = manager.get_updates()
                self._scatter(updates, stream)

        # 上传或内核提交失败时保留脏下标，允许下一次重试。
        manager.mark_synced()
        self._initialized = True
        return active

    def _scatter(self, updates: list[tuple[int, int, int]], stream: torch.cuda.Stream) -> None:
        # 独立的锁页源张量避免 CPU 提前改写尚在传输的数据。
        host = torch.tensor(updates, device="cpu", dtype=torch.int32, pin_memory=True)
        pending = self._updates[:len(updates)]
        pending.record_stream(stream)
        pending.copy_(host, non_blocking=True)
        error = self._launch(
            self._kernel, self._table.data_ptr(), pending.data_ptr(), len(updates), stream.cuda_stream,
        )
        if error is not None:
            raise RuntimeError("Split 映射更新失败\n" + error.decode(errors="replace"))
