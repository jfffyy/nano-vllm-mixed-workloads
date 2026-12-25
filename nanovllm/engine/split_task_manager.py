"""在 CPU 上维护多请求 Split-KV 的任务表，供同一轮 Decode 的各层复用。"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SplitInfo:
    seq_id: int       # 请求编号
    local_split: int  # 这个请求内部的分段编号，从 0 开始


class SplitTaskManager:
    def __init__(self) -> None:
        # 全局下标 -> 任务。交换删除后，同一请求的任务可以不相邻。
        self.tasks: list[SplitInfo] = []
        # positions[seq_id][local_split] -> 当前全局下标
        self.positions: dict[int, list[int]] = {}
        # 同一个下标改动多次，只需要同步最终值。
        self.dirty_indices: set[int] = set()

    def add_split(self, seq_id: int) -> None:
        """给请求追加一段，新请求从第 0 段开始。"""
        if type(seq_id) is not int or not 0 <= seq_id < 2**31:
            raise ValueError("GPU 映射表的 seq_id 必须是非负 int32")
        indices = self.positions.setdefault(seq_id, [])
        index = len(self.tasks)
        local_split = len(indices)

        self.tasks.append(SplitInfo(seq_id, local_split))
        indices.append(index)
        self.dirty_indices.add(index)

    def update_seq(self, seq_id: int, seq_len: int, split_size: int) -> None:
        """按有效长度调整段数。长度为 0 时移除请求，段数不变时复用原映射。"""
        if type(seq_len) is not int or seq_len < 0:
            raise ValueError("seq_len 必须是非负整数")
        if type(split_size) is not int or split_size <= 0:
            raise ValueError("split_size 必须是正整数")

        required = (seq_len + split_size - 1) // split_size
        current = len(self.positions.get(seq_id, ()))
        if required < current:
            self._trim(seq_id, required)
        else:
            for _ in range(required - current):
                self.add_split(seq_id)

    def remove_seq(self, seq_id: int) -> None:
        """删除请求的所有分段，已移除的请求无需重复处理。"""
        self._trim(seq_id, 0)

    def _trim(self, seq_id: int, keep: int) -> None:
        """按局部编号从后往前删，只保留前 keep 段。"""
        indices = self.positions.get(seq_id)
        if indices is None:
            return

        while len(indices) > keep:
            index = indices.pop()
            last_index = len(self.tasks) - 1
            last = self.tasks.pop()
            self.dirty_indices.discard(last_index)

            if index != last_index:
                # 用全局末尾的任务填空。它也可能属于正在缩短的请求。
                self.tasks[index] = last
                self.positions[last.seq_id][last.local_split] = index
                self.dirty_indices.add(index)

        if not indices:
            del self.positions[seq_id]

    def get_updates(self) -> tuple[int, list[tuple[int, int, int]]]:
        """返回有效任务数和待写入的 (全局下标, 请求编号, 局部分段编号)。

        只删除末尾任务时，更新列表可以为空，仍要使用新的有效任务数。
        读取不清空标记，提交失败时可重试。
        """
        updates: list[tuple[int, int, int]] = []
        for index in self.dirty_indices:
            # Python 的负下标合法，但交给 CUDA 会写到表首之前。
            if not 0 <= index < len(self.tasks):
                raise ValueError("Split 更新下标越界")
            task = self.tasks[index]
            updates.append((index, task.seq_id, task.local_split))
        return len(self.tasks), updates

    def mark_synced(self) -> None:
        """成功提交更新后、下一次增删任务前调用。"""
        self.dirty_indices.clear()
