from collections import OrderedDict
from collections.abc import Iterator
from enum import Enum, auto

import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


# (逻辑块位置, 链式哈希) -> 本轮负责写入该块的请求。仅在组批期间持有。
PendingPrefixes = dict[tuple[int, int], Sequence]


class AllocationStatus(Enum):
    WAIT_FOR_PREFIX = auto()


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        # 用键保存空闲块 ID，按释放顺序分配。块对象由 self.blocks 统一管理。
        self.free_block_ids: OrderedDict[int, None] = OrderedDict.fromkeys(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _full_block_hash(self, seq: Sequence, i: int, token_ids: list[int], prefix: int) -> int:
        """在查找、临时登记和正式发布之间复用哈希。哈希存在不代表 KV 已就绪。"""
        if i not in seq.block_hashes:
            seq.block_hashes[i] = self.compute_hash(token_ids, prefix)
        return seq.block_hashes[i]

    def _allocate_block(self) -> int:
        block_id, _ = self.free_block_ids.popitem(last=False)
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids[block_id] = None

    def can_allocate(
        self,
        seq: Sequence,
        *,
        reserved_blocks: int = 0,
        remaining: int = 0,
        pending_prefixes: PendingPrefixes | None = None,
        share_pending: bool = False,
    ) -> list[int] | AllocationStatus | None:
        """返回可复用的物理块 ID，未命中时返回空列表，容量不足时返回 None。

        本轮的写入者已确定时，可选择等待下一轮，或直接引用其完整块。
        """
        h = -1
        cached_block_ids: list[int] = []
        num_new_blocks = seq.num_blocks
        using_pending = False
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self._full_block_hash(seq, i, token_ids, h)
            # 全局缓存只取连续前缀。首次未命中后，只沿本轮已选请求的块表继续匹配。
            block_id = -1 if using_pending else self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                writer = pending_prefixes.get((i, h)) if pending_prefixes else None
                if writer is None or writer.block(i) != token_ids:
                    break
                if i and writer.block_table[i - 1] != cached_block_ids[-1]:
                    break
                if not share_pending:
                    return AllocationStatus.WAIT_FOR_PREFIX
                block_id = writer.block_table[i]
                using_pending = True
            cached_block_ids.append(block_id)
            if block_id in self.used_block_ids:
                num_new_blocks -= 1

        if reserved_blocks and seq.num_completion_tokens + 1 == seq.max_tokens:
            uncached_tokens = seq.num_tokens - len(cached_block_ids) * self.block_size
            if uncached_tokens <= remaining:
                reserved_blocks = 0

        if len(self.free_block_ids) < num_new_blocks + reserved_blocks:
            return None
        return cached_block_ids

    def allocate(self, seq: Sequence, cached_block_ids: list[int]):
        assert not seq.block_table
        for block_id in cached_block_ids:
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                self.free_block_ids.pop(block_id)
                block.ref_count = 1
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for _ in range(len(cached_block_ids), seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        # 这些位置由已完成的前缀或同批写入者提供，本请求只为后缀生成写入槽位。
        seq.num_cached_tokens = len(cached_block_ids) * self.block_size

    def fork(self, parent: Sequence, child: Sequence):
        """让子请求共享父请求的 KV Cache。"""
        # 确保子请求尚未分配物理块
        assert not child.block_table
        # 子请求只生成自己的一个回答，不能继承父请求的分支数量。
        child.n = 1
        # 复制块表
        child.block_table = parent.block_table.copy()
        child.num_cached_tokens = parent.num_cached_tokens
        # 增加每个物理块的引用计数
        for block_id in child.block_table:
            self.blocks[block_id].ref_count += 1

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def needs_cow(self, seq: Sequence) -> bool:
        """判断当前请求写入下一个 token 时是否需要写时复制。"""
        if not seq.block_table:
            return False
        block_id = seq.block_table[-1]
        block = self.blocks[block_id]

        cached = seq.num_cached_tokens % self.block_size

        return cached > 0 and block.ref_count > 1

    def can_append(self, seq: Sequence) -> bool:
        need_new_block = len(seq) % self.block_size == 1
        need_cow = self.needs_cow(seq)
        return len(self.free_block_ids) >=  (need_new_block or need_cow)

    def need_reserve(self, seq: Sequence) -> bool:
        """判断本轮已选中的 Decode 请求是否需要为下一轮预留 KV Block。"""
        return (
            len(seq) % self.block_size == 0
            and seq.num_completion_tokens + 1 < seq.max_tokens
        )

    def may_append(self, seq: Sequence)-> tuple[int,int,int]|None:
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())
        elif self.needs_cow(seq):
            old_id = seq.block_table[-1]
            new_id = self._allocate_block()
            self.blocks[old_id].ref_count -= 1
            seq.block_table[-1] = new_id

            count = seq.num_cached_tokens % self.block_size
            return old_id, new_id, count
        return None


    def completed_blocks(self, seq: Sequence) -> Iterator[tuple[int, int, list[int]]]:
        """按顺序枚举本轮将填满的块，部分写入的尾块要等后续轮次。"""
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end:
            return
        # 同批共享时前一块尚未发布，查询阶段已在本请求中记下它的链式哈希。
        h = -1
        if start:
            previous = seq.block_table[start - 1]
            h = seq.block_hashes.get(start - 1, self.blocks[previous].hash)
        for i in range(start, end):
            token_ids = seq.block(i)
            h = self._full_block_hash(seq, i, token_ids, h)
            yield i, h, token_ids

    def hash_blocks(self, seq: Sequence):
        for i, h, token_ids in self.completed_blocks(seq):
            block = self.blocks[seq.block_table[i]]
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
