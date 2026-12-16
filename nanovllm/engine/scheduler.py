from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from dataclasses import dataclass

@dataclass(frozen=True)
class StepItem:
    """描述单个请求在当前调度轮次中的执行任务。"""

    seq_id: int         # 请求唯一编号
    start: int          # 本轮计算的起始位置
    count: int          # 本轮计算的 token 数量
    is_decode: bool     # 是否属于 Decode 阶段
    needs_sample: bool  # 本轮结束后是否需要采样

@dataclass(frozen=True)
class StepPlan:
    """描述当前调度轮次中整个 batch 的执行计划。"""

    items: tuple[StepItem, ...]

    @property
    def prefill_tokens(self) -> int:
        """本轮 Prefill 的 token 总数。"""
        return sum(
            item.count for item in self.items
            if not item.is_decode
        )

    @property
    def decode_tokens(self) -> int:
        """本轮 Decode 的 token 总数。"""
        return sum(
            item.count for item in self.items
            if item.is_decode
        )

    @property
    def total_tokens(self) -> int:
        """本轮调度的 token 总数。"""
        return self.decode_tokens + self.prefill_tokens

class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def _build_plan(self, seqs: list[Sequence]) -> StepPlan:
        """根据本轮选中的请求生成调度计划。"""
        items = []

        for seq in seqs:
            start = seq.num_cached_tokens
            count = seq.num_scheduled_tokens
            assert 0 <= start < start + count <= seq.num_tokens, "Token 计算范围越界"
            item = StepItem(
                seq_id=seq.seq_id,
                start=start,
                count=count,
                is_decode=not seq.is_prefill,
                needs_sample=start + count == seq.num_tokens
            )

            items.append(item)

        plan = StepPlan(items=tuple(items))
        # 检查请求是否重复
        seq_ids = [item.seq_id for item in plan.items]
        assert len(set(seq_ids)) == len(seq_ids), "存在重复调度的请求"
        # 检查 Token 总预算
        assert plan.total_tokens <= self.max_num_batched_tokens, "超过 Token 预算"
        # 检查最大并发数
        assert len(plan.items) <= self.max_num_seqs, "超过最大请求数量"
        return plan

    def schedule(self) -> tuple[list[Sequence], StepPlan]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, self._build_plan(scheduled_seqs)

        # 纯 Decode 批次中，每个请求占用 1 个 token 的预算。
        decode_limit = min(self.max_num_seqs, self.max_num_batched_tokens)
        while self.running and len(scheduled_seqs) < decode_limit:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, self._build_plan(scheduled_seqs)

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int | None], plan: StepPlan):
        for seq, token_id, item in zip(seqs, token_ids, plan.items, strict=True):
            assert seq.seq_id == item.seq_id
            assert seq.num_cached_tokens == item.start
            assert seq.num_scheduled_tokens == item.count
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if not item.needs_sample:
                continue
            assert token_id is not None
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
