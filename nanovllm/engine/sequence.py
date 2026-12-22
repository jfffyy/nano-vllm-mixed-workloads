from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


# 按本轮请求顺序返回，未采样为 None，首次多候选采样返回一组 token。
SampleResult = int | list[int] | None


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params: SamplingParams = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        # 原请求排第一，子请求按首次采样顺序追加，完成顺序可以不同。
        self.branch_seq_ids = [self.seq_id]
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        self.block_table = []
        # 只记完整逻辑块的链式哈希。token 只在末尾追加，已有完整块的内容不会改变。
        self.block_hashes: dict[int, int] = {}
        self.temperature = sampling_params.temperature
        self.top_k = sampling_params.top_k
        self.top_p = sampling_params.top_p
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
        self.n = sampling_params.n
        self.num_skipped = 0  # 因 KV 不足或队首遇到 Decode 占满预算而被跳过的次数

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def num_samples(self) -> int:
        """只有首个输出 token 需要多次采样。抢占后重算 Prefill 也要保留此限制。"""
        return self.n if self.num_completion_tokens == 0 else 1

    def new_branch(self) -> "Sequence":
        """从同一份输入创建独立的生成分支，KV 块由 BlockManager.fork 共享。"""
        assert self.num_completion_tokens == 0
        params = SamplingParams(
            temperature=self.temperature, max_tokens=self.max_tokens,
            ignore_eos=self.ignore_eos, top_k=self.top_k, top_p=self.top_p, n=1,
        )
        child = Sequence(self.token_ids, params)
        self.branch_seq_ids.append(child.seq_id)
        return child

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (
            self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens,
            self.num_scheduled_tokens, self.block_table, self.n, last_state,
        )

    def __setstate__(self, state):
        (
            self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens,
            self.num_scheduled_tokens, self.block_table, self.n, last_state,
        ) = state
        self.block_hashes = {}
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
