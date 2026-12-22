from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    top_k: int = -1
    top_p: float = 1.0
    n: int = 1  # 每个输入需要生成的候选回答总数，包含原请求

    def __post_init__(self):
        assert self.temperature >= 0.0, "temperature must be non-negative"
        assert self.top_k == -1 or self.top_k >= 1, "top_k must be -1 or >= 1"
        assert 0.0 < self.top_p <= 1.0, "top_p must be in (0, 1]"
        if type(self.n) is not int or self.n < 1:
            raise ValueError("n must be a positive integer")
