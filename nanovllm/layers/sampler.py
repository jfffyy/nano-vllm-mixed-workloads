import torch
from torch import nn


class Sampler(nn.Module):

    @torch.compile(dynamic=True)
    def _sample_fast(self, logits: torch.Tensor, temperatures: torch.Tensor):
        greedy_tokens = logits.argmax(dim=-1)
        logits = logits.float() / temperatures.clamp_min(1e-5).unsqueeze(dim=1)
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div(
            torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        ).argmax(dim=-1)
        return torch.where(temperatures == 0, greedy_tokens, sample_tokens)

    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor | None = None,
        top_ps: torch.Tensor | None = None,
        max_top_k: int | None = None,
        *,
        num_samples: int = 1,
    ):
        unfiltered = top_ks is None and top_ps is None
        if unfiltered and num_samples == 1:
            return self._sample_fast(logits, temperatures)

        greedy_tokens = logits.argmax(dim=-1)
        logits = logits.float() / temperatures.clamp_min(1e-5).unsqueeze(dim=1)
        if unfiltered:
            # 同一行概率分布有放回地抽取多个首 token，无需复制词表大小的 logits。
            draws = torch.multinomial(logits.softmax(dim=-1), num_samples, replacement=True)
            return torch.where(temperatures[:, None] == 0, greedy_tokens[:, None], draws)
        vocab_size = logits.size(-1)

        if max_top_k is not None and max_top_k < vocab_size:
            logits_sort, logits_idx = logits.topk(max_top_k, dim=-1, largest=True, sorted=True)
        else:
            logits_sort, logits_idx = logits.sort(dim=-1, descending=True)

        width = logits_sort.size(-1)

        if top_ks is not None:
            k = torch.where(top_ks > 0, top_ks.clamp_max(width), width)
            ranks = torch.arange(width, device=logits.device).unsqueeze(0)
            logits_sort = logits_sort.masked_fill(ranks >= k.unsqueeze(1), -float("inf"))

        if top_ps is not None:
            probs_sort = torch.softmax(logits_sort, dim=-1)
            cumsum_probs = probs_sort.cumsum(dim=-1)
            top_p_mask = ((cumsum_probs - probs_sort) > top_ps.unsqueeze(1)) & (
                top_ps.unsqueeze(1) < 1.0
            )
            logits_sort = logits_sort.masked_fill(top_p_mask, -float("inf"))

        probs = torch.softmax(logits_sort, dim=-1)
        if num_samples > 1:
            draws = torch.multinomial(probs, num_samples, replacement=True)
            tokens = logits_idx.gather(dim=-1, index=draws)
            return torch.where(temperatures[:, None] == 0, greedy_tokens[:, None], tokens)

        sampled_idx = probs.div(
            torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        ).argmax(dim=-1, keepdim=True)
        sample_tokens = logits_idx.gather(dim=-1, index=sampled_idx).squeeze(dim=-1)

        return torch.where(temperatures == 0, greedy_tokens, sample_tokens)
