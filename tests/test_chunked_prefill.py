"""单请求 Chunked Prefill 测试，记录每轮 KV 进度、词表投影和采样次数。"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nanovllm
from nanovllm import LLM, SamplingParams


CHUNK = 512


def main():
    model = os.environ.get("MODEL", "/mnt/d/sdxx/models/Qwen3-0.6B")
    print("engine", nanovllm.__file__)
    print("model", model, "chunk", CHUNK)
    llm = LLM(model, max_model_len=4096, max_num_batched_tokens=CHUNK,
              max_num_seqs=8, gpu_memory_utilization=0.5, enforce_eager=True)
    params = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    # 构造 LLM 时已完成预热。每次调用记录一个元素，不保留 GPU 张量。
    hidden_shapes, logits_shapes, sample_sizes = [], [], []
    runner = llm.model_runner
    hooks = [
        runner.model.register_forward_hook(lambda m, args, out: hidden_shapes.append(tuple(out.shape))),
        runner.model.lm_head.register_forward_hook(lambda m, args, out: logits_shapes.append(tuple(out.shape))),
        runner.sampler.register_forward_hook(lambda m, args, out: sample_sizes.append(out.numel())),
    ]
    try:
        for length in (2048, 512, 511, 513, 1025):
            # 首个 ID 各不相同，避免本次实验的请求之间命中缓存。
            llm.add_request(list(range(length, 2 * length)), params)
            seq = llm.scheduler.waiting[-1]
            print(f"\nprompt={length}")
            while not llm.is_finished():
                hidden_shapes.clear()
                logits_shapes.clear()
                sample_sizes.clear()
                cached = seq.num_cached_tokens
                before = seq.num_completion_tokens
                _, scheduled, decode = llm.step()
                assert decode == 0, "只生成首个 token 的请求不应进入 Decode"
                appended = seq.num_completion_tokens - before
                print(f"C={cached} S={scheduled} N={length} hidden={hidden_shapes} "
                      f"logits={logits_shapes} calls={len(sample_sizes)} "
                      f"sampled={sum(sample_sizes)} appended={appended}")

                # 完成请求会释放 KV 并清零计数，只在未完成时检查实际进度。
                assert scheduled == min(CHUNK, length - cached)
                assert len(hidden_shapes) == 1 and hidden_shapes[0][0] == scheduled
                if not seq.is_finished:
                    assert not logits_shapes and not sample_sizes, "中间分块不应执行词表投影或采样"
                    assert seq.num_cached_tokens == cached + scheduled, "KV 进度异常，检查 postprocess"
                    assert appended == 0
                else:
                    assert len(logits_shapes) == 1 and sample_sizes == [1]
                    assert cached + scheduled == length and appended == 1
                    assert seq.last_token is not None
            print("output IDs", seq.completion_token_ids)
    finally:
        for hook in hooks:
            hook.remove()


if __name__ == "__main__":
    main()
