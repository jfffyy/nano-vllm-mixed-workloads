import argparse
import atexit
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

# 把项目根目录加入搜索路径
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nanovllm import LLM, SamplingParams


def print_profile(prof, title: str, row_limit: int = 12):
    print(f"\n==================== {title} ====================")
    # 兼容新旧版 PyTorch 的排序字段名
    try:
        table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=row_limit)
    except Exception:
        table = prof.key_averages().table(sort_by="self_device_time_total", row_limit=row_limit)
    print(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="/mnt/d/sdxx/models/Qwen3-0.6B/")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=5)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    llm = LLM(
        args.model_path,
        enforce_eager=args.enforce_eager,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.6,
    )

    try:
        # 先预热，排除首次 Triton/Inductor 编译耗时
        llm.generate([[1, 2, 3, 4]], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True), use_tqdm=False)
        torch.cuda.synchronize()

        # 构造不同内容的 prompt，避免命中 Prefix Cache 干扰 Prefill 统计
        sp = SamplingParams(temperature=0.0, max_tokens=args.decode_steps + 4, ignore_eos=True)
        for i in range(args.batch_size):
            tokens = [100 + ((i * 997 + j) % 10000) for j in range(args.prompt_len)]
            llm.add_request(tokens, sp)

        # 采集 1 步 Prefill
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof_prefill:
            _, prefill_tokens, _ = llm.step()
            torch.cuda.synchronize()
        print_profile(prof_prefill, f"Prefill (batch={args.batch_size}, tokens={prefill_tokens})")

        # 预热 2 步 Decode
        for _ in range(2):
            llm.step()
        torch.cuda.synchronize()

        # 采集多步 Decode
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof_decode:
            for _ in range(args.decode_steps):
                llm.step()
            torch.cuda.synchronize()
        print_profile(prof_decode, f"Decode (batch={args.batch_size}, steps={args.decode_steps})")
    finally:
        atexit.unregister(llm.exit)
        llm.exit()


if __name__ == "__main__":
    main()
