"""对比三个 KV 写时复制后端的单批延迟，包含 CPU 准备、任务上传和 GPU 执行。"""

import argparse
import csv
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.kernels.kv_copy import CudaBlockCopier


CASES = {
    "3_equal": (200,) * 3,
    "6_mixed": (200, 5, 200, 200, 5, 5),
    "32_equal": (128,) * 32,
    "32_mixed": (255, 1) * 16,  # 与 32_equal 的有效复制量相同
    "32_skewed": (255,) + (1,) * 31,
    "32_short": (1,) * 32,
}
BACKENDS = ("torch", "cuda", "cuda_prefix")


def make_tasks(counts, step, capacity):
    # 三个源块和目标池互不重叠。每轮轮换位置，各后端使用相同的任务。
    sources = {count: (step + i) % 3 for i, count in enumerate(sorted(set(counts)))}
    return tuple(
        (sources[count], 3 + (step + i) % capacity, count)
        for i, count in enumerate(counts)
    )


@torch.inference_mode()
def benchmark(rounds):
    capacity = max(map(len, CASES.values()))
    # 采用 Qwen3-0.6B 的 KV 形状，不需要加载权重。
    cache = torch.zeros((2, 28, 3 + capacity, 256, 8, 128), device="cuda", dtype=torch.bfloat16)
    cache[:, :, :3].normal_()
    print(torch.cuda.get_device_name(), torch.__version__, cache.dtype, tuple(cache.shape))
    runners = {}
    for name in BACKENDS:
        runner = ModelRunner.__new__(ModelRunner)
        runner.kv_cache = cache
        runner.block_copier = None if name == "torch" else CudaBlockCopier(
            cache, capacity, use_prefix=name == "cuda_prefix",
        )
        runners[name] = runner

    # 先逐场景核对完整缓存，包含每个目标块不该被改写的尾部。
    for case, counts in CASES.items():
        tasks = make_tasks(counts, 0, capacity)
        cache[:, :, 3:].zero_()
        runners["torch"].copy_blocks(tasks)
        reference = cache.clone()
        for name in ("cuda", "cuda_prefix"):
            cache[:, :, 3:].zero_()
            runners[name].copy_blocks(tasks)
            if not torch.equal(cache, reference):
                raise AssertionError(f"{case} 的 {name} 与 torch 复制结果不一致")
        del reference

    orders = list(permutations(BACKENDS))
    rows = []
    for step in range(-6, rounds):
        # 前 6 轮预热。每 6 轮覆盖三种后端的全部执行顺序。
        order = orders[step % len(orders)]
        for case, counts in CASES.items():
            tasks = make_tasks(counts, step, capacity)
            row = {"case": case, "round": step + 1, "order": "/".join(order)}
            for name in order:
                copy = runners[name].copy_blocks
                torch.cuda.synchronize()
                start = perf_counter_ns()
                copy(tasks)
                torch.cuda.synchronize()
                row[name] = (perf_counter_ns() - start) / 1e3
            if step >= 0:
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=36, help="每种场景的测试轮数，建议取 6 的倍数")
    parser.add_argument("--output", type=Path, help="保存每轮单批耗时，单位为微秒")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("测试轮数必须大于 0")
    rows = benchmark(args.rounds)
    print("median (us)", *BACKENDS)
    for case in CASES:
        samples = [row for row in rows if row["case"] == case]
        print(case, *(round(median(r[name] for r in samples), 2) for name in BACKENDS))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["case", "round", "order", *BACKENDS])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
