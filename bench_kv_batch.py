"""同一批 Qwen3 前缀分别测试逐条、固定段长 256 和自选段长的整批 INT8 Decode。"""

import argparse
import atexit
import csv
import os
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from bench_kv_attention import TEXTS, attend_last, capture
from bench_kv_decode import parse_split_size, time_graphs
from nanovllm import LLM
from nanovllm.kernels.kv_attention import int8_decode_attention
from nanovllm.kernels.kv_batch import Int8DecodeBatch
from nanovllm.kernels.kv_quant import dequantize_kv, quantize_kv
from nanovllm.layers.attention import Attention


def capture_layers(args, n):
    """只保留 clone 出来的 Q/K/V，计时前释放模型及其 BF16 缓存。"""
    llm = LLM(args.model_path, enforce_eager=True, max_num_seqs=1, max_model_len=n + 1,
              max_num_batched_tokens=n, gpu_memory_utilization=args.gpu_memory_utilization)
    atexit.unregister(llm.exit)
    try:
        modules = [m for m in llm.model_runner.model.modules() if isinstance(m, Attention)]
        if min(args.layers) < 0 or max(args.layers) >= len(modules):
            raise ValueError("层号超出模型范围")
        layers = {i: modules[i] for i in args.layers}
        doc = llm.tokenizer.encode(TEXTS["document"])
        ids = (doc * ((n + len(doc) - 1) // len(doc)))[:n]
        data = capture(llm, layers.values(), ids, all_queries=True)
        return {i: (*data[module], module.scale) for i, module in layers.items()}
    finally:
        llm.exit()


def benchmark(q_all, k, v, scale, lengths, args):
    device = k.device
    q = torch.stack([q_all[n - 1] for n in lengths])
    page_counts = [(n + 255) // 256 for n in lengths]
    table = torch.full((len(lengths), max(page_counts)), -1, device=device, dtype=torch.int32)
    codes, scales = quantize_kv(torch.stack((k, v)))
    restored = dequantize_kv(codes, scales, q.dtype)
    # 将每条请求的页复制到不同的物理位置。最后一页的无效位置无需访问。
    logical = []
    total_pages = sum(page_counts)
    for row, count in enumerate(page_counts):
        last = total_pages - len(logical) - 1
        table[row, :count] = torch.arange(last, last - count, -1, device=device, dtype=torch.int32)
        logical.extend(range(count))
    index = torch.tensor(logical[::-1], device=device, dtype=torch.long)
    pools = [x.unflatten(1, (-1, 256)).index_select(1, index) for x in (codes, scales)]
    cache = (*pools[0], *pools[1])

    ids = list(range(len(lengths)))
    heads = k.size(1)
    group = q.size(1) // heads
    # 两张独立的任务表。捕获后不能让另一种配置覆盖图中引用的元数据。
    batch = Int8DecodeBatch(65535, device, kv_heads=heads, group_size=group)
    fixed = Int8DecodeBatch(65535, device, kv_heads=heads, group_size=group)
    requested = None if args.split_size == "auto" else args.split_size
    batch.prepare(ids, lengths, split_size=requested)
    fixed.prepare(ids, lengths, split_size=256)
    stream = torch.cuda.current_stream()
    stream.synchronize()
    prep = {batch: [], fixed: []}
    for i in range(args.rounds):
        methods = [(batch, requested), (fixed, 256)]
        for plan, size in (methods if i % 2 else methods[::-1]):
            start = perf_counter_ns()
            plan.prepare(ids, lengths, split_size=size)
            stream.synchronize()
            prep[plan].append((perf_counter_ns() - start) / 1000)

    def serial():
        # 不把 stack 的代价算入基准。图中包含每一条请求的两个内核。
        return [int8_decode_attention(q[i], *cache, table[i], n, softmax_scale=scale, check_table=False)
                for i, n in enumerate(lengths)][-1]

    def batched(plan):
        return plan.run(q, *cache, table, softmax_scale=scale, check_table=False)

    expected = torch.stack([
        attend_last(q[i], restored[0, :n], restored[1, :n], scale)[0]
        for i, n in enumerate(lengths)
    ])
    raw = batch.run(q, *cache, table, softmax_scale=scale, output_dtype=torch.float32)
    torch.testing.assert_close(raw, expected, atol=5e-4, rtol=1e-4)
    torch.testing.assert_close(batched(batch).float(), expected, atol=0.02, rtol=0.01)
    torch.testing.assert_close(batched(fixed).float(), expected, atol=0.02, rtol=0.01)
    paths = {"serial": serial, "batch": partial(batched, batch)}
    # 参数完全相同时复用同一条 GPU 计时，避免把重复测量的波动算成收益。
    if batch.split_size != 256:
        paths["fixed"] = partial(batched, fixed)
    times = time_graphs(paths, args.rounds, args.repeat)
    fixed_us = times.get("fixed", times["batch"])
    return dict(lengths=" ".join(map(str, lengths)), batch_size=len(lengths), kv_heads=heads, group_size=group,
                requested=args.split_size, split_size=batch.split_size, splits=batch.num_splits,
                fixed_splits=fixed.num_splits, prepare_us=median(prep[batch]), fixed_prepare_us=median(prep[fixed]),
                serial_us=times["serial"], batch_us=times["batch"], fixed_us=fixed_us,
                speedup=times["serial"] / times["batch"], speedup_vs_256=fixed_us / times["batch"],
                max_abs=(raw - expected).abs().max().item())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=os.getenv("MODEL", "/mnt/d/sdxx/models/Qwen3-0.6B"))
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 13, 27])
    parser.add_argument("--split-size", type=parse_split_size, default="auto")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path(".cache/day21/batch.csv"))
    args = parser.parse_args()
    if min(args.rounds, args.repeat) < 1 or not 0 < args.gpu_memory_utilization <= 1:
        parser.error("计时次数必须为正，显存利用率应在 (0, 1] 内")
    cases = [[128] * 4, [512] * 4, [128, 512, 2048, 8192], [2048] * 4, [8192] * 4,
             [17, 255, 257, 514, 1025, 2050, 4096, 8191], [512] * 16]
    n = max(max(case) for case in cases)
    torch.set_float32_matmul_precision("highest")
    data = capture_layers(args, n)
    torch.cuda.empty_cache()
    print(torch.cuda.get_device_name(), torch.__version__, args, "free bytes", torch.cuda.mem_get_info()[0])
    results = []
    for lengths in cases:
        for layer, inputs in data.items():
            stats = benchmark(*inputs, lengths, args)
            print(layer, stats)
            results.append(dict(layer=layer, **stats))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
