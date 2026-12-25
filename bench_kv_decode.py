"""用真实 Qwen3 Q/K/V 对比单层、单请求、一个 query 的 Decode 注意力。"""

import argparse
import csv
import os
from functools import partial
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from flash_attn import flash_attn_with_kvcache

from bench_kv_attention import TEXTS, attend_last, capture
from nanovllm import LLM
from nanovllm.kernels.kv_attention import SPLIT_SIZES, TILE_SIZES, int8_decode_attention, select_attention_config
from nanovllm.kernels.kv_quant import read_kv_cache, write_kv_cache
from nanovllm.layers.attention import Attention, store_kvcache


@triton.jit
def _unpack(codes, scales, table, dst, length, pages, HEADS: tl.constexpr):
    # 对照路径一次完成 K/V 的分页读取和反量化，避免逐层触发 Python 检查或 FP32 中间写回。
    t, kv = tl.program_id(0), tl.program_id(1)
    physical = tl.load(table + t // 256)
    slot = kv * pages * 256 + physical * 256 + t % 256
    d = tl.arange(0, HEADS * 128)
    x = tl.load(codes + slot.to(tl.int64) * HEADS * 128 + d)
    s = tl.load(scales + slot.to(tl.int64) * HEADS + d // 128)
    tl.store(dst + (kv * length + t).to(tl.int64) * HEADS * 128 + d, x.to(tl.float32) * s)


def time_graphs(methods, rounds, repeat):
    """每张图连续执行 repeat 次，轮换计时顺序。只计 GPU 上缓存读取到输出的时间。"""
    graphs = {}
    times = {name: [] for name in methods}
    for name, fn in methods.items():
        for _ in range(3):
            expected = fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeat):
                actual = fn()
        graph.replay()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        graphs[name] = graph
    samples = []
    names = list(methods)
    for i in range(rounds):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            graphs[name].replay()
            end.record()
            samples.append((name, begin, end))
    torch.cuda.synchronize()
    for name, begin, end in samples:
        times[name].append(begin.elapsed_time(end) * 1000 / repeat)
    return {name: median(values) for name, values in times.items()}


def benchmark(q, k, v, scale, args):
    n, heads, dim = k.shape
    device = q.device
    pages = (n + 255) // 256
    # 逆序物理页，保留最后一页的无效槽位，避免平铺读取也能通过。
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device=device)
    t = torch.arange(n, device=device)
    slots = (table[t // 256] * 256 + t % 256).int()
    lengths = torch.tensor([n], device=device, dtype=torch.int32)
    shape = (2, pages, 256, heads, dim)
    bf = torch.empty(shape, device=device, dtype=torch.bfloat16)
    codes = torch.empty(shape, device=device, dtype=torch.int8)
    scales = torch.empty((*shape[:-1], 1), device=device, dtype=torch.float32)
    store_kvcache(k, v, bf[0], bf[1], slots)
    write_kv_cache(k, codes[0], scales[0], slots)
    write_kv_cache(v, codes[1], scales[1], slots)

    def flash(kv, blocks):
        return flash_attn_with_kvcache(
            q[None, None], kv[0], kv[1], cache_seqlens=lengths, block_table=blocks,
            softmax_scale=scale, causal=True,
        )[0, 0]

    def unpack():
        dst = torch.empty((2, 1, n, heads, dim), dtype=torch.bfloat16, device=device)
        _unpack[(n, 2)](codes, scales, table, dst, n, pages, heads)
        return dst

    def fused(split_size, tile_size, dtype=torch.bfloat16):
        return int8_decode_attention(
            q, codes[0], codes[1], scales[0], scales[1], table, n, softmax_scale=scale,
            split_size=split_size, tile_size=tile_size, output_dtype=dtype, check_table=False,
        )

    # 用相同的量化输入验证算子本身，再单独衡量量化造成的差异。
    decoded = unpack()
    for i in range(2):
        expected = read_kv_cache(codes[i], scales[i], table, n)
        torch.testing.assert_close(decoded[i, 0], expected, rtol=0, atol=0)
    original = attend_last(q, k, v, scale)[0]
    quantized = attend_last(q, decoded[0, 0], decoded[1, 0], scale)[0]
    quant_mae = (quantized - original).abs().mean().item()
    methods = {
        "bf16_flash": partial(flash, bf, table[None]),
        "int8_unpack_flash": lambda: flash(unpack(), None),
    }
    errors = {}
    configs = {}
    group = q.size(0) // heads
    for request in args.split_sizes:
        size = None if request == "auto" else int(request)
        for choice in args.tile_sizes:
            tile = None if choice == "auto" else int(choice)
            name = f"int8_split_{request}" if tile is None else f"int8_split_{request}_tile_{tile}"
            configs[name] = select_attention_config(group, heads, n, split_size=size, tile_size=tile)
            raw = fused(size, tile, torch.float32)
            torch.testing.assert_close(raw, quantized, atol=5e-4, rtol=1e-4)
            errors[name] = (raw - quantized).abs().max().item()
            methods[name] = partial(fused, size, tile)
    rows = []
    for name, fn in methods.items():
        output = fn().float()
        ref = original if name == "bf16_flash" else quantized
        torch.testing.assert_close(output, ref, atol=0.02, rtol=0.01)
        split, tile = configs.get(name, ("", ""))
        rows.append(dict(
            tokens=n, method=name, group_size=group, split_size=split, tile_size=tile, quant_mae=quant_mae,
            kernel_fp32_max_abs=errors.get(name, ""),
            bf16_output_mae_vs_own_reference=(output - ref).abs().mean().item(),
            bf16_output_mae_vs_original=(output - original).abs().mean().item(),
        ))
    times = time_graphs(methods, args.rounds, args.repeat)
    for row in rows:
        row["median_us"] = times[row["method"]]
    return rows


def parse_split_size(value):
    if value == "auto":
        return value
    size = int(value)
    if not 1 <= size < 2**31:
        raise argparse.ArgumentTypeError("Split 大小须为正的 int32 或 auto")
    return size


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=os.getenv("MODEL", "/mnt/d/sdxx/models/Qwen3-0.6B"))
    parser.add_argument("--lengths", nargs="+", type=int, default=[257, 1024, 4096, 8192, 16384])
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 13, 27])
    parser.add_argument("--split-sizes", nargs="+", type=parse_split_size, default=["auto", *SPLIT_SIZES])
    parser.add_argument("--tile-sizes", nargs="+", choices=["auto", *map(str, TILE_SIZES)], default=["auto"])
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path(".cache/day18/decode.csv"))
    args = parser.parse_args()
    if min(*args.lengths, args.rounds, args.repeat) < 1:
        parser.error("长度和计时轮数必须为正数")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("显存利用率应在 (0, 1] 范围内")
    torch.set_float32_matmul_precision("highest")
    n = max(args.lengths)
    llm = LLM(args.model_path, enforce_eager=True, max_num_seqs=1, max_model_len=n + 1,
              max_num_batched_tokens=n, gpu_memory_utilization=args.gpu_memory_utilization)
    modules = [m for m in llm.model_runner.model.modules() if isinstance(m, Attention)]
    if min(args.layers) < 0 or max(args.layers) >= len(modules):
        parser.error(f"层号应在 0 到 {len(modules) - 1} 之间")
    layers = {i: modules[i] for i in args.layers}
    if any(m.head_dim != 128 or m.num_kv_heads != 8 for m in layers.values()):
        parser.error("此基准要求 8 个 KV 头和 128 维头")
    # 因果 Attention 保证较短前缀可以直接取同一次前向的对应位置。
    doc = llm.tokenizer.encode(TEXTS["document"])
    ids = (doc * ((n + len(doc) - 1) // len(doc)))[:n]
    print(torch.cuda.get_device_name(), torch.__version__, args)
    data = capture(llm, layers.values(), ids, all_queries=True)
    rows = []
    for length in args.lengths:
        for layer, module in layers.items():
            q, k, v = data[module]
            batch = benchmark(q[length - 1], k[:length], v[:length], module.scale, args)
            print(f"n={length:5d} layer={layer:2d} quant_mae={batch[0]['quant_mae']:.6g}",
                  " ".join(f"{r['method']}" + (f"[{r['split_size']}/{r['tile_size']}]" if r['split_size'] else "")
                           + f"={r['median_us']:.2f}us" for r in batch))
            rows.extend(dict(layer=layer, **r) for r in batch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
