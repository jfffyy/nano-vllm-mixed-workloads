"""在同一份模型权重上对照关闭、分轮和同批前缀复用。"""

import argparse
import json
import os
from copy import copy
from itertools import permutations
from pathlib import Path
from statistics import mean, median

import torch

from bench_online import run_requests
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler


MODES = ("off", "defer", "in_batch")


def replay(llm, prompts, params, mode):
    # 每次回放都从空缓存开始，保留相同的 GPU 权重和 KV 池大小。
    assert llm.is_finished()
    config = copy(llm.model_runner.config)
    config.prefix_sharing = mode
    llm.scheduler = Scheduler(config)
    torch.cuda.synchronize()
    report = run_requests(llm, prompts, params)
    pool = llm.scheduler.block_manager
    assert not pool.used_block_ids and len(pool.free_block_ids) == len(pool.blocks)
    assert all(block.ref_count == 0 for block in pool.blocks)
    return report


def measure(report, reference):
    rows, steps = report["requests"], report["steps"]
    assert report["summary"]["output_tokens"] == 64
    return dict(
        prefill=[s["prefill_tokens"] for s in steps if s["prefill_tokens"]],
        first_ttft=rows[0]["ttft"],
        others_ttft=mean(r["ttft"] for r in rows[1:]),
        first_gap=rows[0]["itl"][0],
        duration=report["summary"]["duration_ms"],
        tok_s=report["summary"]["throughput_tok_s"],
        mismatches=[i for i, r in enumerate(rows) if r["token_ids"] != reference[i]],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=os.getenv("MODEL", "/mnt/d/sdxx/models/Qwen3-0.6B"))
    parser.add_argument("--rounds", type=int, default=12, help="每种策略的正式回放次数，建议取 6 的倍数")
    parser.add_argument("--distinct", action="store_true", help="改变每条请求的首 token，消除共享前缀")
    parser.add_argument("--decode-first", action="store_true")
    parser.add_argument("--eager", action="store_true", help="关闭纯 Decode 的 CUDA Graph")
    parser.add_argument("--output", type=Path, help="保存每轮指标、时间戳和输出 ID")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("回放次数必须大于 0")

    prefix = list(range(1000, 2792))
    prompts = [prefix + list(range(8000 + 300 * i, 8256 + 300 * i)) for i in range(8)]
    if args.distinct:
        for i, prompt in enumerate(prompts):
            prompt[0] = 500 + i

    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
    llm = LLM(args.model_path, max_num_batched_tokens=16384, max_num_seqs=8,
              max_model_len=4096, gpu_memory_utilization=0.5,
              enforce_eager=args.eager, decode_first=args.decode_first)
    blocks = llm.model_runner.config.num_kvcache_blocks
    if blocks < 72:
        raise RuntimeError(f"八条请求无共享时需 72 个块，可用 {blocks} 个，无法无抢占对照")
    reference = [replay(llm, [p], params, "off")["requests"][0]["token_ids"] for p in prompts]
    orders = list(permutations(MODES))
    runs = []
    for r in range(-2, args.rounds):
        # 先预热两轮。之后每六轮覆盖全部执行顺序。
        for mode in orders[r % len(orders)]:
            report = replay(llm, prompts, params, mode)
            metrics = measure(report, reference)
            expected = [16384]
            if not args.distinct and mode != "off":
                expected = [2048, 1792] if mode == "defer" else [3840]
            if metrics["prefill"] != expected:
                raise RuntimeError(f"{mode} 实际 Prefill {metrics['prefill']}，预期 {expected}")
            if r >= 0:
                runs.append(dict(round=r + 1, mode=mode, metrics=metrics, report=report))

    print("策略        Prefill 轮次      A TTFT   其余 TTFT   A 首个间隔   总耗时    token/s   输出不同请求数")
    for mode in MODES:
        rows = [r["metrics"] for r in runs if r["mode"] == mode]
        fields = ("first_ttft", "others_ttft", "first_gap", "duration", "tok_s")
        stats = " ".join(f"{median(row[key] for row in rows):9.2f}" for key in fields)
        print(f"{mode:<10} {str(rows[0]['prefill']):<14} {stats} {sum(len(row['mismatches']) for row in rows):6}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        data = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    model=Path(args.model_path).name, blocks=blocks, decode_first=args.decode_first,
                    eager=args.eager, distinct=args.distinct, reference=reference, runs=runs)
        args.output.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    if any(r["metrics"]["mismatches"] for r in runs):
        raise SystemExit("存在与独立贪心推理不一致的输出，请检查逐请求记录。")


if __name__ == "__main__":
    main()
