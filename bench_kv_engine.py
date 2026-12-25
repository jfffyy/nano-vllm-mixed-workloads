"""在独立进程里对照 BF16 图重放、BF16 eager 和 INT8 eager 的实际生成。"""

import argparse
import atexit
import csv
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

MODES = ("bf16_eager", "int8", "bf16_graph")
CASES = {"one": [128], "four": [512] * 4, "mixed": [128, 512, 1024, 2048]}
QUESTIONS = (
    "请用一句话解释什么是缓存。",
    "小明每天读 12 页书，连续读了 5 天，一共读了多少页？",
    "写一个 Python 函数，判断一个整数是否为偶数。",
    "用英文翻译这句话：今天下午三点开会。",
    "说出三种常见的排序算法。",
    "为什么月亮看起来会发光？",
)


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    import torch
    from bench_kv_attention import TEXTS
    from nanovllm import LLM, SamplingParams

    torch.manual_seed(22)
    llm = LLM(args.model_path, kv_cache_dtype="int8" if args.mode == "int8" else "auto",
              enforce_eager=args.mode != "bf16_graph", num_kvcache_blocks=args.blocks,
              gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=8,
              max_num_batched_tokens=2048, max_model_len=2048 + args.tokens,
              decode_first=True, prefix_sharing="in_batch")
    atexit.unregister(llm.exit)
    try:
        runner = llm.model_runner
        if runner.kv_cache.dtype != (torch.int8 if args.mode == "int8" else torch.bfloat16):
            raise ValueError("该对照实验需要 BF16 权重")
        pool_bytes = runner.kv_cache.nbytes + (runner.kv_scales.nbytes if runner.kv_scales is not None else 0)
        print(args.mode, torch.cuda.get_device_name(), torch.__version__, "KV MiB", pool_bytes / 2**20, flush=True)
        doc = llm.tokenizer.encode(TEXTS["document"])
        tokens = doc * (2048 // len(doc) + 2)
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=args.tokens)
        rows, timings = [], []
        for case_id, (name, lengths) in enumerate(CASES.items()):
            durations = []
            torch.cuda.synchronize()
            for step in range(args.rounds + 1):
                # 每个请求首 token 不同，避免热身或前几轮留下的前缀命中。
                start_id = 1000 + (case_id * (args.rounds + 1) + step) * 8
                prompts = [[start_id + i] + tokens[:n-1] for i, n in enumerate(lengths)]
                if step == 1:
                    torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                outputs = llm.generate(prompts, params, use_tqdm=False)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                assert len(outputs) == len(prompts) and all(len(o["token_ids"]) == args.tokens for o in outputs)
                if step:
                    durations.append(elapsed)
                    timings.append(dict(case=name, round=step, first_id=start_id, elapsed_ms=elapsed * 1000,
                                        output_tok_s=args.tokens * len(lengths) / elapsed))
            elapsed = median(durations)
            row = dict(mode=args.mode, case=name, blocks=args.blocks, pool_mib=pool_bytes / 2**20,
                       peak_mib=torch.cuda.max_memory_allocated() / 2**20, elapsed_ms=1000 * elapsed,
                       output_tok_s=args.tokens * len(lengths) / elapsed)
            print(row, flush=True)
            rows.append(row)
        save(args.output / f"{args.mode}.csv", rows)
        save(args.output / f"{args.mode}_rounds.csv", timings)

        prompts = [llm.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False) for question in QUESTIONS]
        answers = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=48), use_tqdm=False)
        save(args.output / f"{args.mode}_answers.csv", [
            dict(prompt=prompt, text=out["text"], tokens=" ".join(map(str, out["token_ids"])))
            for prompt, out in zip(QUESTIONS, answers, strict=True)
        ])

        # 给所有模型逐步喂入同一段原文，保留每步模型自己的贪心预测，排除前一步分歧的影响。
        offsets = [i * 47 for i in range(6)]
        fixed = [tokens[i:i+96] for i in offsets]
        targets = torch.tensor([row[-32:] for row in fixed], device="cuda").T.contiguous()
        choices, losses = [], []

        def teacher(module, inputs, sampled):
            assert sampled.shape == (len(fixed),)
            target = targets[len(choices)]
            losses.append(torch.nn.functional.cross_entropy(inputs[0].float(), target, reduction="none"))
            choices.append(sampled)
            return target

        handle = runner.sampler.register_forward_hook(teacher)
        try:
            forced = llm.generate([row[:-32] for row in fixed],
                                  SamplingParams(temperature=0, ignore_eos=True, max_tokens=32), use_tqdm=False)
        finally:
            handle.remove()
        assert len(choices) == 32
        assert [out["token_ids"] for out in forced] == [row[-32:] for row in fixed]
        predictions = torch.stack(choices).T.tolist()
        nll = torch.stack(losses).T.tolist()
        save(args.output / f"{args.mode}_document.csv", [
            dict(offset=offset, step=t+1, target=fixed[i][64+t], top1=predictions[i][t], nll=nll[i][t])
            for i, offset in enumerate(offsets) for t in range(32)
        ])
    finally:
        llm.exit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=os.getenv("MODEL", "/mnt/d/sdxx/models/Qwen3-0.6B"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--mode", choices=(*MODES, "all"), default="all")
    parser.add_argument("--output", type=Path, default=Path(".cache/day22"))
    args = parser.parse_args()
    if min(args.rounds, args.tokens, args.blocks) < 1 or not 0 < args.gpu_memory_utilization <= 1:
        parser.error("轮数、输出长度和块数必须为正，显存利用率须在 (0, 1] 内")
    if args.blocks * 256 < 2048 + args.tokens - 1:
        parser.error("块数不足以容纳最长的 2048 token 输入和后续 Decode")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode != "all":
        run(args)
        return
    for mode in MODES:
        subprocess.run([sys.executable, "-B", __file__, *sys.argv[1:], "--mode", mode], check=True)
    answers, documents = [], []
    for mode in MODES:
        with (args.output / f"{mode}_answers.csv").open(encoding="utf-8") as f:
            answers.append(list(csv.DictReader(f)))
        with (args.output / f"{mode}_document.csv").open(encoding="utf-8") as f:
            documents.append(list(csv.DictReader(f)))
    for mode, rows, doc in zip(MODES, answers, documents, strict=True):
        hits = sum(a["tokens"] == b["tokens"] for a, b in zip(answers[0], rows, strict=True))
        matches = sum(a["top1"] == b["top1"] for a, b in zip(documents[0], doc, strict=True))
        avg_nll = sum(float(row["nll"]) for row in doc) / len(doc)
        print(mode, f"greedy exact {hits}/{len(rows)}, same-context top1 {matches}/{len(doc)}, mean NLL {avg_nll:.4f}")


if __name__ == "__main__":
    main()
