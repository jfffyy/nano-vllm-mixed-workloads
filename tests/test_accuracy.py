from __future__ import annotations

import argparse
import atexit
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# 把项目根目录加入搜索路径
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nanovllm import LLM, SamplingParams
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.utils.context import reset_context, set_context


DEFAULT_MODELS = [
    "/mnt/d/sdxx/models/Qwen3-0.6B",
    "/mnt/d/sdxx/models/Qwen2.5-0.5B-Instruct",
    "/mnt/d/sdxx/models/TinyLlama-1.1B-Chat-v1.0",
    "/mnt/d/sdxx/models/qwen3-moe-tiny-random",
]

PROMPTS = [
    "Introduce yourself in one sentence.",
    "List the first ten prime numbers.",
]


def load_hf_model(model_path: str, dtype: torch.dtype):
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    return model.to("cuda").eval()


@torch.inference_mode()
def run_hf_reference(
    model_path: str,
    prompt_token_ids: list[list[int]],
    long_prompt_ids: list[int],
    max_new_tokens: int,
) -> dict:
    hf_cfg = AutoConfig.from_pretrained(model_path)
    dtype = getattr(hf_cfg, "dtype", None) or getattr(hf_cfg, "torch_dtype", None) or torch.bfloat16
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)

    model = load_hf_model(model_path, dtype)

    prefill_logits = []
    greedy_outputs = []
    for ids in prompt_token_ids:
        cur = torch.tensor([ids], dtype=torch.long, device="cuda")
        past_key_values = None
        gen_ids = []
        for step in range(max_new_tokens):
            out = model(cur, past_key_values=past_key_values, use_cache=True)
            past_key_values = out.past_key_values
            step_logits = out.logits[:, -1, :]
            if step == 0:
                prefill_logits.append(step_logits.squeeze(0).float().cpu())
            next_tok = int(step_logits.argmax(dim=-1).item())
            gen_ids.append(next_tok)
            cur = torch.tensor([[next_tok]], dtype=torch.long, device="cuda")
        greedy_outputs.append(gen_ids)

    # 长 prompt（>256 token）的 HF 贪婪基准
    cur = torch.tensor([long_prompt_ids], dtype=torch.long, device="cuda")
    past_key_values = None
    long_gen_ids = []
    for _ in range(max_new_tokens):
        out = model(cur, past_key_values=past_key_values, use_cache=True)
        past_key_values = out.past_key_values
        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        long_gen_ids.append(next_tok)
        cur = torch.tensor([[next_tok]], dtype=torch.long, device="cuda")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_type": hf_cfg.model_type,
        "dtype": str(dtype),
        "prefill_logits": torch.stack(prefill_logits, dim=0),  # [B, V]
        "greedy_outputs": greedy_outputs,
        "long_greedy_output": long_gen_ids,
    }


@torch.inference_mode()
def get_nanovllm_prefill_logits(llm: LLM, prompt_token_ids: list[list[int]]) -> torch.Tensor:
    runner = llm.model_runner
    flat_ids: list[int] = []
    flat_pos: list[int] = []
    cu_seqlens = [0]
    max_seqlen = 0
    for ids in prompt_token_ids:
        flat_ids.extend(ids)
        flat_pos.extend(range(len(ids)))
        cu_seqlens.append(cu_seqlens[-1] + len(ids))
        max_seqlen = max(max_seqlen, len(ids))

    input_ids = torch.tensor(flat_ids, dtype=torch.int64, device="cuda")
    positions = torch.tensor(flat_pos, dtype=torch.int64, device="cuda")
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.int32, device="cuda")
    # slot_mapping=-1 跳过 KV 写入，避免污染缓存
    slot_mapping = torch.full((len(flat_ids),), -1, dtype=torch.int32, device="cuda")
    set_context(
        True,
        cu_seqlens_q=cu_seqlens_t,
        cu_seqlens_k=cu_seqlens_t,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        slot_mapping=slot_mapping,
        context_lens=None,
        block_tables=None,
    )
    try:
        logits = runner.run_model(input_ids, positions, is_prefill=True)
        return logits.float().cpu()
    finally:
        reset_context()


def close_llm(llm: LLM):
    atexit.unregister(llm.exit)
    llm.exit()
    get_rope.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()


def build_prompt_token_ids(model_path: str) -> tuple[list[list[int]], list[int]]:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    prompt_token_ids = []
    for p in PROMPTS:
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tokenizer.encode(text, add_special_tokens=False)
        else:
            ids = tokenizer.encode(p)
        prompt_token_ids.append(ids)

    # 拼出 >256 token 的长 prompt 以触发前缀缓存
    base_ids = prompt_token_ids[0]
    repeat_chunk = tokenizer.encode(" The quick brown fox jumps over the lazy dog.", add_special_tokens=False)
    long_ids = list(base_ids)
    while len(long_ids) < 300:
        long_ids.extend(repeat_chunk)
    return prompt_token_ids, long_ids


def compare_token_lists(ref: list[int], test: list[int]) -> tuple[int, int]:
    first_diff = 0
    for a, b in zip(ref, test):
        if a != b:
            break
        first_diff += 1
    exact_matches = sum(a == b for a, b in zip(ref, test))
    return first_diff, exact_matches


def run_single_model(model_path: str, max_new_tokens: int, skip_cudagraph: bool) -> dict:
    model_name = Path(model_path).name
    prompt_token_ids, long_prompt_ids = build_prompt_token_ids(model_path)

    # 1. HF 基准
    hf_ref = run_hf_reference(model_path, prompt_token_ids, long_prompt_ids, max_new_tokens)

    # 2. nano-vllm Eager 推理
    llm = LLM(
        model_path,
        enforce_eager=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.5,
    )
    nv_logits = get_nanovllm_prefill_logits(llm, prompt_token_ids)

    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, ignore_eos=True)
    nv_eager_out = [o["token_ids"] for o in llm.generate(prompt_token_ids, sp, use_tqdm=False)]

    # 3. 前缀缓存冷/热对比
    pc_cold = llm.generate([long_prompt_ids], sp, use_tqdm=False)[0]["token_ids"]
    pc_warm = llm.generate([long_prompt_ids], sp, use_tqdm=False)[0]["token_ids"]
    close_llm(llm)

    # Logits 误差
    hf_logits = hf_ref["prefill_logits"]
    diff = (nv_logits - hf_logits).abs()
    cos_sims = F.cosine_similarity(nv_logits, hf_logits, dim=-1)
    min_cos = float(cos_sims.min().item())
    mae = float(diff.mean().item())
    max_abs = float(diff.max().item())
    top1_match = bool((nv_logits.argmax(dim=-1) == hf_logits.argmax(dim=-1)).all().item())

    # 贪婪解码匹配度
    greedy_prefix_lens = []
    greedy_exact_counts = []
    for ref_ids, nv_ids in zip(hf_ref["greedy_outputs"], nv_eager_out):
        pref_len, exact = compare_token_lists(ref_ids, nv_ids)
        greedy_prefix_lens.append(pref_len)
        greedy_exact_counts.append(exact)

    pc_match = pc_cold == pc_warm
    pc_hf_prefix, _ = compare_token_lists(hf_ref["long_greedy_output"], pc_warm)

    # 4. CUDA Graph 对比
    cudagraph_status = "SKIPPED"
    cudagraph_match = None
    cudagraph_error = None
    if not skip_cudagraph:
        try:
            llm_cg = LLM(
                model_path,
                enforce_eager=False,
                tensor_parallel_size=1,
                gpu_memory_utilization=0.5,
            )
            nv_cg_out = [o["token_ids"] for o in llm_cg.generate(prompt_token_ids, sp, use_tqdm=False)]
            close_llm(llm_cg)
            cudagraph_match = nv_cg_out == nv_eager_out
            cudagraph_status = "PASS" if cudagraph_match else "DIFF"
        except Exception as e:
            cudagraph_status = "FAIL"
            cudagraph_error = f"{type(e).__name__}: {e}"
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
            get_rope.cache_clear()
            reset_context()

    logits_pass = (min_cos >= 0.999) and top1_match
    # bf16 浮点舍入可能在长序列后期分叉，要求前 8 步严格一致
    greedy_pass = all(p >= min(8, max_new_tokens) for p in greedy_prefix_lens)
    overall_pass = logits_pass and greedy_pass and pc_match

    return {
        "model": model_name,
        "model_type": hf_ref["model_type"],
        "dtype": hf_ref["dtype"],
        "min_cos": min_cos,
        "mae": mae,
        "max_abs": max_abs,
        "top1_match": top1_match,
        "greedy_prefix_lens": greedy_prefix_lens,
        "greedy_exact_counts": greedy_exact_counts,
        "max_new_tokens": max_new_tokens,
        "prefix_cache_exact": pc_match,
        "prefix_cache_hf_prefix": pc_hf_prefix,
        "cudagraph_status": cudagraph_status,
        "cudagraph_error": cudagraph_error,
        "overall_pass": overall_pass,
    }


def print_single_report(res: dict):
    status = "PASS" if res["overall_pass"] else "FAIL"
    print(f"\n[{status}] {res['model']} (model_type={res['model_type']}, dtype={res['dtype']})")
    print(
        f"  1) Prefill Logits : cos={res['min_cos']:.6f}, MAE={res['mae']:.5f}, "
        f"max_abs={res['max_abs']:.4f}, top1_match={res['top1_match']}"
    )
    print(
        f"  2) Greedy ({res['max_new_tokens']} tok): "
        f"prefix_match={res['greedy_prefix_lens']}, exact_match={res['greedy_exact_counts']}"
    )
    print(
        f"  3) Prefix Cache   : cold==warm={res['prefix_cache_exact']} "
        f"(vs HF prefix={res['prefix_cache_hf_prefix']}/{res['max_new_tokens']})"
    )
    cg_line = f"  4) CUDA Graph     : {res['cudagraph_status']}"
    if res["cudagraph_error"]:
        cg_line += f" ({res['cudagraph_error'].splitlines()[0]})"
    print(cg_line)


def main():
    parser = argparse.ArgumentParser(description="Numerical alignment test: nano-vllm vs HuggingFace")
    parser.add_argument("--model-path", type=str, default=None, help="Test a single model directory")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--skip-cudagraph", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        assert args.model_path is not None
        res = run_single_model(args.model_path, args.max_new_tokens, args.skip_cudagraph)
        print("__RESULT_JSON__" + json.dumps(res))
        return

    if args.model_path:
        res = run_single_model(args.model_path, args.max_new_tokens, args.skip_cudagraph)
        print_single_report(res)
        sys.exit(0 if res["overall_pass"] else 1)

    # 批量模式：每个模型用独立子进程跑，避免显存和进程组残留
    models = [m for m in DEFAULT_MODELS if os.path.isdir(m)]
    if not models:
        print("No local models found. Pass --model-path explicitly.")
        sys.exit(1)

    print(f"Running numerical alignment tests on {len(models)} models (max_new_tokens={args.max_new_tokens})...")
    results = []
    for m in models:
        print(f"\n>>> Testing {Path(m).name} ...")
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--model-path",
            m,
            "--max-new-tokens",
            str(args.max_new_tokens),
        ]
        if args.skip_cudagraph:
            cmd.append("--skip-cudagraph")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        res = None
        for line in proc.stdout.splitlines():
            if line.startswith("__RESULT_JSON__"):
                res = json.loads(line[len("__RESULT_JSON__") :])
                break
        if res is None:
            print(f"[ERROR] {Path(m).name} crashed (exit={proc.returncode}):")
            print(proc.stderr[-1500:] if proc.stderr else proc.stdout[-1500:])
            results.append({"model": Path(m).name, "overall_pass": False})
        else:
            print_single_report(res)
            results.append(res)

    print("\n" + "=" * 88)
    print(f"{'Model':<28} {'Type':<10} {'CosSim':>9} {'MAE':>9} {'Greedy':>10} {'PrefCache':>10} {'CUDAGraph':>10}")
    print("-" * 88)
    all_ok = True
    for r in results:
        if "min_cos" not in r:
            print(f"{r['model']:<28} {'CRASH':<10}")
            all_ok = False
            continue
        g_str = f"{min(r['greedy_prefix_lens'])}/{r['max_new_tokens']}"
        pc_str = "PASS" if r["prefix_cache_exact"] else "FAIL"
        print(
            f"{r['model']:<28} {r['model_type']:<10} {r['min_cos']:>9.6f} "
            f"{r['mae']:>9.5f} {g_str:>10} {pc_str:>10} {r['cudagraph_status']:>10}"
        )
        all_ok = all_ok and r["overall_pass"]
    print("=" * 88)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
