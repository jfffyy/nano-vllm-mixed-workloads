import argparse
import os

from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main(args):
    path = os.path.expanduser(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(
        path, enforce_eager=args.enforce_eager, kv_cache_dtype=args.kv_cache_dtype,
        tensor_parallel_size=args.tensor_parallel_size, cow_backend=args.cow_backend,
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_k=args.top_k,
        top_p=args.top_p,
        n=args.n,
    )
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    for i, prompt in enumerate(prompts):
        print("\n")
        print(f"Prompt: {prompt!r}")
        for j in range(args.n):
            output = outputs[i * args.n + j]
            label = f"Completion {j + 1}" if args.n > 1 else "Completion"
            print(f"{label}: {output['text']!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="nano vllm")
    parser.add_argument("--model-path", type=str, default="/mnt/d/sdxx/models/Qwen3-0.6B/")
    parser.add_argument("--tensor-parallel-size", "--tp", type=int, default=1)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8"), default="auto")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--n", type=int, default=1, help="每条输入生成的候选回答数量")
    parser.add_argument("--cow-backend", choices=("torch", "cuda", "cuda_prefix"), default="torch",
                        help="多候选生成时的 KV Cache 写时复制后端")
    args = parser.parse_args()
    main(args)
