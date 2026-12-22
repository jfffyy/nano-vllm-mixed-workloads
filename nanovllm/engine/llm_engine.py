import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.decode_first = config.decode_first
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> Sequence:
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq

    def step(self):
        seqs, plan = self.scheduler.schedule(
            decode_first=self.decode_first
        )
        # 分别统计两种阶段的 token 数量
        prefill = plan.prefill_tokens
        decode = plan.decode_tokens
        try:
            token_ids = self.model_runner.call("run", seqs, plan)
        except Exception:
            self.scheduler.abort_step(seqs)
            raise
        finished = self.scheduler.postprocess(seqs, token_ids, plan)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in finished]
        return outputs, prefill, decode

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[dict]:
        """按输入顺序平铺候选回答，每个输入连续返回对应的 n 条结果。"""
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        if len(sampling_params) != len(prompts):
            raise ValueError("每条输入都需要一份 SamplingParams")
        pbar = tqdm(total=sum(sp.n for sp in sampling_params), desc="Generating",
                    dynamic_ncols=True, disable=not use_tqdm)
        # 子请求的 ID 在首轮采样后才产生，保留每条输入对应的列表即可。
        groups = [
            self.add_request(prompt, sp).branch_seq_ids
            for prompt, sp in zip(prompts, sampling_params)
        ]
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, prefill, decode = self.step()
            elapsed = perf_counter() - t
            if prefill:
                prefill_throughput = prefill / elapsed
            if decode:
                decode_throughput = decode / elapsed
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        return [
            {"text": self.tokenizer.decode(outputs[seq_id]), "token_ids": outputs[seq_id]}
            for group in groups for seq_id in group
        ]
