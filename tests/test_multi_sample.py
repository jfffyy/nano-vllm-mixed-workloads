"""用固定采样结果验证分支、写时复制和多条输入的返回顺序。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.config import Config
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.scheduler import Scheduler
from nanovllm.layers.sampler import Sampler
from nanovllm.sampling_params import SamplingParams


def make_engine(blocks=8, budget=512):
    with patch.object(Config, "__post_init__", return_value=None):
        config = Config(model="", num_kvcache_blocks=blocks, eos=0,
                        max_num_seqs=8, max_num_batched_tokens=budget)
    engine = LLMEngine.__new__(LLMEngine)
    engine.scheduler = Scheduler(config)
    engine.decode_first = True
    engine.model_runner = Mock()
    engine.tokenizer = Mock()
    engine.tokenizer.decode.side_effect = str
    return engine


class MultipleCandidatesTest(unittest.TestCase):
    def test_share_prompt_then_copy_only_partial_tail(self):
        for length, expected in ((200, ((0, 1, 200), (0, 2, 200))), (256, ())):
            with self.subTest(length=length):
                # 满块仍然共享，三个分支还各需一块存放第 257 个位置。
                engine = make_engine(blocks=4)
                engine.model_runner.call.side_effect = [[[11, 12, 13]], [21, 22, 23]]
                parent = engine.add_request([7] * length, SamplingParams(n=3, max_tokens=2))
                self.assertEqual(engine.step(), ([], length, 0))
                pool = engine.scheduler.block_manager
                self.assertEqual(pool.blocks[0].ref_count, 3)
                self.assertEqual(len(parent.branch_seq_ids), 3)
                self.assertEqual([s.num_samples for s in engine.scheduler.running], [1, 1, 1])

                outputs, prefill, decode = engine.step()
                self.assertEqual((prefill, decode), (0, 3))
                self.assertEqual(engine.model_runner.call.call_args.args[2].copy_tasks, expected)
                self.assertEqual([ids for _, ids in outputs], [[11, 21], [12, 22], [13, 23]])
                self.assertTrue(engine.is_finished())
                self.assertEqual(len(pool.free_block_ids), 4)

    def test_first_token_eos_and_one_token_outputs_stay_in_input_order(self):
        engine = make_engine()
        # 第一个输入的父请求立即结束，第二个输入的两条回答比第一个输入的子请求先结束。
        engine.model_runner.call.side_effect = [[[0, 12, 13], [21, 22]], [32, 33]]
        params = [SamplingParams(n=3, max_tokens=2), SamplingParams(n=2, max_tokens=1)]
        outputs = engine.generate([[1], [2]], params, use_tqdm=False)
        self.assertEqual([o["token_ids"] for o in outputs], [[0], [12, 32], [13, 33], [21], [22]])
        self.assertTrue(all(o["text"] == str(o["token_ids"]) for o in outputs))
        self.assertFalse(engine.scheduler.block_manager.used_block_ids)

    def test_partial_prefill_does_not_fork_and_mixed_decode_does_not_fork_again(self):
        engine = make_engine(budget=4)
        engine.model_runner.call.side_effect = [[None], [[11, 12]], [21, 22, 23]]
        parent = engine.add_request([7] * 6, SamplingParams(n=2, max_tokens=2))
        self.assertEqual(engine.step(), ([], 4, 0))
        self.assertEqual(parent.branch_seq_ids, [parent.seq_id])
        self.assertEqual(engine.step(), ([], 2, 0))
        engine.add_request([8], SamplingParams(max_tokens=1))
        outputs, prefill, decode = engine.step()
        self.assertEqual((prefill, decode), (1, 2))
        self.assertEqual([ids for _, ids in outputs], [[11, 21], [12, 22], [23]])
        self.assertTrue(engine.is_finished())

    def test_preempted_branch_continues_without_forking(self):
        engine = make_engine(blocks=1)
        engine.model_runner.call.side_effect = [[[11, 12]], [21], [22]]
        parent = engine.add_request([7] * 200, SamplingParams(n=2, max_tokens=2))
        engine.step()
        first, _, _ = engine.step()
        self.assertEqual(first, [(parent.seq_id, [11, 21])])
        self.assertEqual(engine.scheduler.waiting[0].num_samples, 1)
        last, prefill, _ = engine.step()
        self.assertEqual(prefill, 201)
        self.assertEqual(last, [(parent.branch_seq_ids[1], [12, 22])])
        self.assertTrue(engine.is_finished())

    def test_sampler_respects_greedy_and_filtering(self):
        sampler = Sampler()
        logits = torch.tensor([[1., 4., 2.], [3., 2., 1.]])
        greedy = sampler(logits, torch.zeros(2), num_samples=3)
        self.assertEqual(greedy.tolist(), [[1, 1, 1], [0, 0, 0]])
        filtered = sampler(logits, torch.ones(2), top_ks=torch.tensor([1, 2]),
                           top_ps=torch.tensor([1., 0.1]), max_top_k=2, num_samples=3)
        self.assertEqual(filtered.tolist(), greedy.tolist())


if __name__ == "__main__":
    unittest.main()
