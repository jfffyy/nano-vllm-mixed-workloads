"""用固定输出 token 验证 Decode 同时受 token 预算和并发数限制。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class DecodeBudgetTest(unittest.TestCase):
    def test_decode_limits(self):
        for budget, max_seqs in ((1, 2), (2, 8), (8, 2)):
            with self.subTest(budget=budget, max_seqs=max_seqs):
                # 只测试调度，不加载模型配置或权重。
                with patch.object(Config, "__post_init__", return_value=None):
                    config = Config(model="", max_num_batched_tokens=budget,
                                    max_num_seqs=max_seqs, num_kvcache_blocks=5)
                scheduler = Scheduler(config)
                params = SamplingParams(max_tokens=2, ignore_eos=True)
                requests = [Sequence([i], params) for i in range(5)]
                for seq in requests:
                    scheduler.add(seq)

                # 每条请求用一次 Prefill 和一次 Decode 完成，最多 10 轮。
                decode_sizes = []
                for _ in range(2 * len(requests)):
                    if scheduler.is_finished():
                        break
                    seqs, plan = scheduler.schedule()
                    self.assertLessEqual(plan.total_tokens, budget)
                    self.assertLessEqual(len(seqs), max_seqs)
                    if plan.decode_tokens:
                        decode_sizes.append(plan.decode_tokens)
                    scheduler.postprocess(seqs, [42] * len(seqs), plan)

                self.assertTrue(scheduler.is_finished())
                self.assertEqual(max(decode_sizes), min(budget, max_seqs))
                self.assertEqual(sum(decode_sizes), len(requests))
                self.assertTrue(all(seq.num_completion_tokens == 2 for seq in requests))
                self.assertEqual(len(scheduler.block_manager.free_block_ids), 5)


if __name__ == "__main__":
    unittest.main()
