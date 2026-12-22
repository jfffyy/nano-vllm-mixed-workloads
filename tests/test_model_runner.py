"""用轻量的模型替身检查分桶、选择性采样和每轮的上下文清理。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.engine.model_runner import ModelRunner, _graph_batch_sizes
from nanovllm.engine.scheduler import StepItem, StepPlan
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import Context, get_context, reset_context, set_context


class GraphBucketTest(unittest.TestCase):
    def test_all_batch_sizes_are_covered(self):
        for limit in range(1, 513):
            sizes = _graph_batch_sizes(limit)
            self.assertEqual(sizes, sorted(set(sizes)))
            self.assertEqual(sizes[0], 1)
            self.assertEqual(sizes[-1], limit)

    def test_nonstandard_limits(self):
        self.assertEqual(_graph_batch_sizes(3), [1, 2, 3])
        self.assertEqual(_graph_batch_sizes(20), [1, 2, 4, 8, 16, 20])
        self.assertEqual(next(bs for bs in _graph_batch_sizes(12) if bs >= 9), 12)


class ModelRunnerTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        # 跳过模型加载和进程组初始化，仍通过真实的 run 和 _run 执行。
        self.runner = ModelRunner.__new__(ModelRunner)
        self.runner.rank = 0
        self.runner.prepare_prefill = Mock(side_effect=self.prepare)
        self.runner.prepare_decode = Mock(side_effect=self.prepare)
        self.runner.run_model = Mock()
        self.runner.prepare_sample = Mock(return_value=())
        self.runner.sampler = Mock(return_value=torch.tensor([7, 8]))

    @staticmethod
    def prepare(seqs, token_indices=None):
        set_context(token_indices is not None, slot_mapping=torch.tensor([0]))
        return torch.tensor([1]), torch.tensor([0])

    def test_mixed_step_samples_only_finished_chunks(self):
        a, b, c = Sequence([1]), Sequence([2] * 5), Sequence([3] * 3)
        plan = StepPlan((
            StepItem(a.seq_id, 0, 1, True, True),
            StepItem(b.seq_id, 0, 4, False, False),
            StepItem(c.seq_id, 0, 3, False, True),
        ))
        result = self.runner.run([a, b, c], plan)
        self.runner.prepare_prefill.assert_called_once_with([a, b, c], [0, 7])
        self.runner.run_model.assert_called_once()
        self.runner.prepare_sample.assert_called_once_with([a, c])
        self.assertEqual(result, [7, None, 8])
        self.assertEqual(get_context(), Context())

    def test_intermediate_chunk_runs_model_without_sampling(self):
        seq = Sequence([1, 2])
        plan = StepPlan((StepItem(seq.seq_id, 0, 1, False, False),))
        self.assertEqual(self.runner.run([seq], plan), [None])
        self.runner.run_model.assert_called_once()
        self.runner.sampler.assert_not_called()
        self.assertEqual(get_context(), Context())

    def test_mixed_batch_uses_one_logits_row_per_request(self):
        decode = Sequence([1], SamplingParams(n=3))
        decode.append_token(7)
        partial = Sequence([2] * 5, SamplingParams(n=5))
        parent = Sequence([3] * 3, SamplingParams(n=2))
        plan = StepPlan((
            StepItem(decode.seq_id, 1, 1, True, True),
            StepItem(partial.seq_id, 0, 4, False, False),
            StepItem(parent.seq_id, 0, 3, False, True),
        ))
        logits = torch.zeros(2, 32)
        self.runner.run_model.return_value = logits
        self.runner.sampler.return_value = torch.tensor([[8, 9], [21, 22]])
        result = self.runner.run([decode, partial, parent], plan)

        self.runner.prepare_sample.assert_called_once_with([decode, parent])
        self.runner.sampler.assert_called_once_with(logits, num_samples=2)
        self.assertEqual(result, [8, None, [21, 22]])

    def test_cleanup_on_error_preserves_exception(self):
        seq = Sequence([1])
        plan = StepPlan((StepItem(seq.seq_id, 0, 1, True, True),))
        for method in (self.runner.run_model, self.runner.sampler):
            error = RuntimeError("injected failure")
            method.side_effect = error
            with self.assertRaises(RuntimeError) as caught:
                self.runner.run([seq], plan)
            method.side_effect = None
            self.assertIs(caught.exception, error)
            self.assertEqual(get_context(), Context())


if __name__ == "__main__":
    unittest.main()
