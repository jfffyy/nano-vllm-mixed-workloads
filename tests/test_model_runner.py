"""用轻量的模型替身检查分桶、选择性采样和每轮的上下文清理。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.config import Config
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


class CopyBackendTest(unittest.TestCase):
    @staticmethod
    def make_runner(**kwargs):
        # 用小型 CPU 张量验证初始化和分支选择，不依赖模型权重或 CUDA 编译器。
        hf = Mock(num_hidden_layers=1, num_key_value_heads=1, head_dim=1,
                  hidden_size=1, num_attention_heads=1, max_position_embeddings=512,
                  dtype=torch.float32)
        with patch("nanovllm.config.AutoConfig.from_pretrained", return_value=hf):
            config = Config(model=str(Path(__file__).parent), max_num_seqs=4,
                            gpu_memory_utilization=1.0, **kwargs)
        runner = ModelRunner.__new__(ModelRunner)
        runner.config = config
        runner.world_size = 1
        runner.block_size = config.kvcache_block_size
        runner.model = torch.nn.Module()
        stats = {"allocated_bytes.all.peak": 0, "allocated_bytes.all.current": 0}
        with (
            torch.device("cpu"),
            patch("torch.cuda.mem_get_info", return_value=(8192, 8192)),
            patch("torch.cuda.memory_stats", return_value=stats),
        ):
            runner.allocate_kv_cache()
        runner.kv_cache.zero_()
        runner.kv_cache[:, :, 0].fill_(7)
        return runner

    def test_default_copies_only_prefix_without_cuda_init(self):
        with patch("nanovllm.engine.model_runner.CudaBlockCopier") as factory:
            runner = self.make_runner()
            runner.copy_blocks(((0, 1, 3),))
            factory.assert_not_called()
        self.assertIsNone(runner.block_copier)
        self.assertTrue((runner.kv_cache[:, :, 1, :3] == 7).all())
        self.assertTrue((runner.kv_cache[:, :, 1, 3:] == 0).all())

    def test_cuda_reuses_copier_without_also_running_torch_loop(self):
        tasks = ((0, 1, 3), (0, 2, 1))
        for backend in ("cuda", "cuda_prefix"):
            with self.subTest(backend=backend), patch("nanovllm.engine.model_runner.CudaBlockCopier") as factory:
                runner = self.make_runner(cow_backend=backend)
                for _ in range(2):
                    runner.copy_blocks(tasks)
                factory.assert_called_once_with(
                    runner.kv_cache, runner.config.max_num_seqs, use_prefix=backend == "cuda_prefix",
                )
                copy = factory.return_value.copy_blocks
                self.assertEqual(copy.call_count, 2)
                copy.assert_called_with(tasks)
                # 模拟的 CUDA 复制器没有写入，若又执行 PyTorch 循环，目标块会变为 7。
                self.assertTrue((runner.kv_cache[:, :, 1:] == 0).all())

    def test_unknown_backend_rejected(self):
        with self.assertRaisesRegex(ValueError, "cow_backend"):
            self.make_runner(cow_backend="invalid")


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
