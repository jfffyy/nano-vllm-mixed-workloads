"""不加载模型权重，验证 Python、C++ 和 CUDA 之间的 KV 复制。"""

import sys
import unittest
from math import prod
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.kernels.kv_copy import CudaBlockCopier, _build_block_prefix, _validate_tasks
from nanovllm.kernels.kv_quant import read_kv_cache, write_kv_cache
from nanovllm.sampling_params import SamplingParams


class CopyInputTest(unittest.TestCase):
    def test_block_prefix_rounds_each_task_separately(self):
        self.assertEqual(_build_block_prefix((), 128), [0])
        tasks = ((0, 3, 3), (1, 4, 5), (2, 5, 4))
        self.assertEqual(_build_block_prefix(tasks, 128), [0, 2, 5, 7])
        # 每个任务的复制单元数分别在 256 的左侧、边界和右侧。
        tasks = ((0, 3, 255), (1, 4, 256), (2, 5, 257))
        self.assertEqual(_build_block_prefix(tasks, 1), [0, 1, 2, 4])

    def test_prefix_grid_overflow(self):
        # 每个任务的复制单元数能用 int32 表示，累加后的线程块数超限。
        tasks = tuple((0, i + 1, 2**31 - 1) for i in range(256))
        with self.assertRaisesRegex(ValueError, "Grid X"):
            _build_block_prefix(tasks, 1)

    def test_invalid_indices_lengths_and_conflicts(self):
        for tasks in (
            ((-1, 2, 1),), ((0, 4, 1),), ((0, 1, 0),), ((0, 1, 9),),
            ((2, 2, 1),), ((0, 2, 1), (1, 2, 1)), ((0, 1, 2), (1, 2, 3)),
        ):
            with self.subTest(tasks=tasks), self.assertRaises(ValueError):
                _validate_tasks(tasks, 4, 8)
        with self.assertRaises(TypeError):
            _validate_tasks(((0, 1, 1.5),), 4, 8)

    def test_cpu_cache_rejected_before_compilation(self):
        with self.assertRaises(ValueError):
            CudaBlockCopier(torch.empty(2, 1, 2, 8, 1, 2, dtype=torch.float16, device="cpu"), 1)


@unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
class CudaBlockCopyTest(unittest.TestCase):
    use_prefix = False

    def compare(self, shape, dtype, tasks, *, vectorized, offset=0):
        # 随机 16 位模式包含 NaN 等特殊值。按位比较也能发现目标前缀以外的误写。
        bits = torch.randint(-32768, 32768, (prod(shape) + offset,), device="cuda", dtype=torch.int16)
        cache = bits[offset:].view(dtype).view(shape)
        expected_bits = bits.clone()
        expected = expected_bits[offset:].view(dtype).view(shape)
        for src, dst, count in tasks:
            expected[:, :, dst, :count].copy_(expected[:, :, src, :count])
        copier = CudaBlockCopier(cache, len(tasks), use_prefix=self.use_prefix)
        self.assertEqual(copier._use_vectorized, vectorized)
        self.assertEqual(copier._units_per_token, shape[-2] * shape[-1] // (8 if vectorized else 1))
        copier.copy_blocks(tasks)
        self.assertTrue(torch.equal(bits, expected_bits))

    def test_schedule_four_branches_and_copy_shared_tail(self):
        with patch.object(Config, "__post_init__", return_value=None):
            config = Config(model="", max_num_seqs=4, num_kvcache_blocks=4)
        scheduler = Scheduler(config)
        scheduler.add(Sequence([7] * 200, SamplingParams(n=4, max_tokens=2, ignore_eos=True)))
        seqs, plan = scheduler.schedule()
        scheduler.postprocess(seqs, [[11, 12, 13, 14]], plan)
        _, decode = scheduler.schedule()
        self.assertEqual(decode.copy_tasks, ((0, 1, 200), (0, 2, 200), (0, 3, 200)))
        self.compare((2, 28, 4, 256, 8, 128), torch.bfloat16, decode.copy_tasks, vectorized=True)

    def test_unequal_lengths_and_partial_thread_blocks(self):
        tasks = ((0, 3, 1), (1, 4, 17), (2, 5, 8))
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.compare((2, 3, 7, 17, 3, 8), dtype, tasks, vectorized=True)
                # 每个 token 有 21 个元素，不能直接按 8 个元素分组。
                self.compare((2, 3, 7, 17, 3, 7), dtype, tasks, vectorized=False)

    def test_unaligned_contiguous_view_falls_back_to_scalar(self):
        # 在同一设备上交替使用不同宽度，验证内核缓存不会混用两条路径。
        shape = (2, 2, 4, 256, 8, 128)
        tasks = ((0, 1, 201), (0, 2, 1))
        for offset, vectorized in ((0, True), (1, False), (8, True)):
            with self.subTest(offset=offset):
                self.compare(shape, torch.bfloat16, tasks, vectorized=vectorized, offset=offset)

    def test_current_stream_and_repeated_submissions(self):
        cache = torch.zeros(2, 2, 4, 8, 1, 16, dtype=torch.float16, device="cuda")
        copier = CudaBlockCopier(cache, 2, use_prefix=self.use_prefix)
        other = torch.cuda.Stream()
        other.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(other):
            cache[:, :, 0].fill_(7)
            copier.copy_blocks(((0, 1, 6), (0, 2, 4)))
            copier.copy_blocks(((1, 3, 5),))
            snapshot = cache.clone()
        torch.cuda.current_stream().wait_stream(other)
        expected = torch.zeros_like(cache)
        for block, count in enumerate((8, 6, 4, 5)):
            expected[:, :, block, :count].fill_(7)
        self.assertTrue(torch.equal(snapshot, expected))

    def test_empty_batch_and_capacity(self):
        cache = torch.zeros(2, 2, 3, 8, 1, 16, dtype=torch.float16, device="cuda")
        copier = CudaBlockCopier(cache, 1, use_prefix=self.use_prefix)
        copier.copy_blocks(())
        with self.assertRaises(ValueError):
            copier.copy_blocks(((0, 1, 1), (0, 2, 2)))
        self.assertEqual(cache.count_nonzero().item(), 0)

    def test_reject_wrong_dtype_or_layout(self):
        cache = torch.empty(2, 1, 3, 8, 2, 4, device="cuda", dtype=torch.float32)
        with self.assertRaises(TypeError):
            CudaBlockCopier(cache, 1, use_prefix=self.use_prefix)
        with self.assertRaises(ValueError):
            CudaBlockCopier(cache.half().transpose(-1, -2), 1, use_prefix=self.use_prefix)


class CudaPrefixCopyTest(CudaBlockCopyTest):
    """同样的逐位校验覆盖二维 Grid，并额外检查二分边界和任务表复用。"""

    use_prefix = True

    def test_prefix_grid_does_not_use_z_for_tasks(self):
        n = 65536
        cache = torch.zeros((2, 1, n + 1, 1, 1, 8), device="cuda", dtype=torch.float16)
        cache[:, :, 0].fill_(7)
        with self.assertRaisesRegex(ValueError, "Grid Z"):
            CudaBlockCopier(cache, n)
        copier = CudaBlockCopier(cache, n, use_prefix=True)
        copier.copy_blocks(tuple((0, dest, 1) for dest in range(1, n + 1)))
        self.assertTrue(cache.eq(7).all().item())

    def test_prefix_task_boundaries(self):
        tasks = ((0, 3, 3), (1, 4, 5), (2, 5, 4))
        self.compare((2, 2, 6, 8, 8, 128), torch.bfloat16, tasks, vectorized=True)
        for n in (1, 33, 512):
            # 长短交错，块的起点和最后一个块都必须能找到正确的任务。
            tasks = tuple((i % 3, 3 + i, (1, 32, 33, 64, 65)[i % 5]) for i in range(n))
            self.compare((2, 2, n + 3, 65, 1, 64), torch.float16, tasks, vectorized=True)

    def test_reuse_buffer_with_fewer_tasks_on_another_stream(self):
        cache = torch.randn(2, 2, 6, 9, 8, 128, device="cuda", dtype=torch.float16)
        expected = cache.clone()
        copier = CudaBlockCopier(cache, 3, use_prefix=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for tasks in (((0, 3, 9), (1, 4, 3), (2, 5, 1)), ((4, 0, 8), (5, 1, 7)), ((0, 2, 5),)):
                copier.copy_blocks(tasks)
                for src, dst, count in tasks:
                    expected[:, :, dst, :count].copy_(expected[:, :, src, :count])
        torch.cuda.current_stream().wait_stream(stream)
        self.assertTrue(torch.equal(cache, expected))


@unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
class CudaInt8CopyTest(unittest.TestCase):
    def test_fused_copy_preserves_bits_and_tails(self):
        # 包括只复制 5 个 token 的情况，以及连续视图的首地址不满足向量对齐的情况。
        tasks = ((0, 2, 1), (0, 3, 5), (1, 4, 16), (1, 5, 17), (0, 6, 65))
        for heads, dim, data_offset, scale_offset, width in (
            (2, 128, 0, 0, 8),
            (8, 128, 0, 0, 16),
            (8, 128, 1, 2, 8),
            (8, 128, 0, 1, 4),
            (3, 7, 0, 0, 4),
            (6, 96, 0, 0, 8),   # 一个线程块无法容纳整数个 token
            (16, 1, 0, 0, 16),  # scale 复制单元数多于 KV 复制单元数
        ):
            shape = (2, 2, 7, 65, heads, dim)
            scale_shape = shape[:-1] + (1,)
            data = torch.randint(-128, 128, (prod(shape) + data_offset,), device="cuda", dtype=torch.int8)
            bits = torch.randint(-2**31, 2**31, (prod(scale_shape) + scale_offset,), device="cuda", dtype=torch.int32)
            expected_data, expected_bits = data.clone(), bits.clone()
            for t in (expected_data[data_offset:].view(shape), expected_bits[scale_offset:].view(scale_shape)):
                for src, dst, count in tasks:
                    t[:, :, dst, :count].copy_(t[:, :, src, :count])
            for prefix in (False, True):
                with self.subTest(heads=heads, dim=dim, width=width, prefix=prefix):
                    actual_data, actual_bits = data.clone(), bits.clone()
                    cache = actual_data[data_offset:].view(shape)
                    scales = actual_bits[scale_offset:].view(torch.float32).view(scale_shape)
                    copier = CudaBlockCopier(cache, len(tasks), use_prefix=prefix, scale_cache=scales)
                    self.assertEqual(copier._scale_bytes, width)
                    copier.copy_blocks(tasks)
                    self.assertTrue(torch.equal(actual_data, expected_data))
                    self.assertTrue(torch.equal(actual_bits, expected_bits))

    def test_two_heads_copy_then_append_independent_tokens(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            cache = torch.zeros(2, 1, 2, 8, 2, 128, device="cuda", dtype=torch.int8)
            scales = torch.zeros_like(cache[..., :1], dtype=torch.float32)
            copier = CudaBlockCopier(cache, 1, use_prefix=True, scale_cache=scales)
            k, s = cache[0, 0], scales[0, 0]
            x = torch.randn(5, 2, 128, device="cuda")
            write_kv_cache(x, k, s, torch.arange(5, device="cuda"))
            parent = torch.tensor([0], device="cuda")
            child = torch.tensor([1], device="cuda")
            expected = read_kv_cache(k, s, parent, 5)
            copier.copy_blocks(((0, 1, 5),))
            new = torch.tensor([2., -40.], device="cuda")[:, None, None].expand(2, 2, 128)
            write_kv_cache(new, k, s, torch.tensor([5, 13], device="cuda"))
            for i, table in enumerate((parent, child)):
                result = read_kv_cache(k, s, table, 6)
                self.assertTrue(torch.equal(result[:5], expected))
                self.assertTrue(torch.equal(result[5], new[i].bfloat16()))

    def test_invalid_scale_pool(self):
        cache = torch.empty(2, 1, 2, 8, 2, 128, device="cuda", dtype=torch.int8)
        scales = torch.empty((*cache.shape[:-1], 1), device="cuda", dtype=torch.float32)
        with self.assertRaises(TypeError):
            CudaBlockCopier(cache, 1, scale_cache=scales.half())
        alias = cache.view(torch.float32).flatten()[:scales.numel()].view_as(scales)
        for invalid in (None, alias, scales[..., :1, :], scales.cpu(), scales.requires_grad_()):
            with self.assertRaises(ValueError):
                CudaBlockCopier(cache, 1, scale_cache=invalid)
        with self.assertRaises(ValueError):
            CudaBlockCopier(cache.half(), 1, scale_cache=scales)


if __name__ == "__main__":
    unittest.main()
