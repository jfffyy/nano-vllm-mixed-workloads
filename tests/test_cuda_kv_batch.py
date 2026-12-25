"""独立验证变长 Decode、非连续物理页和交换删除后的分段归并。"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.kernels.kv_attention import int8_decode_attention
from nanovllm.kernels.kv_batch import Int8DecodeBatch, select_batch_split_size
from nanovllm.kernels.kv_quant import quantize_kv, read_kv_cache


def example(lengths, group=2, page_size=17):
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(120)
    pages = [(n - 1) // page_size + 1 for n in lengths]
    table = torch.full((len(lengths), max(pages)), -1, device=device, dtype=torch.int32)
    order = torch.randperm(sum(pages), generator=rng, device=device, dtype=torch.int32)
    offset = 0
    for row, count in enumerate(pages):
        table[row, :count] = order[offset:offset + count]
        offset += count
    # 允许多个请求共享物理前缀，其余页各自独立。
    table[:, 0] = table[0, 0].clone()
    q = torch.randn(len(lengths), 2 * group, 128, device=device, dtype=torch.bfloat16, generator=rng)
    kv = torch.randn(2, sum(pages), page_size, 2, 128, device=device, dtype=q.dtype, generator=rng)
    codes, scales = quantize_kv(kv)
    return q, *codes, *scales, table


def reference(q, k, v, ks, vs, table, lengths, scale):
    rows = []
    for i, n in enumerate(lengths):
        keys = read_kv_cache(k, ks, table[i], n).float()
        values = read_kv_cache(v, vs, table[i], n).float()
        query = q[i].float().view(k.size(2), -1, 128)
        scores = torch.einsum("hgd,thd->hgt", query, keys) * scale
        rows.append(torch.einsum("hgt,thd->hgd", scores.softmax(-1), values).reshape_as(q[i]))
    return torch.stack(rows)


class BatchSplitPolicyTest(unittest.TestCase):
    def test_shape_model_and_order(self):
        self.assertEqual(select_batch_split_size([512] * 4), 32)
        self.assertEqual(select_batch_split_size([512] * 16), 128)
        self.assertEqual(select_batch_split_size([8192] * 4), 256)
        self.assertEqual(select_batch_split_size([512] * 4, group_size=4), 128)
        self.assertEqual(select_batch_split_size([512] * 4, kv_heads=4), 16)
        # 实际段数为 85 或 43，两者距离 64 都差 21，优先选择并行度更高的配置。
        lengths = [128, 512, 2048, 8192]
        self.assertEqual(select_batch_split_size(lengths), 128)
        self.assertEqual(select_batch_split_size(lengths[::-1]), 128)

    def test_round_each_request_separately(self):
        # 都是 32 个请求、4096 个 token。31 个短请求仍各占一段。
        self.assertEqual(select_batch_split_size([128] * 32), 64)
        self.assertEqual(select_batch_split_size([4065] + [1] * 31), 128)

    def test_capacity_and_single_request(self):
        select = select_batch_split_size
        self.assertEqual(select([8192]), 128)
        self.assertEqual(select([8192], capacity=32), 256)
        self.assertEqual(select([128, 512, 2048, 8192], capacity=64), 256)
        self.assertEqual(select([512] * 4, capacity=4), 512)
        self.assertEqual(select([2**31 - 1], capacity=1), 2**31 - 1)
        with self.assertRaisesRegex(ValueError, "capacity"):
            select([1, 1], capacity=1)

    def test_bad_inputs(self):
        for lengths in ([], [0], [1, -1], [True], [2**31]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                select_batch_split_size(lengths)
        for options in ({"capacity": 65536}, {"kv_heads": 0}, {"group_size": 33}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                select_batch_split_size([1], **options)


@unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
class Int8DecodeBatchTest(unittest.TestCase):
    def test_auto_replans_when_batch_changes(self):
        batch = Int8DecodeBatch(128, kv_heads=2, group_size=2, min_saved_bytes=0)
        self.assertIsNone(batch.split_size)
        for lengths in ([128] * 4, [1024] * 4, [1024, 10], [17, 512, 257, 1]):
            ids = [70, 13, 25, 42][:len(lengths)]
            batch.prepare(ids, lengths)
            split = batch.split_size
            assert split is not None
            self.assertEqual(split, select_batch_split_size(lengths, capacity=128, kv_heads=2))
            self.assertEqual(batch.num_splits, sum((n - 1) // split + 1 for n in lengths))
            args = example(lengths)
            actual = batch.run(*args, output_dtype=torch.float32)
            expected = reference(*args, lengths, 128 ** -0.5)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
        batch.prepare([], [])
        self.assertIsNone(batch.split_size)
        self.assertEqual(batch.num_splits, 0)

    def test_manual_override_and_capacity_fallback(self):
        batch = Int8DecodeBatch(4, kv_heads=2)
        ids, lengths = [5, 10], [513, 513]
        batch.prepare(ids, lengths)
        self.assertEqual(batch.split_size, 512)
        args = example(lengths)
        actual = batch.run(*args, output_dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "capacity"):
            batch.prepare(ids, lengths, split_size=256)
        self.assertEqual(batch.split_size, 512)
        batch.prepare(ids, lengths, split_size=512)
        manual = batch.run(*args, output_dtype=torch.float32)
        torch.testing.assert_close(actual, manual, atol=0, rtol=0)
        batch.prepare(ids, lengths, split_size=513)
        self.assertEqual(batch.split_size, 513)
        self.assertEqual(batch.num_splits, 2)

    def test_mixed_lengths_and_partial_tiles(self):
        lengths = [1, 17, 18, 33, 513, 1025]
        batch = Int8DecodeBatch(256)
        for group, tile in ((1, 4), (2, 8), (4, 16), (3, 32), (16, None)):
            with self.subTest(group=group, tile=tile):
                args = example(lengths, group)
                batch.prepare(range(len(lengths)), lengths, split_size=9)
                expected = reference(*args, lengths, 0.125)
                actual = batch.run(*args, tile_size=tile, softmax_scale=0.125, output_dtype=torch.float32)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
                rounded = batch.run(*args, tile_size=tile, softmax_scale=0.125)
                torch.testing.assert_close(rounded, actual.bfloat16(), atol=0, rtol=0)

    def test_swap_delete_reorder_and_reuse(self):
        batch = Int8DecodeBatch(128, min_saved_bytes=0)
        lengths = [128, 512, 2048, 8192]
        q, k, v, ks, vs, table = example(lengths, page_size=256)
        ids = [11, 42, 10**12, 76]
        for order, split in (([0, 1, 2, 3], 256), ([3, 0, 2], 256), ([3], 256),
                             ([2, 3, 0], 256), ([0, 3, 1, 2], 128), ([3, 2, 0, 1], 256)):
            with self.subTest(order=order, split=split):
                selected = [lengths[i] for i in order]
                batch.prepare([ids[i] for i in order], selected, split_size=split)
                self.assertEqual(batch.num_splits, sum((n + split - 1) // split for n in selected))
                actual = batch.run(q[order], k, v, ks, vs, table[order], tile_size=8,
                                   output_dtype=torch.float32)
                eager = torch.stack([
                    int8_decode_attention(q[i], k, v, ks, vs, table[i], lengths[i],
                                          split_size=split, tile_size=8, output_dtype=torch.float32)
                    for i in order
                ])
                torch.testing.assert_close(actual, eager, atol=0, rtol=0)

    def test_lengths_change_without_new_task(self):
        args = example([17, 35])
        batch = Int8DecodeBatch(4)
        for lengths in ([1, 18], [2, 19], [17, 35]):
            batch.prepare([21, 31], lengths, split_size=32)
            actual = batch.run(*args, output_dtype=torch.float32)
            expected = reference(*args, lengths, 128 ** -0.5)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)

    def test_validate_inputs_and_ignore_padding(self):
        q, k, v, ks, vs, table = example([1, 18])
        batch = Int8DecodeBatch(2)
        for ids, lengths, split in (([0, 0], [1, 1], 1), ([1], [0], 1), ([1], [], 1),
                                    ([1], [3], 1), ([1], [1], 0), ([-1], [1], 9)):
            with self.assertRaises(ValueError):
                batch.prepare(ids, lengths, split_size=split)
        batch.prepare([0, 1], [1, 18])
        with self.assertRaisesRegex(ValueError, "请求数"):
            batch.run(q[:1], k, v, ks, vs, table)
        with self.assertRaisesRegex(ValueError, "块表"):
            batch.run(q, k, v, ks, vs, table[:, :1].contiguous())
        table[0, 1] = 9999  # 这个位置是填充，不能误报
        good = batch.run(q, k, v, ks, vs, table)
        table[1, 1] = -1
        with self.assertRaisesRegex(ValueError, "页号"):
            batch.run(q, k, v, ks, vs, table)
        bad = batch.run(q, k, v, ks, vs, table, check_table=False)
        self.assertTrue(bad[1].isnan().all())
        torch.testing.assert_close(good[0], bad[0], atol=0, rtol=0)
        batch.prepare([], [])
        self.assertEqual(batch.num_splits, 0)
        with self.assertRaisesRegex(RuntimeError, "prepare"):
            batch.run(q, k, v, ks, vs, table)

    def test_reuse_across_layers_and_graph_replay(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            batch = Int8DecodeBatch(32)
            lengths = [17, 50, 150]
            args = example(lengths)
            batch.prepare([5, 7, 8], lengths, split_size=16)
            batch.run(*args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = batch.run(*args, check_table=False, output_dtype=torch.float32)
            for _ in range(2):
                args[0].neg_()
                graph.replay()
                expected = reference(*args, lengths, 128 ** -0.5)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
