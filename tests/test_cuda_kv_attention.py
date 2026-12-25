"""用独立的 FP32 GQA 参考计算验证两个 CUDA kernel，无需加载模型。"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.kernels.kv_attention import TILE_SIZES, int8_decode_attention, select_attention_config, select_tile_size
from nanovllm.kernels.kv_quant import dequantize_kv, quantize_kv, write_kv_cache


def example(length=257, heads=2, group=2, page_size=256):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(17)
    q = torch.randn(heads * group, 128, dtype=torch.bfloat16, device=device, generator=gen)
    inputs = torch.randn(2, length, heads, 128, dtype=q.dtype, device=device, generator=gen)
    pages = (length - 1) // page_size + 1
    table = torch.arange(pages * 2 - 1, -2, -2, device=device, dtype=torch.int32)
    # 物理页按奇数逆序，末尾 -1 是不用的填充。未写的 scale 保持 NaN。
    slots = torch.cat([torch.arange(p * page_size, (p + 1) * page_size, device=device)
                       for p in range(pages * 2 - 1, 0, -2)])[:length].int()
    pool = torch.empty(2, 2 * pages, page_size, heads, 128, device=device, dtype=torch.int8)
    scales = torch.full(pool.shape[:-1] + (1,), torch.nan, dtype=torch.float32, device=device)
    for src, dst, scale in zip(inputs, pool, scales):
        write_kv_cache(src, dst, scale, slots)
    keys, values = dequantize_kv(*quantize_kv(inputs), dtype=q.dtype).float()
    return (q, pool[0], pool[1], scales[0], scales[1], table, length), keys, values


def reference(q, k, v, scale):
    # 不复用 kernel 的寻址或归约逻辑，按 [KV 头, 组内 Q 头, 维度] 直接计算。
    grouped = q.float().view(k.size(1), -1, 128)
    scores = torch.einsum("hgd,thd->hgt", grouped, k) * scale
    return torch.einsum("hgt,thd->hgd", scores.softmax(-1), v).reshape_as(q)


class AttentionInputTest(unittest.TestCase):
    def test_joint_selection(self):
        # 同一 GQA 分组，随着序列增长增加每段长度，避免工作区和合并开销无限增加。
        for n, expected in [
            (257, (16, 16)), (1024, (32, 16)), (4096, (64, 8)), (4097, (64, 8)),
            (8192, (128, 8)), (16384, (256, 8)),
        ]:
            with self.subTest(n=n):
                self.assertEqual(select_attention_config(2, 8, n), expected)
        self.assertEqual(select_attention_config(4, 8, 8192), (256, 32))
        self.assertEqual(select_attention_config(2, 4, 8192), (64, 8))

    def test_partial_and_full_overrides(self):
        self.assertEqual(select_attention_config(2, 8, 8192, split_size=256), (256, 16))
        self.assertEqual(select_attention_config(2, 8, 8192, tile_size=32), (256, 32))
        with self.assertRaisesRegex(ValueError, "tile_size"):
            select_attention_config(2, 8, 8192, tile_size=32.0)
        self.assertEqual(select_attention_config(2, 8, 8192, split_size=39, tile_size=4), (39, 4))
        self.assertEqual(select_attention_config(2, 8, 65535, split_size=1), (1, 4))
        with self.assertRaisesRegex(ValueError, "Grid Y"):
            select_attention_config(2, 8, 65536, split_size=1)
        for invalid in (0, -1, True, 8.0, "auto", 2**31):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "split_size"):
                select_attention_config(2, 8, 8192, split_size=invalid)

    def test_tile_policy_covers_every_supported_group(self):
        for group in range(1, 33):
            tile = select_tile_size(group, 8, 8192, 256)
            self.assertIn(tile, TILE_SIZES)
            self.assertEqual(32 % tile, 0)
        for group in (0, -1, 33, 4.0, True):
            with self.assertRaises(ValueError):
                select_tile_size(group, 8, 8192, 256)

    def test_tile_depends_on_group_and_grid(self):
        self.assertEqual(select_tile_size(2, 8, 4096, 256), 32)
        self.assertEqual(select_tile_size(2, 8, 4097, 256), 16)
        self.assertEqual(select_tile_size(2, 8, 8193, 256), 8)
        self.assertEqual(select_tile_size(4, 8, 8192, 256), 32)
        self.assertEqual(select_tile_size(4, 8, 8192, 128), 16)
        self.assertEqual(select_tile_size(4, 8, 8192, 64), 8)
        self.assertEqual(select_tile_size(32, 8, 257, 256), 8)
        self.assertEqual(select_tile_size(2, 8, 1, 256), 4)
        self.assertEqual(select_tile_size(2, 8, 257, 7), 4)

    def test_cpu_rejected_before_compilation(self):
        x = torch.empty(1, device="cpu")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            int8_decode_attention(x, x, x, x, x, x, 1)


@unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
class CudaAttentionTest(unittest.TestCase):
    def test_auto_matches_selected_kernel_and_reference(self):
        for group, n in [(2, 4097), (4, 1025)]:
            args, k, v = example(n, heads=8, group=group)
            expected = reference(args[0], k, v, 128 ** -0.5)
            for options in ({}, {"split_size": 256}, {"tile_size": 16}):
                with self.subTest(group=group, n=n, options=options):
                    split, tile = select_attention_config(group, 8, n, **options)
                    result = int8_decode_attention(*args, output_dtype=torch.float32, **options)
                    manual = int8_decode_attention(*args, output_dtype=torch.float32,
                                                   split_size=split, tile_size=tile)
                    torch.testing.assert_close(result, manual, atol=0, rtol=0)
                    torch.testing.assert_close(result, expected, atol=2e-5, rtol=1e-5)

    def check(self, n, group, split, page_size=256):
        args, k, v = example(n, group=group, page_size=page_size)
        expected = reference(args[0], k, v, .125)
        raw = int8_decode_attention(*args, softmax_scale=.125, split_size=split, output_dtype=torch.float32)
        out = int8_decode_attention(*args, softmax_scale=.125, split_size=split)
        torch.testing.assert_close(raw, expected, rtol=1e-5, atol=2e-5)
        torch.testing.assert_close(out, raw.bfloat16(), rtol=0, atol=0)

    def test_pages_and_gqa(self):
        for n, group in [(1, 1), (7, 2), (8, 4), (255, 3), (256, 2), (257, 4), (513, 8), (9, 32)]:
            with self.subTest(n=n, group=group):
                self.check(n, group, 256)

    def test_partial_warps_and_multiple_rounds(self):
        for splits in (5, 31, 32, 33, 64, 70):
            with self.subTest(splits=splits):
                self.check(splits * 9 - 2, 2, 9, page_size=17)

    def test_tile_variants_share_inputs_and_handle_tails(self):
        # 非整页、非整段、非整 tile。轮换不同编译版本后再调用自动选择。
        for group in (2, 4, 16):
            args, k, v = example(257, group=group, page_size=17)
            expected = reference(args[0], k, v, 128 ** -0.5)
            variants = {}
            for tile in TILE_SIZES:
                with self.subTest(group=group, tile=tile):
                    result = int8_decode_attention(*args, tile_size=tile, split_size=39,
                                                   output_dtype=torch.float32)
                    torch.testing.assert_close(result, expected, rtol=1e-5, atol=2e-5)
                    variants[tile] = result
            auto = int8_decode_attention(*args, split_size=39, output_dtype=torch.float32)
            torch.testing.assert_close(auto, variants[select_tile_size(group, 2, 257, 39)], rtol=0, atol=0)

    def test_zero_keys_uniform_attention_including_last_token(self):
        args, _, v = example(257)
        args[1].zero_()
        result = int8_decode_attention(*args, output_dtype=torch.float32)
        torch.testing.assert_close(result, v.mean(0).repeat_interleave(2, 0), rtol=1e-5, atol=2e-6)

    def test_negative_maxima_and_rescaling(self):
        # 所有分数都小于 -1000。错误地用 0 初始化最大值会导致分母下溢。
        args, _, _ = example(3, heads=1, group=2)
        q, k, v, ks, vs, _, _ = args
        q.zero_()
        q[:, 0] = 1
        k.fill_(-1)
        v.fill_(1)
        ks[1, :3, 0, 0] = torch.tensor([2048., 1024., 1032.], device="cuda")
        vs[1, :3, 0, 0] = torch.tensor([1., 4., 8.], device="cuda")
        scores = torch.tensor([-2048., -1024., -1032.], dtype=torch.float32, device="cuda")
        expected = scores.softmax(0) @ vs[1, :3, 0, 0]
        for split in (1, 2, 3):
            output = int8_decode_attention(*args, split_size=split, softmax_scale=1, output_dtype=torch.float32)
            torch.testing.assert_close(output, expected.expand_as(output), rtol=1e-6, atol=1e-6)

    def test_invalid_arguments(self):
        args, _, _ = example()
        for index, value, exc in [
            (0, args[0].float(), TypeError), (0, args[0][:3], ValueError),
            (0, args[0][:, ::2], ValueError), (1, args[1].float(), TypeError),
            (3, args[3].half(), TypeError), (4, args[4].squeeze(-1), ValueError),
            (5, args[5].long(), TypeError), (6, 0, ValueError), (6, 1024, ValueError),
        ]:
            with self.subTest(index=index), self.assertRaises(exc):
                int8_decode_attention(*args[:index], value, *args[index + 1:])
        with self.assertRaises(ValueError):
            int8_decode_attention(*args, split_size=0)
        for tile in (0, 3, 12, 64, True, 8.0, "8"):
            with self.subTest(tile=tile), self.assertRaisesRegex(ValueError, "tile_size"):
                int8_decode_attention(*args, tile_size=tile)
        # 连续的切片也可能不满足 int4 读取的对齐要求。
        buf = torch.empty(args[1].numel() + 1, dtype=torch.int8, device="cuda")
        with self.assertRaisesRegex(ValueError, "16 字节"):
            int8_decode_attention(args[0], buf[1:].view_as(args[1]), *args[2:])
        for invalid in (-1, args[1].size(0)):
            args[5][0] = invalid
            with self.assertRaisesRegex(ValueError, "页号"):
                int8_decode_attention(*args)
            self.assertTrue(int8_decode_attention(*args, check_table=False).isnan().all())

    def test_nondefault_stream_and_graph_replay(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            args, k, v = example(513)
            int8_decode_attention(*args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = int8_decode_attention(*args, check_table=False, output_dtype=torch.float32)
            for _ in range(2):
                args[0].neg_()
                graph.replay()
                expected = reference(args[0], k, v, 128 ** -0.5)
                torch.testing.assert_close(out, expected, rtol=1e-5, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
