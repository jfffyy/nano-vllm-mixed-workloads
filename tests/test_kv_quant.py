"""验证 INT8 KV 量化的数值、广播与舍入误差，无需加载模型。"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.kernels.kv_quant import (
    dequantize_kv, quantize_kv, read_kv_cache, write_kv_cache,
)


class KVQuantTest(unittest.TestCase):
    def test_independent_scales_per_token_and_head(self):
        x = torch.tensor([
            [[100., 50., -80., 30.], [0.1, 0.2, -0.3, 0.4]],
            [[0., 0., 0., 0.], [-2., -2., -2., -2.]],
        ])
        q, scale = quantize_kv(x)
        expected = torch.tensor([
            [[127, 64, -102, 38], [32, 64, -95, 127]],
            [[0, 0, 0, 0], [-127, -127, -127, -127]],
        ], dtype=torch.int8)
        torch.testing.assert_close(q, expected)
        torch.testing.assert_close(scale, torch.tensor([[[100 / 127], [0.4 / 127]], [[1.], [2 / 127]]]))
        torch.testing.assert_close(dequantize_kv(q, scale)[1], x[1])

    def check_round_trip(self, device):
        rng = torch.Generator().manual_seed(7)
        x = torch.randn(257, 8, 128, generator=rng).bfloat16()
        x[0].zero_()
        x[1, 0, 0] = 40  # 单个离群值只影响所在头
        x = x.to(device)
        q, scale = quantize_kv(x)
        self.assertEqual(q.shape, x.shape)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(scale.shape, (257, 8, 1))
        self.assertEqual(scale.dtype, torch.float32)
        self.assertTrue((q >= -127).all())
        self.assertTrue((scale > 0).all())
        restored = dequantize_kv(q, scale)
        self.assertTrue(((restored - x.float()).abs() <= scale / 2 + 1e-5).all())
        torch.testing.assert_close(dequantize_kv(q, scale, x.dtype), restored.bfloat16())

    def test_cpu_round_trip(self):
        self.check_round_trip("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
    def test_cuda_round_trip(self):
        self.check_round_trip("cuda")

    def test_debug_reports_nonfinite_position(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            x = torch.zeros(1, 2, 4)
            x[0, 1, 2] = value
            with self.assertRaisesRegex(ValueError, r"\(0, 1, 2\)"):
                quantize_kv(x, check_finite=True)

    def test_reject_missing_scale_dimension(self):
        q, scale = quantize_kv(torch.ones(1, 2, 2))
        with self.assertRaisesRegex(ValueError, "scale"):
            dequantize_kv(q, scale.squeeze(-1))


class PagedKVTest(unittest.TestCase):
    def check_page_boundaries(self, device):
        # 手工列出三个物理区间，避免读写复用相同的地址公式而漏掉映射错误。
        table = torch.tensor([3, 1, 5, -1], dtype=torch.int32, device=device)
        slots = torch.cat([torch.arange(768, 1024), torch.arange(256, 512), torch.arange(1280, 1368)])
        slots = slots.to(device=device, dtype=torch.int32)
        rng = torch.Generator().manual_seed(77)
        x = torch.randn(600, 8, 128, generator=rng).bfloat16().to(device)
        for n in (0, 255, 256, 257, 513, 600):
            with self.subTest(device=device, seq_len=n):
                cache = torch.full((6, 256, 8, 128), -128, dtype=torch.int8, device=device)
                scales = torch.full((6, 256, 8, 1), -1., dtype=torch.float32, device=device)
                write_kv_cache(x[:n], cache, scales, slots[:n])
                q, s = quantize_kv(x[:n])
                # 直接检查物理页内的 INT8 编码和 FP32 scale，包括未写入的区域。
                for page, start in ((3, 0), (1, 256), (5, 512)):
                    count = min(256, max(0, n - start))
                    self.assertTrue(torch.equal(cache[page, :count], q[start:start + count]))
                    self.assertTrue(torch.equal(scales[page, :count], s[start:start + count]))
                self.assertEqual((cache != -128).sum().item(), q.numel())
                self.assertEqual((scales != -1).sum().item(), s.numel())

                for dtype in (torch.float32, torch.bfloat16):
                    actual = read_kv_cache(cache, scales, table, n, dtype)
                    self.assertEqual(actual.dtype, dtype)
                    self.assertTrue(torch.equal(actual, dequantize_kv(q, s, dtype)))

    def test_page_boundaries_cpu(self):
        self.check_page_boundaries("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
    def test_page_boundaries_cuda(self):
        self.check_page_boundaries("cuda")

    def test_skip_padding_and_leave_other_slots_untouched(self):
        cache = torch.full((2, 4, 1, 2), -128, dtype=torch.int8)
        scales = torch.full((2, 4, 1, 1), -1.)
        x = torch.tensor([[[1., 2.]], [[9., 9.]], [[3., -4.]]])
        write_kv_cache(x, cache, scales, torch.tensor([4, -1, 0]))
        write_kv_cache(x, cache, scales, torch.tensor([-1, -1, -1]))
        q, s = quantize_kv(x[[2, 0]])
        self.assertTrue(torch.equal(cache[:, 0], q))
        self.assertTrue(torch.equal(scales[:, 0], s))
        self.assertTrue((cache[:, 1:] == -128).all())
        self.assertTrue((scales[:, 1:] == -1).all())

    def test_shared_prefix_and_private_tails_across_layers(self):
        # 两条请求共享第 2 页，后缀分别写入第 0、1 页。K/V 和层之间的 scale 各自独立。
        cache = torch.zeros(2, 2, 3, 4, 2, 8, dtype=torch.int8)
        scales = torch.zeros(2, 2, 3, 4, 2, 1)
        rng = torch.Generator().manual_seed(16)
        x = torch.randn(2, 2, 6, 2, 8, generator=rng)
        x[1] *= 100
        for kind in range(2):
            for layer in range(2):
                data, c, s = x[kind, layer], cache[kind, layer], scales[kind, layer]
                write_kv_cache(data[:4], c, s, torch.arange(8, 12))
                write_kv_cache(data[4:5], c, s, torch.tensor([0]))
                write_kv_cache(data[5:], c, s, torch.tensor([4]))

        for kind in range(2):
            for layer in range(2):
                c, s = cache[kind, layer], scales[kind, layer]
                for tail in (0, 1):
                    table = torch.tensor([2, tail])
                    q, ref_scale = quantize_kv(x[kind, layer, [0, 1, 2, 3, 4 + tail]])
                    self.assertTrue(torch.equal(s[2], ref_scale[:4]))
                    self.assertTrue(torch.equal(s[tail, 0], ref_scale[4]))
                    actual = read_kv_cache(c, s, table, 5)
                    self.assertTrue(torch.equal(actual, dequantize_kv(q, ref_scale, torch.bfloat16)))

    def test_reused_page_reads_only_new_length(self):
        cache = torch.empty(1, 4, 1, 2, dtype=torch.int8)
        scales = torch.empty(1, 4, 1, 1)
        write_kv_cache(torch.full((4, 1, 2), 40.), cache, scales, torch.arange(4))
        old_q, old_scale = cache.clone(), scales.clone()
        x = torch.full((3, 1, 2), -2.)
        write_kv_cache(x, cache, scales, torch.arange(3))
        self.assertTrue(torch.equal(cache[0, 3], old_q[0, 3]))
        self.assertTrue(torch.equal(scales[0, 3], old_scale[0, 3]))
        actual = read_kv_cache(cache, scales, torch.tensor([0]), 3)
        torch.testing.assert_close(actual, x.bfloat16())

    def test_invalid_addresses_fail_before_access(self):
        cache = torch.zeros(2, 4, 1, 2, dtype=torch.int8)
        scales = torch.zeros(2, 4, 1, 1)
        for slots in ([0, -2], [0, 8], [1, 1]):
            with self.subTest(slots=slots), self.assertRaises(ValueError):
                write_kv_cache(torch.ones(2, 1, 2), cache, scales, torch.tensor(slots))
        self.assertFalse(cache.any() or scales.any())
        for table, n in (([0, -1], 5), ([0, 2], 5), ([0], 5), ([0], -1)):
            with self.subTest(table=table, seq_len=n), self.assertRaises(ValueError):
                read_kv_cache(cache, scales, torch.tensor(table), n)


if __name__ == "__main__":
    unittest.main()
