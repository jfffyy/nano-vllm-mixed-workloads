"""检查 INT8 在引擎中的分配、跨页读写、写时复制和多请求调度。"""

import pickle
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.config import Config
from nanovllm.engine.model_runner import ModelRunner, _compact_pages
from nanovllm.engine.scheduler import StepItem, StepPlan
from nanovllm.engine.sequence import Sequence
from nanovllm.kernels.kv_cache_int8 import store_int8_kv, unpack_int8_pages
from nanovllm.kernels.kv_quant import dequantize_kv, quantize_kv, read_kv_cache
from nanovllm.layers.attention import Attention
from nanovllm.utils.context import get_context, reset_context


def config(hf_overrides=None, **kwargs):
    spec = dict(dtype=torch.bfloat16, head_dim=128, num_key_value_heads=2, num_attention_heads=4,
                num_hidden_layers=1, max_position_embeddings=4096)
    spec.update(hf_overrides or {})
    with patch("nanovllm.config.AutoConfig.from_pretrained", return_value=SimpleNamespace(**spec)):
        return Config(model=str(Path(__file__).parent), max_num_seqs=4, **kwargs)


def seq(cached, count, blocks):
    s = Sequence([1] * (cached + count))
    s.num_cached_tokens = cached
    s.num_scheduled_tokens = count
    s.block_table = blocks
    return s


def runner(backend="torch", blocks=5):
    r = ModelRunner.__new__(ModelRunner)
    r.config = config(kv_cache_dtype="int8", num_kvcache_blocks=blocks, cow_backend=backend)
    r.world_size = 1
    r.block_size = 256
    r.enforce_eager = True
    r.model = Attention(4, 128, 128 ** -0.5, 2)
    with torch.device("cuda"):
        r.allocate_kv_cache()
    return r


class EngineConfigTest(unittest.TestCase):
    def test_opt_in_and_unsupported_models(self):
        self.assertFalse(config().enforce_eager)
        self.assertEqual(config().kv_cache_dtype, "auto")
        self.assertTrue(config(kv_cache_dtype="int8").enforce_eager)
        with self.assertRaisesRegex(ValueError, "kv_cache_dtype"):
            config(kv_cache_dtype="float8")
        for hf in ({"dtype": torch.float16}, {"head_dim": 64}, {"num_attention_heads": 3}):
            with self.subTest(hf=hf), self.assertRaisesRegex(ValueError, "INT8"):
                config(hf, kv_cache_dtype="int8")

    def test_page_compaction_includes_only_valid_prefix(self):
        seqs = [seq(256, 3, [7, 1, 9]), seq(0, 256, [7]), seq(0, 16, [3, 4])]
        pages, tables = _compact_pages(seqs, 256)
        self.assertEqual(pages, [[7, 256], [1, 3], [3, 16]])
        self.assertEqual(tables, [[0, 1], [0, -1], [2, -1]])

    def test_auto_pool_reserves_scales_workspace_and_temporary_pages(self):
        r = ModelRunner.__new__(ModelRunner)
        r.world_size, r.block_size = 1, 256
        r.model = torch.nn.Module()
        r.config = config(kv_cache_dtype="int8", gpu_memory_utilization=1.0, max_model_len=256)
        # 4 条请求，每条 16 段。让预算刚好比 3 个块少 1 字节。
        tables = (64 * 5 + 4 * 4) * 4
        workspace = 64 * 4 * 130 * 4
        per_block = 2 * 256 * 2 * (128 + 4 + 128 * 2)
        budget = tables + workspace + 3 * per_block - 1
        stats = {"allocated_bytes.all.peak": 0, "allocated_bytes.all.current": 0}
        with (
            torch.device("cpu"),
            patch("torch.cuda.mem_get_info", return_value=(budget, budget)),
            patch("torch.cuda.memory_stats", return_value=stats),
            patch("nanovllm.engine.model_runner.Int8DecodeBatch") as factory,
        ):
            r.allocate_kv_cache()
            self.assertEqual(r.config.num_kvcache_blocks, 2)
            self.assertEqual(r.kv_cache.shape[2], 2)
            self.assertEqual(r.kv_scales.shape[2], 2)
            r.config.num_kvcache_blocks = 3
            with self.assertRaisesRegex(RuntimeError, "可用块数为 2"):
                r.allocate_kv_cache()
            factory.assert_called_once_with(64, kv_heads=2, group_size=2)


@unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
class Int8EngineTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        self.gen = torch.Generator(device="cuda").manual_seed(22)

    def rand(self, *shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda", generator=self.gen)

    def test_pool_size_and_cow_backends(self):
        for backend in ("torch", "cuda", "cuda_prefix"):
            with self.subTest(backend=backend):
                r = runner(backend)
                self.assertEqual(r.kv_cache.dtype, torch.int8)
                self.assertEqual(r.kv_scales.dtype, torch.float32)
                self.assertEqual(r.kv_cache.nbytes + r.kv_scales.nbytes, 2 * 5 * 256 * 2 * (128 + 4))
                r.kv_cache.zero_()
                r.kv_scales.zero_()
                r.kv_cache[:, :, 1].fill_(10)
                r.kv_scales[:, :, 1].fill_(0.5)
                r.copy_blocks(((1, 2, 19),))
                for pool in (r.kv_cache, r.kv_scales):
                    self.assertTrue(torch.equal(pool[:, :, 1, :19], pool[:, :, 2, :19]))
                    self.assertEqual(pool[:, :, 2, 19:].count_nonzero(), 0)

    def test_pool_uses_minimum_budget_across_ranks(self):
        r = ModelRunner.__new__(ModelRunner)
        r.config = config(kv_cache_dtype="int8", tensor_parallel_size=2, max_model_len=256)
        r.world_size, r.block_size = 2, 256
        r.model = torch.nn.Module()
        stats = {"allocated_bytes.all.peak": 0, "allocated_bytes.all.current": 0}

        def reduce(limit, op):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            self.assertGreater(limit.item(), 3)
            limit.fill_(3)

        with (
            torch.device("cuda"),
            patch("torch.cuda.mem_get_info", return_value=(2**24, 2**24)),
            patch("torch.cuda.memory_stats", return_value=stats),
            patch("torch.distributed.all_reduce", side_effect=reduce),
        ):
            r.allocate_kv_cache()
        self.assertEqual(r.config.num_kvcache_blocks, 3)
        self.assertEqual(r.kv_cache.shape[2], 3)
        self.assertEqual(r.kv_scales.shape[2], 3)

    def test_mixed_batch_on_worker_receives_only_final_decode_token(self):
        r = runner()
        decoding = seq(2, 1, [0])
        decoding.is_prefill = False
        decoding.last_token = decoding.token_ids[-1] = 71
        worker_seqs = pickle.loads(pickle.dumps([decoding, seq(0, 2, [3])]))
        self.assertEqual(worker_seqs[0].token_ids, [])
        ids, positions = r.prepare_prefill(worker_seqs)
        self.assertEqual(ids.tolist(), [71, 1, 1])
        self.assertEqual(positions.tolist(), [2, 0, 1])
        self.assertEqual(get_context().slot_mapping.tolist(), [2, 768, 769])

    def test_quantize_noncontiguous_value_zero_head_and_padding(self):
        r = runner()
        a = r.model
        r.kv_cache.zero_()
        r.kv_scales.zero_()
        data = self.rand(7, 2, 2, 128)
        data[1, 1, 0] = 0
        slots = torch.tensor([256, 257, 258, 0, 1, 2, -1], device="cuda", dtype=torch.int32)
        store_int8_kv(data[:, 0].contiguous(), data[:, 1], a.k_cache, a.v_cache, a.k_scale, a.v_scale, slots)
        pages = torch.tensor([[1, 3], [0, 3]], device="cuda", dtype=torch.int32)
        restored = unpack_int8_pages(a.k_cache, a.v_cache, a.k_scale, a.v_scale, pages)
        for i, (pool, scale, out) in enumerate(zip(r.kv_cache[:, 0], r.kv_scales[:, 0], restored)):
            codes, scales = quantize_kv(data[:6, i])
            self.assertTrue(torch.equal(pool.flatten(0, 1)[slots[:6]], codes))
            self.assertTrue(torch.equal(scale.flatten(0, 1)[slots[:6]], scales))
            self.assertTrue(torch.equal(out[:, :3].flatten(0, 1), dequantize_kv(codes, scales, out.dtype)))
            self.assertEqual(pool[-1].count_nonzero(), 0)
            self.assertEqual(scale[-1].count_nonzero(), 0)

    def test_mixed_prefill_reads_shared_page_written_in_this_step(self):
        r = runner()
        # 第一条是 Decode，第二条写入整页，第三条在同一轮读取第二条的共享前缀。
        seqs = [seq(1, 1, [4]), seq(0, 256, [2]), seq(256, 3, [2, 0, 3])]
        r.prepare_prefill(seqs)
        ctx = get_context()
        self.assertEqual(ctx.int8_pages.tolist(), [[4, 2], [2, 256], [0, 3]])
        self.assertEqual(ctx.block_tables.tolist(), [[0, -1], [1, -1], [1, 2]])
        r.kv_cache.zero_()
        r.kv_scales.fill_(1)
        q, k, v = self.rand(260, 4, 128), self.rand(260, 2, 128), self.rand(260, 2, 128)
        out = r.model(q, k, v)
        for i, s in enumerate(seqs):
            start = sum(x.num_scheduled_tokens for x in seqs[:i])
            table = torch.tensor(s.block_table, device="cuda", dtype=torch.int32)
            keys, values = [read_kv_cache(c, sc, table, len(s)).repeat_interleave(2, 1).float()
                            for c, sc in zip(r.kv_cache[:, 0], r.kv_scales[:, 0])]
            for j in {0, s.num_scheduled_tokens - 1}:
                n = s.num_cached_tokens + j + 1
                scores = (q[start+j].float() * keys[:n]).sum(-1) * r.model.scale
                ref = (scores.softmax(0).unsqueeze(-1) * values[:n]).sum(0)
                torch.testing.assert_close(out[start+j].float(), ref, atol=0.02, rtol=0.01)

    def test_decode_prepares_once_and_attends_to_current_token(self):
        r = runner()
        seqs = [seq(0, 1, [1]), seq(0, 1, [3])]
        plan = StepPlan(tuple(StepItem(s.seq_id, 0, 1, True, True) for s in seqs))
        q, k, v = self.rand(2, 4, 128), self.rand(2, 2, 128), self.rand(2, 2, 128)

        def run_layer(*args):
            for _ in range(2):
                out = r.model(q, k, v)
                expected = dequantize_kv(*quantize_kv(v), dtype=v.dtype).repeat_interleave(2, dim=1)
                self.assertTrue(torch.equal(out[:, 0], expected))
            return None

        r.rank = 1  # 隔离采样，只验证真实的 Decode 前向入口
        with patch.object(r, "run_model", side_effect=run_layer), patch.object(
            r.int8_batch, "prepare", wraps=r.int8_batch.prepare
        ) as prepare:
            r.run(seqs, plan)
            prepare.assert_called_once_with([s.seq_id for s in seqs], [1, 1])


if __name__ == "__main__":
    unittest.main()
