"""同一次前向的公共前缀只写一次，失败时所有依赖请求一起撤销。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.config import Config
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import get_context, reset_context


def make_scheduler(budget=16384, blocks=128, mode="in_batch"):
    with patch.object(Config, "__post_init__", return_value=None):
        config = Config(model="", prefix_sharing=mode, max_num_seqs=8,
                        max_num_batched_tokens=budget, num_kvcache_blocks=blocks)
    return Scheduler(config)


def request(tokens, outputs=1):
    return Sequence(tokens, SamplingParams(max_tokens=outputs, ignore_eos=True))


class InBatchPrefixTest(unittest.TestCase):
    def test_owner_and_reader_share_one_forward_and_disjoint_write_slots(self):
        scheduler = make_scheduler(blocks=3)
        a = request([1] * 256 + [2, 3])
        b = request([1] * 256 + [4, 5, 6], outputs=2)
        scheduler.add(a)
        scheduler.add(b)
        seqs, plan = scheduler.schedule()
        self.assertEqual(seqs, [a, b])
        self.assertEqual(plan.get_sample_indices(), ([0, 1], [257, 260]))
        self.assertEqual((a.block_table, b.block_table), ([0, 1], [0, 2]))
        pool = scheduler.block_manager
        self.assertFalse(pool.hash_to_block_id)
        self.assertEqual(pool.blocks[0].ref_count, 2)

        # 保留真实的序列拼接和槽位映射，只将张量创建和拷贝留在 CPU。
        runner = ModelRunner.__new__(ModelRunner)
        runner.block_size = 256
        self.addCleanup(reset_context)
        tensor = torch.tensor
        with patch.object(torch, "tensor", side_effect=lambda data, dtype, **kw: tensor(data, dtype=dtype)), \
                patch.object(torch.Tensor, "cuda", lambda t, **kw: t):
            ids, positions = runner.prepare_prefill(seqs, plan.get_sample_indices()[1])
        ctx = get_context()
        assert ctx.cu_seqlens_q is not None and ctx.cu_seqlens_k is not None
        assert ctx.slot_mapping is not None and ctx.block_tables is not None
        self.assertEqual(ids.tolist(), a.token_ids + [4, 5, 6])
        self.assertEqual(positions.tolist(), list(range(258)) + [256, 257, 258])
        self.assertEqual(ctx.cu_seqlens_q.tolist(), [0, 258, 261])
        self.assertEqual(ctx.cu_seqlens_k.tolist(), [0, 258, 517])
        self.assertEqual(ctx.slot_mapping.tolist(), list(range(258)) + [512, 513, 514])
        self.assertEqual(ctx.block_tables.tolist(), [[0, 1], [0, 2]])

        scheduler.postprocess(seqs, [42, 43], plan)
        self.assertEqual(pool.blocks[0].ref_count, 1)
        self.assertEqual(pool.hash_to_block_id[a.block_hashes[0]], 0)
        seqs, plan = scheduler.schedule()
        scheduler.postprocess(seqs, [44], plan)
        self.assertTrue(scheduler.is_finished())
        self.assertEqual(len(pool.free_block_ids), 3)

    def test_eight_requests_fit_exactly_fifteen_blocks(self):
        for mixed in (False, True):
            with self.subTest(decode_first=mixed):
                scheduler = make_scheduler(blocks=15)
                pool = scheduler.block_manager
                requests = [request([1] * 1792 + [i + 2] * 256) for i in range(8)]
                for seq in requests:
                    scheduler.add(seq)
                seqs, plan = scheduler.schedule(decode_first=mixed)
                self.assertEqual(seqs, requests)
                self.assertEqual(plan.prefill_tokens, 3840)
                self.assertEqual([x.start for x in plan.items], [0] + [1792] * 7)
                self.assertEqual([b.ref_count for b in pool.blocks], [8] * 7 + [1] * 8)
                self.assertFalse(pool.hash_to_block_id)
                scheduler.postprocess(seqs, [42] * 8, plan)
                self.assertEqual(len(pool.hash_to_block_id), 15)
                self.assertEqual(len(pool.free_block_ids), 15)
                self.assertTrue(scheduler.is_finished())

    def test_reader_can_supply_another_full_block(self):
        scheduler = make_scheduler()
        prefix = [1] * 256
        longer = prefix + [2] * 256
        for prompt in (prefix + [3], longer + [4], longer + [5], [9] + longer[1:] + [6]):
            scheduler.add(request(prompt))
        seqs, plan = scheduler.schedule()
        self.assertEqual([item.count for item in plan.items], [257, 257, 1, 513])
        a, b, c, d = seqs
        self.assertEqual(a.block_table[0], b.block_table[0])
        self.assertEqual(b.block_table[:2], c.block_table[:2])
        self.assertTrue(set(d.block_table).isdisjoint(b.block_table))
        h0 = scheduler.block_manager.compute_hash(prefix)
        self.assertEqual(b.block_hashes[1], scheduler.block_manager.compute_hash([2] * 256, h0))
        scheduler.postprocess(seqs, [42] * 4, plan)

    def test_partial_block_becomes_reusable_only_when_filled(self):
        scheduler = make_scheduler(budget=300)
        for suffix in (2, 3):
            scheduler.add(request([1] * 512 + [suffix]))
        seqs, plan = scheduler.schedule(decode_first=True)
        scheduler.postprocess(seqs, [None], plan)
        self.assertEqual(len(scheduler.block_manager.hash_to_block_id), 1)
        seqs, plan = scheduler.schedule(decode_first=True)
        self.assertEqual([(x.start, x.count) for x in plan.items], [(300, 213), (512, 1)])
        self.assertEqual(seqs[0].block_table[:2], seqs[1].block_table[:2])
        scheduler.postprocess(seqs, [42, 42], plan)
        self.assertTrue(scheduler.is_finished())

    def test_mixed_decode_and_partial_reader_continue_from_correct_offset(self):
        scheduler = make_scheduler(budget=300, blocks=4)
        active = request([7], outputs=3)
        scheduler.add(active)
        seqs, plan = scheduler.schedule(decode_first=True)
        scheduler.postprocess(seqs, [42], plan)
        a = request([1] * 257)
        b = request([1] * 256 + [2] * 128)
        scheduler.add(a)
        scheduler.add(b)

        seqs, plan = scheduler.schedule(decode_first=True)
        self.assertEqual(seqs, [active, a, b])
        self.assertEqual((plan.decode_tokens, plan.prefill_tokens), (1, 299))
        self.assertEqual(plan.get_sample_indices(), ([0, 1], [0, 257]))
        self.assertEqual((plan.items[2].start, plan.items[2].count), (256, 42))
        scheduler.postprocess(seqs, [43, 44, None], plan)
        self.assertTrue(a.is_finished)
        self.assertEqual(b.num_cached_tokens, 298)
        self.assertEqual(scheduler.block_manager.blocks[b.block_table[0]].ref_count, 1)

        seqs, plan = scheduler.schedule(decode_first=True)
        self.assertEqual(seqs, [active, b])
        self.assertEqual((plan.items[1].start, plan.items[1].count), (298, 86))
        scheduler.postprocess(seqs, [45, 46], plan)
        self.assertTrue(scheduler.is_finished())
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 4)

    def test_off_keeps_previously_computed_prefixes_available(self):
        scheduler = make_scheduler(mode="off")
        for suffix in (2, 3):
            scheduler.add(request([1] * 256 + [suffix]))
        seqs, plan = scheduler.schedule()
        self.assertEqual(plan.prefill_tokens, 514)
        scheduler.postprocess(seqs, [42, 42], plan)
        scheduler.add(request([1] * 256 + [4]))
        seqs, plan = scheduler.schedule()
        self.assertEqual(plan.prefill_tokens, 1)
        scheduler.postprocess(seqs, [42], plan)
        self.assertTrue(scheduler.is_finished())

    def test_different_tokens_do_not_share_on_hash_collision(self):
        scheduler = make_scheduler()
        for token in (1, 2):
            scheduler.add(request([token] * 257))
        with patch.object(scheduler.block_manager, "compute_hash", return_value=7):
            seqs, plan = scheduler.schedule()
        self.assertEqual(plan.prefill_tokens, 514)
        self.assertTrue(set(seqs[0].block_table).isdisjoint(seqs[1].block_table))

    def test_failed_mixed_step_releases_unpublished_blocks_before_retry(self):
        engine = LLMEngine.__new__(LLMEngine)
        engine.scheduler = scheduler = make_scheduler(budget=300, blocks=5)
        engine.decode_first = True
        engine.model_runner = Mock()
        active = request([10], outputs=3)
        scheduler.add(active)
        seqs, plan = scheduler.schedule()
        scheduler.postprocess(seqs, [11], plan)
        a, b = request([1] * 257), request([1] * 256 + [2] * 128)
        scheduler.add(a)
        scheduler.add(b)
        engine.model_runner.call.side_effect = RuntimeError("前向失败")
        with self.assertRaisesRegex(RuntimeError, "前向失败"):
            engine.step()
        pool = scheduler.block_manager
        self.assertEqual(list(scheduler.waiting), [active, a, b])
        self.assertFalse(scheduler.running or pool.hash_to_block_id or pool.used_block_ids)
        self.assertEqual(len(pool.free_block_ids), 5)
        self.assertTrue(all(block.ref_count == 0 for block in pool.blocks))
        self.assertTrue(all(not s.num_scheduled_tokens and not s.block_table for s in scheduler.waiting))
        self.assertEqual(active.completion_token_ids, [11])
        for _ in range(4):
            if scheduler.is_finished():
                break
            seqs, plan = scheduler.schedule(decode_first=True)
            scheduler.postprocess(seqs, [42 if x.needs_sample else None for x in plan.items], plan)
        self.assertTrue(scheduler.is_finished())
        self.assertEqual(active.completion_token_ids, [11, 42, 42])


if __name__ == "__main__":
    unittest.main()
