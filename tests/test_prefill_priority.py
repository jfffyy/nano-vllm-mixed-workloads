"""对比两种调度策略的输出轮次、分块和采样计划。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def make_scheduler(
    budget: int = 512, max_seqs: int = 8, blocks: int = 16, *, enable_kv_reservation: bool = False,
) -> Scheduler:
    with patch.object(Config, "__post_init__", return_value=None):
        config = Config(model="", max_num_seqs=max_seqs, max_num_batched_tokens=budget,
                        num_kvcache_blocks=blocks, enable_kv_reservation=enable_kv_reservation)
    return Scheduler(config)


def replay(budget: int, *, add_b: bool = True, a_outputs: int = 8, b_outputs: int = 8,
           decode_first: bool = False, max_seqs: int = 8, blocks: int = 16):
    """从 A 的首个输出之后开始记录，到 A 产生第二个输出为止。"""
    scheduler = make_scheduler(budget, max_seqs, blocks)
    a = Sequence(list(range(64)), SamplingParams(temperature=0, max_tokens=a_outputs, ignore_eos=True))
    b = Sequence(list(range(2048, 4096)), SamplingParams(temperature=0, max_tokens=b_outputs, ignore_eos=True))
    names = {a.seq_id: "A", b.seq_id: "B"}

    def step():
        seqs, plan = scheduler.schedule(decode_first=decode_first)
        # 保留真实的调度、KV 分配和后处理，仅用固定值替代 GPU 输出。
        tokens = [42 if item.needs_sample else None for item in plan.items]
        scheduler.postprocess(seqs, tokens, plan)
        return [(names[item.seq_id], "decode" if item.is_decode else "prefill", item.count)
                for item in plan.items]

    scheduler.add(a)
    # 小预算下 A 自己也要分块。等它输出第一个 token 才加入 B。
    for _ in range(a.num_prompt_tokens):
        step()
        if a.num_completion_tokens:
            break
    assert a.num_completion_tokens == 1
    if add_b:
        scheduler.add(b)

    trace = []
    # 最多等 B 的所有输入分块和后续输出，再留一轮给 A。
    max_steps = (b.num_prompt_tokens + budget - 1) // budget + b_outputs
    for _ in range(max_steps):
        trace.append(step())
        if a.num_completion_tokens == 2:
            return trace
    raise AssertionError(f"A 未产生第二个 token，调度记录为 {trace}")


class SchedulingErrorTest(unittest.TestCase):
    def test_empty_queue(self):
        scheduler = make_scheduler()
        for mode in (False, True):
            with self.subTest(decode_first=mode):
                with self.assertRaisesRegex(RuntimeError, "调度队列为空"):
                    scheduler.schedule(decode_first=mode)

    def test_invalid_budget_keeps_request_intact(self):
        for budget, max_seqs in ((0, 1), (1, 0), (-1, 1)):
            with self.subTest(budget=budget, max_seqs=max_seqs):
                scheduler = make_scheduler(budget=budget, max_seqs=max_seqs)
                seq = Sequence([1])
                scheduler.add(seq)
                with self.assertRaisesRegex(ValueError, "必须大于 0"):
                    scheduler.schedule(decode_first=True)
                self.assertEqual(list(scheduler.waiting), [seq])
                self.assertFalse(seq.block_table)

    def test_prompt_larger_than_entire_cache(self):
        for mode in (False, True):
            with self.subTest(decode_first=mode):
                scheduler = make_scheduler(blocks=2)
                seq = Sequence([1] * 513)
                scheduler.add(seq)
                with self.assertRaisesRegex(RuntimeError, f"请求 {seq.seq_id} .*3 个 KV 块.*2 个"):
                    scheduler.schedule(decode_first=mode)
                self.assertEqual(list(scheduler.waiting), [seq])
                self.assertEqual(len(scheduler.block_manager.free_block_ids), 2)

    def test_insufficient_free_blocks_is_not_an_oversized_request(self):
        # 暂时没有可分配的块，但该请求本身可以装入缓存池。
        scheduler = make_scheduler(blocks=2)
        held = Sequence([1] * 64)
        scheduler.block_manager.allocate(held, [])
        scheduler.add(Sequence([2] * 300))
        with self.assertRaisesRegex(RuntimeError, "可用 KV 块 1/2"):
            scheduler.schedule(decode_first=True)
        scheduler.block_manager.deallocate(held)
        _, plan = scheduler.schedule(decode_first=True)
        self.assertEqual(plan.prefill_tokens, 300)


class PrefillPriorityTest(unittest.TestCase):
    def test_default_does_not_skip_blocked_head(self):
        scheduler = make_scheduler(blocks=2)
        a = Sequence([1] * 64)
        scheduler.add(a)
        seqs, plan = scheduler.schedule()
        scheduler.postprocess(seqs, [42], plan)

        b, c = Sequence([2] * 300), Sequence([3] * 64)
        scheduler.add(b)
        scheduler.add(c)
        seqs, _ = scheduler.schedule()
        self.assertEqual(seqs, [a])
        self.assertEqual(list(scheduler.waiting), [b, c])
        self.assertEqual(b.num_skipped, 0)

    def test_default_keeps_second_long_prompt_waiting(self):
        scheduler = make_scheduler()
        e, f = Sequence([5] * 300), Sequence([6] * 800)
        scheduler.add(e)
        scheduler.add(f)
        seqs, plan = scheduler.schedule()
        self.assertEqual(seqs, [e])
        self.assertEqual(plan.prefill_tokens, 300)
        self.assertEqual(list(scheduler.waiting), [f])
        self.assertFalse(f.block_table)

    def test_a_alone(self):
        self.assertEqual(replay(512, add_b=False), [[("A", "decode", 1)]])

    def test_b_fits_in_one_step(self):
        self.assertEqual(replay(2048), [
            [("B", "prefill", 2048)],
            [("A", "decode", 1), ("B", "decode", 1)],
        ])

    def test_b_takes_four_chunks(self):
        self.assertEqual(replay(512), [
            *[[("B", "prefill", 512)] for _ in range(4)],
            [("A", "decode", 1), ("B", "decode", 1)],
        ])

    def test_readme_example(self):
        # B 只需一个输出，最后一块 Prefill 完成后便退出。
        self.assertEqual(replay(512, a_outputs=2, b_outputs=1), [
            *[[("B", "prefill", 512)] for _ in range(4)],
            [("A", "decode", 1)],
        ])


class PendingPrefixTest(unittest.TestCase):
    def test_waiter_leaves_blocks_and_budget_for_independent_request(self):
        for decode_first in (False, True):
            with self.subTest(decode_first=decode_first):
                scheduler = make_scheduler(budget=1024, blocks=4)
                pool = scheduler.block_manager
                params = SamplingParams(max_tokens=1, ignore_eos=True)
                a, b, c = [Sequence([prefix] * 256 + [tail], params)
                           for prefix, tail in ((1, 7), (1, 8), (2, 9))]
                for seq in (a, b, c):
                    scheduler.add(seq)

                with patch.object(pool, "compute_hash", wraps=pool.compute_hash) as compute:
                    seqs, plan = scheduler.schedule(decode_first=decode_first)
                    self.assertEqual(seqs, [a, c])
                    self.assertEqual(plan.prefill_tokens, 514)
                    self.assertEqual(list(scheduler.waiting), [b])
                    self.assertFalse(b.block_table)
                    self.assertEqual((b.num_skipped, b.num_scheduled_tokens), (0, 0))
                    self.assertFalse(pool.hash_to_block_id)

                    scheduler.postprocess(seqs, [42, 43], plan)
                    seqs, plan = scheduler.schedule(decode_first=decode_first)
                    self.assertEqual(seqs, [b])
                    self.assertEqual((plan.items[0].start, plan.prefill_tokens), (256, 1))
                    scheduler.postprocess(seqs, [44], plan)
                    # 每条请求只有一个完整块，等待重试与正式发布均无需重复算哈希。
                    self.assertEqual(compute.call_count, 3)
                self.assertTrue(scheduler.is_finished())
                self.assertEqual(len(pool.free_block_ids), 4)

    def test_eight_requests_share_seven_blocks_after_first_prefill(self):
        scheduler = make_scheduler(budget=16384, blocks=32)
        pool = scheduler.block_manager
        params = SamplingParams(max_tokens=2, ignore_eos=True)
        requests = [Sequence([1] * 1792 + [10 + i] * 256, params) for i in range(8)]
        for seq in requests:
            scheduler.add(seq)
        seqs, plan = scheduler.schedule()
        self.assertEqual(seqs, requests[:1])
        self.assertEqual(plan.prefill_tokens, 2048)
        self.assertEqual(list(scheduler.waiting), requests[1:])
        scheduler.postprocess(seqs, [42], plan)

        seqs, plan = scheduler.schedule()
        self.assertEqual(seqs, requests[1:])
        self.assertEqual(plan.prefill_tokens, 7 * 256)
        common = requests[0].block_table[:7]
        self.assertTrue(all(seq.block_table[:7] == common for seq in seqs))
        self.assertEqual(len(pool.used_block_ids), 15)
        self.assertTrue(all(pool.blocks[i].ref_count == 8 for i in common))
        self.assertTrue(all(pool.blocks[s.block_table[-1]].ref_count == 1 for s in requests))
        scheduler.postprocess(seqs, [42] * 7, plan)
        seqs, plan = scheduler.schedule()
        scheduler.postprocess(seqs, [43] * 8, plan)
        self.assertTrue(scheduler.is_finished())
        self.assertEqual(len(pool.free_block_ids), 32)
        self.assertTrue(all(block.ref_count == 0 for block in pool.blocks))

    def test_wait_on_first_missing_block_after_partial_prefill(self):
        scheduler = make_scheduler(budget=300)
        params = SamplingParams(max_tokens=1, ignore_eos=True)
        a, b = [Sequence([1] * 512 + [tail], params) for tail in (2, 3)]
        scheduler.add(a)
        scheduler.add(b)
        seqs, plan = scheduler.schedule(decode_first=True)
        scheduler.postprocess(seqs, [None], plan)
        self.assertEqual(len(scheduler.block_manager.hash_to_block_id), 1)

        # A 的第二块在本轮才写满。B 先命中第一块，在第二块处等待。
        seqs, plan = scheduler.schedule(decode_first=True)
        self.assertEqual(seqs, [a])
        self.assertFalse(b.block_table)
        scheduler.postprocess(seqs, [42], plan)
        seqs, plan = scheduler.schedule(decode_first=True)
        self.assertEqual(seqs, [b])
        self.assertEqual((plan.items[0].start, plan.prefill_tokens), (512, 1))
        scheduler.postprocess(seqs, [43], plan)
        self.assertTrue(scheduler.is_finished())

    def test_hash_collision_does_not_delay_unrelated_request(self):
        scheduler = make_scheduler(budget=1024)
        a, b = [Sequence([token] * 257) for token in (1, 2)]
        scheduler.add(a)
        scheduler.add(b)
        with patch.object(scheduler.block_manager, "compute_hash", return_value=42):
            seqs, plan = scheduler.schedule()
        self.assertEqual(seqs, [a, b])
        self.assertEqual(plan.prefill_tokens, 514)


class KVReservationTest(unittest.TestCase):
    @staticmethod
    def step(scheduler):
        seqs, plan = scheduler.schedule(decode_first=True)
        tokens = [42 if item.needs_sample else None for item in plan.items]
        scheduler.postprocess(seqs, tokens, plan)
        return seqs, plan

    def test_decode_crosses_block_with_empty_waiting_queue(self):
        scheduler = make_scheduler(blocks=2, enable_kv_reservation=True)
        pool = scheduler.block_manager
        a = Sequence([1] * 255, SamplingParams(max_tokens=3, ignore_eos=True))
        scheduler.add(a)
        self.step(scheduler)
        self.assertFalse(scheduler.waiting)
        self.assertEqual(list(scheduler.running), [a])
        self.assertTrue(pool.need_reserve(a))

        # 没有新请求争用块，A 仍能写满第一块并在下一步分配第二块。
        with patch.object(pool, "need_reserve", wraps=pool.need_reserve) as reserve:
            for blocks in (1, 2):
                seqs, plan = scheduler.schedule(decode_first=True)
                self.assertEqual((plan.decode_tokens, plan.prefill_tokens), (1, 0))
                self.assertEqual(len(a.block_table), blocks)
                scheduler.postprocess(seqs, [42], plan)
            reserve.assert_not_called()
        self.assertTrue(scheduler.is_finished())
        self.assertEqual(len(pool.free_block_ids), 2)

    def test_reservation_avoids_preemption_when_capacity_is_tight(self):
        for blocks, enabled, admit_b, preemptions in (
            (3, False, True, 1),
            (3, True, False, 0),
            (4, True, True, 0),
        ):
            with self.subTest(blocks=blocks, enabled=enabled):
                scheduler = make_scheduler(blocks=blocks, enable_kv_reservation=enabled)
                params = SamplingParams(max_tokens=3, ignore_eos=True)
                a, b = Sequence([1] * 255, params), Sequence([2] * 257, params)
                scheduler.add(a)
                self.step(scheduler)
                scheduler.add(b)
                with patch.object(scheduler, "preempt", wraps=scheduler.preempt) as preempt:
                    seqs, _ = self.step(scheduler)
                    self.assertEqual(seqs, [a, b] if admit_b else [a])
                    self.assertEqual(len(b.block_table), 2 if admit_b else 0)
                    for _ in range(4):
                        if scheduler.is_finished():
                            break
                        self.step(scheduler)
                    self.assertEqual(preempt.call_count, preemptions)
                self.assertTrue(scheduler.is_finished())
                self.assertEqual((a.num_completion_tokens, b.num_completion_tokens), (3, 3))
                self.assertEqual(len(scheduler.block_manager.free_block_ids), blocks)

    def test_borrowing_requires_immediate_completion_and_enough_free_blocks(self):
        # A 占用一个 token 预算。B 只生成一次，能否借块还取决于未缓存的输入长度。
        for blocks, budget, warm, expected_prefill in (
            (3, 258, False, 257),  # 恰好读完
            (3, 257, False, 0),    # 差一个 token，不能借
            (3, 257, True, 1),     # 命中 256 个 token，只需读最后一个
            (2, 258, False, 0),    # 实际只剩一块，无法容纳 B
        ):
            with self.subTest(blocks=blocks, budget=budget, warm=warm):
                scheduler = make_scheduler(budget=budget, blocks=blocks, enable_kv_reservation=True)
                short = SamplingParams(max_tokens=1, ignore_eos=True)
                if warm:
                    scheduler.add(Sequence([2] * 256, short))
                    self.step(scheduler)
                a = Sequence([1] * 255, SamplingParams(max_tokens=3, ignore_eos=True))
                b = Sequence([2] * 257, short)
                scheduler.add(a)
                self.step(scheduler)
                scheduler.add(b)
                _, plan = self.step(scheduler)
                self.assertEqual(plan.prefill_tokens, expected_prefill)
                self.assertEqual(b.is_finished, bool(expected_prefill))
                self.assertFalse(b.block_table)
                self.assertEqual(len(scheduler.block_manager.free_block_ids), blocks - 1)
                # 不论 B 本轮完成还是继续等待，A 都应当能直接跨块。
                seqs, plan = self.step(scheduler)
                self.assertEqual(seqs, [a])
                self.assertEqual(plan.decode_tokens, 1)
                self.assertTrue(a.is_finished)
                if not b.is_finished:
                    self.step(scheduler)
                self.assertTrue(b.is_finished and scheduler.is_finished())
                self.assertEqual(len(scheduler.block_manager.free_block_ids), blocks)

    def test_only_reserve_for_decodes_that_will_cross_a_block(self):
        # A 下一步仍能写入原块，或写满当前块就结束。两种情况都无需推迟 B。
        for length, outputs in ((254, 3), (255, 2)):
            with self.subTest(length=length, outputs=outputs):
                scheduler = make_scheduler(blocks=3, enable_kv_reservation=True)
                a = Sequence([1] * length, SamplingParams(max_tokens=outputs, ignore_eos=True))
                b = Sequence([2] * 257, SamplingParams(max_tokens=3, ignore_eos=True))
                scheduler.add(a)
                self.step(scheduler)
                scheduler.add(b)
                seqs, _ = self.step(scheduler)
                self.assertEqual(seqs, [a, b])

    def test_each_crossing_decode_needs_its_own_block(self):
        scheduler = make_scheduler(blocks=4, enable_kv_reservation=True)
        params = SamplingParams(max_tokens=3, ignore_eos=True)
        a, b = Sequence([1] * 255, params), Sequence([2] * 255, params)
        scheduler.add(a)
        scheduler.add(b)
        self.step(scheduler)

        # A、B 都即将跨块，剩下两块都要预留。C 只需一块也得等。
        c = Sequence([3], params)
        scheduler.add(c)
        seqs, _ = self.step(scheduler)
        self.assertEqual(seqs, [a, b])
        seqs, plan = self.step(scheduler)
        self.assertEqual(seqs, [a, b])
        self.assertEqual(plan.decode_tokens, 2)
        self.assertTrue(a.is_finished and b.is_finished)
        seqs, _ = self.step(scheduler)
        self.assertEqual(seqs, [c])


class DecodePriorityTest(unittest.TestCase):
    def test_partial_prefill_keeps_progress_with_one_token_per_step(self):
        scheduler = make_scheduler(budget=1, blocks=2)
        a = Sequence([1], SamplingParams(max_tokens=12, ignore_eos=True))
        scheduler.add(a)
        seqs, plan = scheduler.schedule(decode_first=True)
        scheduler.postprocess(seqs, [42], plan)
        b = Sequence([2, 3], SamplingParams(max_tokens=1, ignore_eos=True))
        scheduler.add(b)

        # 两轮获得的 Prefill 位置分别处理 B 的第一个和第二个 token。
        for start in (0, 1):
            for _ in range(scheduler.max_skips):
                seqs, plan = scheduler.schedule(decode_first=True)
                self.assertEqual(seqs, [a])
                scheduler.postprocess(seqs, [42], plan)
            seqs, plan = scheduler.schedule(decode_first=True)
            self.assertEqual(seqs, [b])
            self.assertEqual(plan.items[0].start, start)
            self.assertEqual(b.num_skipped, 0)
            scheduler.postprocess(seqs, [42 if start == 1 else None], plan)
        self.assertTrue(b.is_finished)

    def test_prefill_gets_a_turn_when_decode_fills_the_batch(self):
        # 分别耗尽 token 预算和并发名额，覆盖只有一个位置和有多个位置的情况。
        for budget, max_seqs in ((1, 8), (512, 1), (2, 8), (512, 2)):
            with self.subTest(budget=budget, max_seqs=max_seqs):
                scheduler = make_scheduler(budget=budget, max_seqs=max_seqs)
                limit = min(budget, max_seqs)
                params = SamplingParams(max_tokens=8, ignore_eos=True)
                for i in range(limit):
                    scheduler.add(Sequence([i], params))
                seqs, plan = scheduler.schedule(decode_first=True)
                scheduler.postprocess(seqs, [42] * limit, plan)

                waiting = Sequence([99], SamplingParams(max_tokens=1, ignore_eos=True))
                scheduler.add(waiting)
                for i in range(scheduler.max_skips):
                    seqs, plan = scheduler.schedule(decode_first=True)
                    self.assertEqual(plan.decode_tokens, limit)
                    self.assertEqual(waiting.num_skipped, i + 1)
                    scheduler.postprocess(seqs, [42] * limit, plan)

                seqs, plan = scheduler.schedule(decode_first=True)
                self.assertEqual(seqs[-1], waiting)
                self.assertEqual((plan.decode_tokens, plan.prefill_tokens), (limit - 1, 1))
                self.assertEqual(waiting.num_skipped, 0)
                scheduler.postprocess(seqs, [42] * limit, plan)
                self.assertTrue(waiting.is_finished)
                self.assertEqual(len(scheduler.running), limit)

    def test_blocked_prefill_does_not_waste_the_only_decode_slot(self):
        scheduler = make_scheduler(max_seqs=1, blocks=2)
        a = Sequence([1], SamplingParams(max_tokens=6, ignore_eos=True))
        scheduler.add(a)
        seqs, plan = scheduler.schedule(decode_first=True)
        scheduler.postprocess(seqs, [42], plan)
        b = Sequence([2] * 300)
        scheduler.add(b)
        for _ in range(5):
            seqs, plan = scheduler.schedule(decode_first=True)
            self.assertEqual(seqs, [a])
            scheduler.postprocess(seqs, [42], plan)
        self.assertTrue(a.is_finished)
        seqs, plan = scheduler.schedule(decode_first=True)
        self.assertEqual(seqs, [b])
        self.assertEqual(b.num_skipped, 0)

    def test_aging_leaves_room_for_the_waiting_request(self):
        scheduler = make_scheduler(blocks=2)
        short = SamplingParams(max_tokens=2, ignore_eos=True)
        a = Sequence([1] * 64, short)
        scheduler.add(a)
        seqs, plan = scheduler.schedule(decode_first=True)
        scheduler.postprocess(seqs, [42], plan)

        # B 需要两块。每轮到达的短请求占一块，并在下一轮完成。
        b = Sequence([2] * 300, SamplingParams(max_tokens=1, ignore_eos=True))
        scheduler.add(b)
        for i in range(scheduler.max_skips + 1):
            incoming = Sequence([3 + i] * 64, short)
            scheduler.add(incoming)
            seqs, plan = scheduler.schedule(decode_first=True)
            self.assertNotIn(b, seqs)
            self.assertEqual(incoming in seqs, i < scheduler.max_skips)
            self.assertEqual(b.num_skipped, min(i + 1, scheduler.max_skips))
            scheduler.postprocess(seqs, [42] * len(seqs), plan)

        # 上一轮只做 Decode，最后一块已释放。B 应当先于后来的短请求执行。
        seqs, plan = scheduler.schedule(decode_first=True)
        self.assertEqual(seqs, [b])
        self.assertEqual(b.num_skipped, 0)
        scheduler.postprocess(seqs, [42], plan)
        self.assertTrue(b.is_finished)
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 2)

    def test_aging_allows_an_unfinished_chunk_to_release_kv(self):
        scheduler = make_scheduler(budget=64, blocks=2)
        a = Sequence([1] * 64, SamplingParams(max_tokens=2, ignore_eos=True))
        scheduler.add(a)
        seqs, plan = scheduler.schedule(decode_first=True)
        scheduler.postprocess(seqs, [42], plan)

        # C 已占一块但尚未完成 Prefill。此时若一直等待 B，两者都无法推进。
        params = SamplingParams(max_tokens=1, ignore_eos=True)
        b, c = Sequence([2] * 300, params), Sequence([3] * 200, params)
        scheduler.add(b)
        scheduler.add(c)
        for _ in range(10):
            if scheduler.is_finished():
                break
            seqs, plan = scheduler.schedule(decode_first=True)
            tokens = [42 if item.needs_sample else None for item in plan.items]
            scheduler.postprocess(seqs, tokens, plan)
        self.assertTrue(c.is_finished and b.is_finished)
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 2)

    def test_skipped_requests_keep_their_place(self):
        scheduler = make_scheduler(max_seqs=2, blocks=2)
        a = Sequence([1] * 64, SamplingParams(max_tokens=2, ignore_eos=True))
        scheduler.add(a)
        seqs, plan = scheduler.schedule(decode_first=True)
        scheduler.postprocess(seqs, [42], plan)
        a_blocks = a.block_table.copy()

        # A 占一块。B、C 各需要两块，D 能用剩下的一块，E 留到后续轮次。
        params = SamplingParams(max_tokens=1, ignore_eos=True)
        b, c = Sequence([2] * 300, params), Sequence([3] * 300, params)
        d, e = Sequence([4] * 64, params), Sequence([5] * 64, params)
        for seq in (b, c, d, e):
            scheduler.add(seq)

        seqs, plan = scheduler.schedule(decode_first=True)
        self.assertEqual(seqs, [a, d])
        self.assertEqual((plan.decode_tokens, plan.prefill_tokens), (1, 64))
        self.assertEqual(list(scheduler.waiting), [b, c, e])
        # B、C 确实因 KV 不足被跳过，E 只是没轮到。
        self.assertEqual([seq.num_skipped for seq in (b, c, e)], [1, 1, 0])
        self.assertEqual(a.block_table, a_blocks)
        self.assertTrue(set(a_blocks).isdisjoint(d.block_table))
        self.assertFalse(b.block_table or c.block_table)
        scheduler.postprocess(seqs, [42, 42], plan)

        # 释放 KV 后，被跳过的请求仍能按原顺序完成。
        for expected in (b, c, e):
            seqs, plan = scheduler.schedule(decode_first=True)
            self.assertEqual(seqs, [expected])
            self.assertEqual(expected.num_skipped, 0)
            scheduler.postprocess(seqs, [42], plan)
        self.assertTrue(scheduler.is_finished())
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 2)

    def test_second_prefill_uses_remaining_budget(self):
        scheduler = make_scheduler()
        # A～D 各产生首个 token，下一轮需要 4 个 Decode 位置。
        running = [Sequence([i] * 64) for i in range(1, 5)]
        for seq in running:
            scheduler.add(seq)
        seqs, plan = scheduler.schedule(decode_first=True)
        scheduler.postprocess(seqs, [42] * 4, plan)

        e, f = Sequence([5] * 300), Sequence([6] * 800)
        scheduler.add(e)
        scheduler.add(f)
        seqs, plan = scheduler.schedule(decode_first=True)
        self.assertEqual(seqs, running + [e, f])
        self.assertEqual((plan.decode_tokens, plan.prefill_tokens), (4, 508))
        self.assertEqual([item.count for item in plan.items], [1, 1, 1, 1, 300, 208])
        self.assertEqual([item.needs_sample for item in plan.items], [True] * 5 + [False])

        scheduler.postprocess(seqs, [42] * 5 + [None], plan)
        self.assertEqual(e.num_completion_tokens, 1)
        self.assertEqual(f.num_completion_tokens, 0)
        self.assertEqual(f.num_cached_tokens, 208)
        self.assertEqual(list(scheduler.waiting), [f])

        # E 进入 Decode，F 从第 208 个偏移量继续处理。
        _, plan = scheduler.schedule(decode_first=True)
        tail = plan.items[-1]
        self.assertEqual((tail.seq_id, tail.start, tail.count), (f.seq_id, 208, 507))

    def test_a_continues_while_b_starts(self):
        self.assertEqual(replay(512, decode_first=True), [
            [("A", "decode", 1), ("B", "prefill", 511)],
        ])

    def test_a_continues_when_b_cannot_run(self):
        # 分别用满 token 预算、并发名额、KV 缓存块。
        for budget, max_seqs, blocks in ((1, 8, 16), (512, 1, 16), (512, 8, 1)):
            with self.subTest(budget=budget, max_seqs=max_seqs, blocks=blocks):
                trace = replay(budget, decode_first=True, max_seqs=max_seqs, blocks=blocks)
                self.assertEqual(trace, [[("A", "decode", 1)]])


if __name__ == "__main__":
    unittest.main()
