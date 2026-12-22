"""验证空闲块分配、前缀复用和写时复制时的块表与引用计数。"""

import pickle
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class FreeBlockQueueTest(unittest.TestCase):
    def setUp(self):
        self.pool = BlockManager(num_blocks=4, block_size=Sequence.block_size)
        self.prefix = [7] * Sequence.block_size
        self.a = Sequence(self.prefix)
        self.pool.allocate(self.a, [])
        self.a.num_scheduled_tokens = len(self.a)
        self.pool.hash_blocks(self.a)

    def test_reactivate_middle_block_preserves_fifo_order(self):
        pool = self.pool
        other = Sequence([8])
        pool.allocate(other, [])
        pool.deallocate(self.a)
        pool.deallocate(other)
        self.assertEqual(list(pool.free_block_ids), [2, 3, 0, 1])

        # 查询只读。正式分配时取出命中的 0，再从队首取 2 给末块。
        b = Sequence(self.prefix + [9])
        cached = pool.can_allocate(b)
        self.assertEqual(cached, [0])
        self.assertEqual(list(pool.free_block_ids), [2, 3, 0, 1])
        assert isinstance(cached, list)
        with patch.object(pool, "compute_hash", wraps=pool.compute_hash) as compute_hash:
            pool.allocate(b, cached)
            compute_hash.assert_not_called()
        self.assertEqual(b.block_table, [0, 2])
        self.assertEqual(list(pool.free_block_ids), [3, 1])
        pool.deallocate(b)
        self.assertEqual(list(pool.free_block_ids), [3, 1, 2, 0])

    def test_only_last_user_returns_shared_block_to_queue(self):
        pool = self.pool
        b = Sequence(self.prefix + [9])
        cached = pool.can_allocate(b)
        assert isinstance(cached, list)
        pool.allocate(b, cached)
        self.assertEqual(pool.blocks[0].ref_count, 2)

        pool.deallocate(self.a)
        self.assertEqual(pool.blocks[0].ref_count, 1)
        self.assertEqual(list(pool.free_block_ids), [2, 3])

        pool.deallocate(b)
        self.assertEqual(pool.blocks[0].ref_count, 0)
        self.assertEqual(list(pool.free_block_ids), [2, 3, 1, 0])
        self.assertFalse(pool.used_block_ids)


class CopyOnWriteTest(unittest.TestCase):

    def _fork_pair(self, cached_tokens: int, num_blocks: int):
        pool = BlockManager(num_blocks=num_blocks, block_size=Sequence.block_size)
        # 创建两个拥有相同前缀的请求
        parent = Sequence([7] * cached_tokens)
        child = Sequence([7] * cached_tokens)
        # 为父请求分配物理块
        pool.allocate(parent, [])
        # 模拟父请求已经完成 Prefill
        parent.num_cached_tokens = cached_tokens
        # 共享父请求的 KV Cache
        pool.fork(parent, child)
        return pool, parent, child

    def test_fork(self):
        pool, parent, child = self._fork_pair(cached_tokens=200, num_blocks=4)
        # 验证块表内容是否相同
        self.assertEqual(parent.block_table, child.block_table)
        # 验证两个块表是否为独立对象
        self.assertIsNot(parent.block_table, child.block_table)
        # 验证缓存数量
        self.assertEqual(child.num_cached_tokens, 200)
        # 验证引用计数
        self.assertEqual(pool.blocks[0].ref_count, 2)

    def test_only_parent_samples_multiple_tokens_at_first_step(self):
        params = SamplingParams(n=3)
        parent = Sequence([7] * 200, params)
        pool = BlockManager(num_blocks=3, block_size=Sequence.block_size)
        pool.allocate(parent, [])
        parent.num_cached_tokens = 200
        self.assertEqual(parent.num_samples, 3)
        self.assertEqual(pickle.loads(pickle.dumps(parent)).num_samples, 3)

        # 即使父子共用同一个 SamplingParams，每个子请求也只采样一次。
        children = [Sequence(parent.prompt_token_ids, params) for _ in range(parent.n - 1)]
        for child in children:
            pool.fork(parent, child)
            self.assertEqual(child.n, 1)
            self.assertEqual(child.num_samples, 1)
        self.assertEqual(pool.blocks[0].ref_count, 3)
        self.assertEqual(parent.n, 3)
        self.assertEqual(params.n, 3)

        parent.append_token(42)
        parent.is_prefill = False
        self.assertEqual(parent.num_samples, 1)
        self.assertEqual(pickle.loads(pickle.dumps(parent)).num_samples, 1)
        # 模拟抢占后重新计算已有的输出，不能再创建新分支。
        pool.deallocate(parent)
        parent.is_prefill = True
        self.assertEqual(parent.num_samples, 1)

    def test_sample_count_must_be_a_positive_integer(self):
        self.assertEqual(Sequence([7]).num_samples, 1)
        for invalid in (0, -1, 1.5, True):
            with self.subTest(n=invalid), self.assertRaises(ValueError):
                SamplingParams(n=invalid)

    def test_copy_on_write(self):
        pool, parent, child = self._fork_pair(cached_tokens=200, num_blocks=4)

        # 模拟子请求生成一个新 token
        child.append_token(42)

        # 验证是否需要写时复制
        self.assertTrue(pool.needs_cow(child))

        # 执行写时复制的块分配
        copy_task = pool.may_append(child)

        # 父请求保留原块，子请求独占新块
        self.assertEqual(parent.block_table, [0])
        self.assertEqual(child.block_table, [1])
        self.assertEqual(pool.blocks[0].ref_count, 1)
        self.assertEqual(pool.blocks[1].ref_count, 1)

        # 只复制已有的 200 个 token 的 KV，新生成的 token 还没有写入
        self.assertEqual(copy_task, (0, 1, 200))

    def test_full_block(self):
        # 共享块已满，新 token 写入下一块，原块仍由父子请求共享。
        pool, parent, child = self._fork_pair(Sequence.block_size, num_blocks=2)
        child.append_token(42)
        self.assertFalse(pool.needs_cow(child))
        self.assertTrue(pool.can_append(child))
        self.assertIsNone(pool.may_append(child))

        self.assertEqual(parent.block_table, [0])
        self.assertEqual(child.block_table, [0, 1])
        self.assertEqual(pool.blocks[0].ref_count, 2)
        self.assertEqual(pool.blocks[1].ref_count, 1)

    def test_cow_without_free_blocks(self):
        pool, parent, child = self._fork_pair(cached_tokens=200, num_blocks=1)
        child.append_token(42)
        self.assertFalse(pool.free_block_ids)
        self.assertTrue(pool.needs_cow(child))
        self.assertFalse(pool.can_append(child))
        self.assertEqual(child.block_table, [0])
        self.assertEqual(pool.blocks[0].ref_count, 2)

        # 父请求释放引用后，空闲块仍为 0，但子请求已能独占尾块并原地写入。
        pool.deallocate(parent)
        self.assertFalse(pool.free_block_ids)
        self.assertEqual(pool.blocks[0].ref_count, 1)
        self.assertFalse(pool.needs_cow(child))
        self.assertTrue(pool.can_append(child))
        self.assertIsNone(pool.may_append(child))
        self.assertEqual(child.block_table, [0])

    def test_release_after_copy_in_either_order(self):
        for parent_first in (True, False):
            with self.subTest(parent_first=parent_first):
                # 分离尾块后，两个请求仍共享第一个完整块。
                pool, parent, child = self._fork_pair(Sequence.block_size + 200, num_blocks=3)
                child.append_token(42)
                self.assertTrue(pool.can_append(child))
                self.assertEqual(pool.may_append(child), (1, 2, 200))
                self.assertEqual(parent.block_table, [0, 1])
                self.assertEqual(child.block_table, [0, 2])

                first, second = (parent, child) if parent_first else (child, parent)
                private_id = first.block_table[-1]
                pool.deallocate(first)
                self.assertEqual(set(pool.free_block_ids), {private_id})
                self.assertEqual(pool.blocks[0].ref_count, 1)
                self.assertEqual(pool.used_block_ids, set(second.block_table))

                pool.deallocate(second)
                self.assertEqual(set(pool.free_block_ids), {0, 1, 2})
                self.assertFalse(pool.used_block_ids)
                self.assertTrue(all(block.ref_count == 0 for block in pool.blocks))


if __name__ == "__main__":
    unittest.main()
