"""验证空闲块的分配顺序和前缀复用时的引用计数。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence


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


if __name__ == "__main__":
    unittest.main()
