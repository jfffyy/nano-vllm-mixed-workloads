"""验证 Split-KV 任务表、反向索引和增量更新，无需模型权重。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.engine.split_task_manager import SplitInfo, SplitTaskManager


class SplitTaskManagerTest(unittest.TestCase):
    def setUp(self):
        self.manager = SplitTaskManager()

    def test_interleaved_add_and_swap_delete(self):
        m = self.manager
        for seq_id in (0, 1, 2, 3, 0):
            m.add_split(seq_id)
        self.assertEqual(m.positions, {0: [0, 4], 1: [1], 2: [2], 3: [3]})
        self.assertEqual(m.tasks[4], SplitInfo(0, 1))
        m.mark_synced()

        # 删除 B0 后，末尾 A1 从下标 4 移到 1。
        m.remove_seq(1)
        self.assertEqual(m.positions, {0: [0, 1], 2: [2], 3: [3]})
        self.assertEqual(m.tasks[1], SplitInfo(0, 1))
        self.assertEqual(m.get_updates(), (4, [(1, 0, 1)]))

    def test_cross_split_boundary_and_change_split_size(self):
        m = self.manager
        m.update_seq(42, 256, 256)
        self.assertEqual(m.get_updates(), (1, [(0, 42, 0)]))
        m.mark_synced()
        m.update_seq(42, 257, 256)
        self.assertEqual(m.get_updates(), (2, [(1, 42, 1)]))
        m.mark_synced()
        m.update_seq(42, 258, 256)
        self.assertEqual(m.get_updates(), (2, []))
        m.update_seq(42, 258, 128)
        self.assertEqual(m.get_updates(), (3, [(2, 42, 2)]))

    def test_tail_deletion_discards_pending_write(self):
        m = self.manager
        m.add_split(7)
        m.mark_synced()
        m.add_split(7)
        m.update_seq(7, 1, 256)
        self.assertEqual(m.get_updates(), (1, []))
        m.remove_seq(7)
        m.remove_seq(7)
        self.assertEqual(m.get_updates(), (0, []))
        self.assertEqual(m.positions, {})

    def test_repeated_writes_keep_only_final_value_until_synced(self):
        m = self.manager
        for seq_id in range(4):
            m.add_split(seq_id)
        m.mark_synced()
        m.remove_seq(1)  # 下标 1 先换成请求 3
        m.remove_seq(3)  # 同一位置再换成请求 2
        for _ in range(2):
            self.assertEqual(m.get_updates(), (2, [(1, 2, 0)]))
        m.mark_synced()
        self.assertEqual(m.get_updates(), (2, []))

    def test_shrink_can_move_another_split_of_the_same_request(self):
        m = self.manager
        for seq_id in (1, 2, 2):
            m.add_split(seq_id)
        m.remove_seq(1)
        self.assertEqual(m.positions[2], [1, 0])
        m.mark_synced()
        m.update_seq(2, 256, 256)
        self.assertEqual(m.positions[2], [0])
        self.assertEqual(m.get_updates(), (1, [(0, 2, 0)]))

    def test_apply_updates_to_persistent_table(self):
        m = self.manager
        # 用列表模拟常驻显存，尾部的旧数据不清零。
        table: list[SplitInfo | None] = [None] * 64
        for lengths in ((128, 512, 2048, 8192), (129, 513, 2049, 8193),
                        (0, 514, 0, 8194), (512, 0, 257, 0), (0, 0, 0, 0)):
            expected: list[SplitInfo] = []
            for seq_id, length in enumerate(lengths):
                m.update_seq(seq_id, length, 256)
                expected.extend(SplitInfo(seq_id, start // 256) for start in range(0, length, 256))
            count, updates = m.get_updates()
            for i, seq_id, local_split in updates:
                self.assertLess(i, count)
                table[i] = SplitInfo(seq_id, local_split)
            self.assertEqual(table[:count], m.tasks)
            self.assertCountEqual(m.tasks, expected)
            for i, task in enumerate(m.tasks):
                self.assertEqual(m.positions[task.seq_id][task.local_split], i)
            m.mark_synced()

    def test_invalid_lengths_leave_tasks_unchanged(self):
        m = self.manager
        m.add_split(1)
        for length, size in ((-1, 256), (1, 0), (1, -1), (1, True)):
            with self.subTest(length=length, size=size), self.assertRaises(ValueError):
                m.update_seq(1, length, size)
        self.assertEqual(m.get_updates(), (1, [(0, 1, 0)]))


if __name__ == "__main__":
    unittest.main()
