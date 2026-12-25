"""逐轮核对 CPU 任务和 GPU 上有效的 Split 映射，无需加载模型。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.engine.split_task_manager import SplitTaskManager
from nanovllm.kernels.split_table import CudaSplitTable


class SplitTableInputTest(unittest.TestCase):
    def test_invalid_capacity_or_device(self):
        manager = SplitTaskManager()
        for capacity in (0, -1, True, 2**31):
            with self.assertRaisesRegex(ValueError, "capacity"):
                CudaSplitTable(manager, capacity)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            CudaSplitTable(manager, 4, device="cpu")
        with self.assertRaisesRegex(ValueError, "min_saved_bytes"):
            CudaSplitTable(manager, 4, min_saved_bytes=-1)

    def test_invalid_ids_and_negative_index(self):
        manager = SplitTaskManager()
        for seq_id in (-1, True, 2**31):
            with self.assertRaisesRegex(ValueError, "seq_id"):
                manager.add_split(seq_id)
        self.assertFalse(manager.tasks)
        manager.add_split(0)
        manager.dirty_indices.add(-1)
        with self.assertRaisesRegex(ValueError, "越界"):
            manager.get_updates()


@unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
class CudaSplitTableTest(unittest.TestCase):
    def setUp(self):
        self.manager = SplitTaskManager()

    def check_table(self, table: CudaSplitTable):
        active = table.sync()
        self.assertTrue(active.is_cuda)
        self.assertEqual(active.dtype, torch.int32)
        self.assertEqual(active.shape, (len(self.manager.tasks), 2))
        self.assertEqual(active.tolist(), [[t.seq_id, t.local_split] for t in self.manager.tasks])
        self.assertFalse(self.manager.dirty_indices)
        return active

    def test_swap_delete_and_shrink_without_upload(self):
        m = self.manager
        for seq_id in (0, 1, 2, 3, 0):
            m.add_split(seq_id)
        m.mark_synced()  # 新建 GPU 表时，CPU 可以已经没有脏下标。
        table = CudaSplitTable(m, 5, min_saved_bytes=0)
        before = self.check_table(table)
        with patch.object(table, "_launch", wraps=table._launch) as launch:
            m.remove_seq(1)
            after = self.check_table(table)
            self.assertEqual(after.data_ptr(), before.data_ptr())
            self.assertEqual(after[1].tolist(), [0, 1])
            launch.assert_called_once()
            with patch("torch.tensor", side_effect=AssertionError("没有改动的行无需上传")):
                m.remove_seq(3)
                self.check_table(table)
                self.check_table(table)
                for seq_id in (0, 2):
                    m.remove_seq(seq_id)
                self.check_table(table)
            launch.assert_called_once()

    def test_default_policy_avoids_launch_for_small_table(self):
        m = self.manager
        table = CudaSplitTable(m, 1024)
        m.update_seq(0, 42, 1)
        self.check_table(table)
        with patch.object(table, "_launch", wraps=table._launch) as launch:
            m.add_split(1)
            self.check_table(table)
            launch.assert_not_called()
            m.update_seq(1, 980, 1)
            self.check_table(table)
            launch.assert_not_called()
            m.add_split(2)
            self.check_table(table)
            launch.assert_called_once()

    def test_sparse_updates_in_multiple_blocks_on_current_stream(self):
        m = self.manager
        with torch.cuda.stream(torch.cuda.Stream()):
            table = CudaSplitTable(m, 1024)
            m.update_seq(7, 767, 1)
            table.sync()
            # 257 条更新需要两个 Block，第二个 Block 只有一个有效线程。
            m.update_seq(42, 257, 1)
            with patch.object(table, "_launch", wraps=table._launch) as launch:
                snapshot = table.sync().clone()
                m.remove_seq(7)
                self.check_table(table)
                launch.assert_called_once()
            self.assertEqual(snapshot[766:].tolist(), [[7, 766]] + [[42, i] for i in range(257)])

    def test_sparse_and_dense_updates(self):
        m = self.manager
        table = CudaSplitTable(m, 64, min_saved_bytes=0)
        self.check_table(table)
        with patch.object(table, "_launch", wraps=table._launch) as launch:
            for lengths in ((128, 512, 2048, 8192), (129, 513, 2049, 8193), (130, 514, 2050, 8194)):
                for seq_id, length in enumerate(lengths):
                    m.update_seq(seq_id, length, 256)
                self.check_table(table)
            launch.assert_called_once()
            # 改写的行很多，直接上传整表。
            m.update_seq(3, 8194, 1024)
            m.remove_seq(2)
            m.remove_seq(1)
            m.update_seq(4, 8192, 256)
            self.check_table(table)
            launch.assert_called_once()

    def test_capacity_error_and_failed_launch_preserve_changes(self):
        m = self.manager
        table = CudaSplitTable(m, 5, min_saved_bytes=0)
        m.update_seq(9, 4, 1)
        self.check_table(table)
        m.update_seq(9, 6, 1)
        with self.assertRaisesRegex(ValueError, "容量"):
            table.sync()
        self.assertEqual(m.dirty_indices, {4, 5})
        m.update_seq(9, 5, 1)
        with patch.object(table, "_launch", return_value=b"launch error"):
            with self.assertRaisesRegex(RuntimeError, "launch error"):
                table.sync()
        self.assertEqual(m.dirty_indices, {4})
        self.check_table(table)


if __name__ == "__main__":
    unittest.main()
