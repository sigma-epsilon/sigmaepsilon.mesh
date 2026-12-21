import unittest

import numpy as np

from sigmaepsilon.mesh.indexmanager import IndexManager


class TestIndexManager(unittest.TestCase):
    def test_single(self):
        im = IndexManager()
        self.assertEqual(im.generate(1), 0)
        self.assertEqual(im.generate(1), 1)
        im.recycle(0)
        self.assertEqual(im.generate(1), 0)
        self.assertEqual(im.generate_np(1), 2)

    def test_multi(self):
        im = IndexManager()
        self.assertEqual(im.generate(5), list(range(5)))
        im.recycle(list(range(5)))
        self.assertTrue(np.allclose(im.generate_np(5), np.arange(5)))
        im.recycle(list(range(5)))
        self.assertTrue(np.allclose(im.generate_np(10), np.arange(10)))

    def test_partial_queue(self):
        im = IndexManager()
        im.generate(5)
        im.recycle(1, 3)
        self.assertEqual(im.generate(4), [1, 3, 5, 6])
        self.assertEqual(im.generate(), 7)

    def test_start(self):
        im = IndexManager(start=10)
        im.generate(3)
        with self.assertRaises(ValueError):
            im.recycle(9)
        im.recycle(np.array([10, 12]))
        self.assertEqual(im.in_use([9, 10, 11, 12, 13]).tolist(), [0, 0, 1, 0, 0])

    def test_failed_recycle_changes_nothing(self):
        im = IndexManager()
        im.generate(3)
        with self.assertRaises(ValueError):
            im.recycle([0, 1, 7])
        im.recycle([])
        self.assertEqual(im.queue, [])


if __name__ == "__main__":
    unittest.main()
