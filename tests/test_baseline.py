import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcase_2026.baseline import temporal_overlap


class BaselineTests(unittest.TestCase):
    def test_known_result(self):
        self.assertAlmostEqual(temporal_overlap((1, 4), (2, 5)), 0.5)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            temporal_overlap((1, 1), (2, 5))

    def test_identical_and_disjoint_windows(self):
        self.assertEqual(temporal_overlap((0, 3), (0, 3)), 1)
        self.assertEqual(temporal_overlap((0, 3), (3, 5)), 0)
