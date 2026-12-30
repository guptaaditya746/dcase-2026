"""The repo's Task 2 scorer must give the same numbers as the official evaluator.

The official evaluator (nttcslab/dcase2026_task2_evaluator) uses scikit-learn's roc_auc_score.
The hand-worked cases run everywhere (CI has only the standard library). The random comparison
with scikit-learn runs only where numpy and scikit-learn are installed.
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from section_score import evaluate, harmonic, roc_auc  # noqa: E402

try:
    from sklearn.metrics import roc_auc_score
except ImportError:  # CI: standard library only
    roc_auc_score = None


class HandWorked(unittest.TestCase):
    def test_tie_gets_half_credit(self):
        self.assertEqual(roc_auc([0, 1], [5, 5]), 0.5)
        self.assertEqual(roc_auc([0, 0, 1, 1], [1, 2, 2, 3]), 0.875)

    def test_partial_auc_is_standardised(self):
        labels = [0] * 20 + [1, 1]
        self.assertEqual(roc_auc(labels, list(range(22)), max_fpr=0.1), 1.0)
        self.assertAlmostEqual(roc_auc(labels, list(range(22))[::-1], max_fpr=0.1), 0.5 * (1 - 0.005 / 0.095))
        # one anomaly ties the top normal clip: area 0.0375 + 0.05 up to FPR 0.1, then McClish
        scores = list(range(20)) + [20, 19]
        self.assertAlmostEqual(roc_auc(labels, scores, max_fpr=0.1), 0.5 * (1 + 0.0825 / 0.095))

    def test_harmonic_floors_zero_like_official(self):
        self.assertGreater(harmonic([0.0, 1.0, 1.0]), 0)
        self.assertLess(harmonic([0.0, 1.0, 1.0]), 1e-12)

    def test_domain_split(self):
        rows = [dict(machine="m", section="00", clip=str(i), domain=d, label=lab, score=s)
                for i, (d, lab, s) in enumerate([("source", "normal", 1), ("source", "normal", 2),
                                                 ("target", "normal", 9), ("target", "normal", 3),
                                                 ("source", "anomaly", 5), ("target", "anomaly", 4)])]
        m = evaluate(rows)["sections"][0]["metrics"]
        self.assertEqual(m["source"], 1.0)   # both anomalies beat both source normals
        self.assertEqual(m["target"], 0.5)   # 2 of 4 anomaly-target pairs won


@unittest.skipIf(roc_auc_score is None, "scikit-learn not installed")
class MatchesScikitLearn(unittest.TestCase):
    def test_random_scores_with_ties(self):
        rng = random.Random(0)
        for _ in range(300):
            n = rng.randint(4, 300)
            labels = [0, 1] + [rng.randint(0, 1) for _ in range(n - 2)]
            scores = [rng.randint(0, rng.choice([2, 10, 10**6])) for _ in range(n)]
            for max_fpr in (None, 0.1):
                self.assertAlmostEqual(roc_auc(labels, scores, max_fpr),
                                       roc_auc_score(labels, scores, max_fpr=max_fpr), places=12)


if __name__ == "__main__":
    unittest.main()
