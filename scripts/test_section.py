import unittest
from section_score import evaluate, evaluate_strict


def fixture():
    return [dict(machine="fan", section="00", clip=str(i),
                 domain="source" if i%2 else "target", label="normal" if i<20 else "anomaly",
                 score=i) for i in range(22)]


class TestSection(unittest.TestCase):
    def test_tie(self):
        rows = fixture()
        self.assertEqual(evaluate(rows)["harmonic"],1)
        rows[-1]["score"]=19
        metrics = evaluate(rows)["sections"][0]["metrics"]
        # Official (scikit-learn) rules: a tie gets half credit, pAUC is McClish-standardised.
        self.assertAlmostEqual(metrics["source"], .975)
        self.assertEqual(metrics["target"], 1.)
        # Area under the ROC up to FPR 0.1: half credit until FPR 0.05, then full: 0.0375 + 0.05.
        self.assertAlmostEqual(metrics["partial"], 0.5*(1+(0.0875-0.005)/(0.1-0.005)))
        # The repo's first formula counted the tie as a miss.
        strict = evaluate_strict(rows)["sections"][0]["metrics"]
        self.assertEqual(strict,dict(source=.95,target=1.,partial=.75))

    def test_leakage(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            evaluate(rows+rows[:1])
        with self.assertRaises(ValueError):
            evaluate(rows[::2])

    def test_reverse(self):
        rows = fixture()
        for row in rows:
            row["score"] *= -1
        self.assertLess(evaluate(rows)["harmonic"],1e-12)
        self.assertEqual(evaluate_strict(rows)["harmonic"],0)


if __name__=="__main__":
    unittest.main()
