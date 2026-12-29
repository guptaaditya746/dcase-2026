import unittest
from section_score import evaluate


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
        self.assertEqual(metrics,dict(source=.95,target=1.,partial=.75))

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
        self.assertEqual(evaluate(rows)["harmonic"],0)


if __name__=="__main__":
    unittest.main()
