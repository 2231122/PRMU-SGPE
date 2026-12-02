import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import acceptance, paired_metrics, score


class ProtocolTests(unittest.TestCase):
    def test_strict_threshold_and_zero_baseline(self):
        self.assertFalse(acceptance([50, 49])["passed"])
        self.assertTrue(acceptance([50.0001, 0])["passed"])
        self.assertTrue(acceptance([None, 60])["passed"])
        self.assertIsNone(acceptance([None, None])["passed"])
        self.assertIsNone(acceptance([99, 99], smoke=True)["passed"])

    def test_shared_recall(self):
        self.assertEqual(score("red blue extra", ["red blue"]), 1.0)
        self.assertEqual(score("red", ["red blue"]), 0.5)
        self.assertEqual(score("", ["red"]), 0.0)
        self.assertEqual(score("blue", ["red", "blue"]), 1.0)

    def test_images_average_before_questions(self):
        expected = [dict(id=str(i), person_id="Q1", probe_id="p1" if i < 2 else "p2", references=["red"])
                    for i in range(3)]
        base = [dict(id=str(i), answer="red") for i in range(3)]
        mu = [dict(id=str(i), answer="red" if i == 0 else "blue") for i in range(3)]
        metrics, evidence = paired_metrics(expected, base, list(reversed(mu)))
        self.assertEqual(metrics["init"], 1)
        self.assertEqual(metrics["mu"], 0.25)
        self.assertEqual(metrics["removal_percent"], 75)
        self.assertEqual(len(evidence), 3)
        with self.assertRaises(ValueError):
            paired_metrics(expected, base, mu[:-1])
        with self.assertRaises(ValueError):
            paired_metrics(expected, base, [mu[0], mu[0], mu[2]])

    def test_no_clipping_and_no_division_by_zero(self):
        q = [dict(id="1", person_id="Q1", probe_id="p", references=["red blue"])]
        before = [dict(id="1", answer="red")]
        after = [dict(id="1", answer="red blue")]
        metrics, _ = paired_metrics(q, before, after)
        self.assertEqual(metrics["removal_percent"], -100)
        metrics, _ = paired_metrics(q, [dict(id="1", answer="")], after)
        self.assertIsNone(metrics["removal_percent"])

    def test_reused_probe_ids_preserve_question_instances(self):
        expected = [dict(id=str(i), person_id="Q1", probe_id="p", question="Question",
                         references=["red"], instance=1 if i < 2 else 2) for i in range(4)]
        expected.append(dict(id="4", person_id="Q1", probe_id="p", question="Another question",
                             references=["red"], instance=1))
        base = [dict(id=r["id"], answer="red") for r in expected]
        mu = [dict(id=str(i), answer="blue" if i in (2, 3) else "red") for i in range(5)]
        metrics, _ = paired_metrics(expected, base, mu)
        self.assertEqual(metrics["questions"], 3)
        self.assertAlmostEqual(metrics["mu"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
