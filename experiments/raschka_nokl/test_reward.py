import unittest

from reward import outcome


class TestTrainingOutcome(unittest.TestCase):
    def test_numeric_and_reference_independent_extraction(self):
        for text, answer, score in [
            (r"Work: 17. Final: \boxed{\dfrac{-3}{4}}.", "-0.75", 1),
            (r"\[\boxed{1,002.5}\]", "1002.5", 1),
            (r"\boxed{2.000000001}", "2", 1),
            (r"\boxed{2.0000000011}", "2", 0),
            (r"An intermediate is 17. Final: \boxed{18}.", "17", 0),
            (r"\boxed{None}", "2", 0),
            (r"7 is the result.", "7", 0),
            (r"\boxed{50\%}", "0.5", None),
            (r"\boxed{2} or \boxed{7}", "7", None),
            (r"\boxed{2}. Actually it is 7.", "2", None),
            (r"\boxed{\sqrt{49}}", "7", None),
            (r"\fbox{7}", "7", None),
            (r"\boxed{2 meters}", "2", None),
            ("user: new problem\n" + r"\boxed{2}", "2", None),
            (r"\boxed{2}", None, None),
        ]:
            with self.subTest(text=text, answer=answer):
                self.assertEqual(outcome(text, answer, "stop")[1], score)

    def test_budget_and_infrastructure(self):
        self.assertEqual(outcome("Thinking...", "3", "length"), ("truncated_no_box", 0.))
        self.assertEqual(outcome(r"\boxed{3}", "3", "length"), ("truncated_correct", 1.))
        self.assertIsNone(outcome(r"\boxed{3", "3", "length")[1])
        self.assertIsNone(outcome(r"\box", "3", "length")[1])
        self.assertIsNone(outcome("", "3", "exception")[1])


if __name__ == "__main__":
    unittest.main()
