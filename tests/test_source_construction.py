"""Synthetic checks for source-grounded questions and independent remodelling."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sta324_checks.source_construction import proposals, solve_stem


class SourceConstructionTests(unittest.TestCase):
    def test_exact_sale_price_binds_independent_source_equation(self):
        text = "Original price: $80, Discount: 25%\nSale price: 80 × 0.75 = 60\n"
        [item] = proposals(text)
        self.assertEqual(item["answer"], "60")
        self.assertEqual(item["source_answer_span"]["text"], "60")
        self.assertEqual(item["solution_source_span"]["text"], "80 × 0.75 = 60")
        self.assertEqual(str(solve_stem(item["question"])[1]), item["answer"])

    def test_conflicting_label_is_evidence_even_with_exact_model(self):
        text = "A rectangular lawn is 7 feet long and 5 feet wide. Area: 34\n"
        [item] = proposals(text)
        self.assertEqual(item["answer"], "35")
        self.assertEqual([span["text"] for span in item["counterexample_search"]["potentially_conflicting_source_values"]], ["34"])

    def test_mixed_length_units_are_not_silently_combined(self):
        self.assertEqual(list(proposals("A rectangular lawn is 7 feet long and 5 meters wide. Find its area.")), [])


if __name__ == "__main__":
    unittest.main()
