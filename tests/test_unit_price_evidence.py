"""Bound the equal-quantity unit-price extension and its source checks."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sta324_checks.question_models import model
from sta324_checks.source_model_audit import check_proof, reference


class UnitPriceEvidenceTests(unittest.TestCase):
    def test_exact_unit_price_and_product_binding(self):
        stem = "A package of oats weighing 2.5 ounces costs $1.50. What is the cost per ounce of oats?"
        solved = model(stem)
        self.assertEqual((solved["family"], solved["computed"], solved["output_units"]),
                         ("equal_quantity_unit_price", "3/5", "dollars per ounce"))
        self.assertEqual(solved["parameter_spans"]["units"]["text"], "2.5")
        self.assertEqual(solved["parameter_spans"]["total"]["text"], "1.50")
        self.assertEqual(model(stem.replace("of oats?", "of barley?"))["status"], "UNSUPPORTED")
        self.assertEqual(model(stem.replace("per ounce", "per gram"))["status"], "UNSUPPORTED")
        self.assertEqual(model(stem.replace("2.5 ounces", "0 ounces"))["status"], "UNSUPPORTED")

    def test_exact_source_reference_is_separate_from_source_proof(self):
        stem = "Swimming classes cost $16.80 for 4 sessions. What is the fee for one session?"
        solved = model(stem)
        family = solved["family"]
        answer = "The fee for one swimming class is $4.20."
        matches = reference(family, answer, stem)
        self.assertEqual([result for _, _, result in matches], ["21/5"])
        self.assertFalse(reference(family, "The fee for one running class is $4.20.", stem))
        self.assertEqual(check_proof(solved, "16.80 ÷ 4 = 4.20")['status'], "SOURCE_COT_SUPPORTED_BOUNDED")
        audit = check_proof(solved, "16.80 ÷ 4 = 4.20\nRemainder = 0.1")
        self.assertEqual(audit['status'], "SOURCE_COT_UNSUPPORTED")
        self.assertEqual(audit['counterexample']['correct_remainder'], "0")
        self.assertEqual(check_proof(solved, "-16.80 ÷ 4 = 4.20")['status'], "SOURCE_COT_UNSUPPORTED")


if __name__ == "__main__":
    unittest.main()
