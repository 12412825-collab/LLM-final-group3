import unittest

from src.sta324 import d0_course


class D0CourseExtractionTests(unittest.TestCase):
    def test_numeric_equation_preserves_exact_source_answer(self):
        question, answer, _, _ = d0_course.equation(r"1.2 \times 5 = 6")
        self.assertEqual(question, "Evaluate 1.2 * 5.")
        self.assertEqual(answer, "6")
        self.assertIsNone(d0_course.equation(r"1.2 \times 5 = 7"))

    def test_extracts_only_supported_verified_arithmetic(self):
        chosen = d0_course.pick(r"Source text with \( \frac{3}{2} + 1 = \frac{5}{2} \).")
        self.assertEqual(chosen[1], "5/2")
        self.assertIsNone(d0_course.pick(r"A false statement: \(6 / 4 = 2\)."))
        self.assertIsNone(d0_course.pick("What is 50% of 8?\nAnswer: 4 or 5"))
