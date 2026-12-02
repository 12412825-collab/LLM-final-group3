"""Synthetic domain, role, and assumption checks for probability relations."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sta324_checks.math_ir_v2 import model


class ProbabilityInterfaceTests(unittest.TestCase):
    def test_explicit_sampling_without_replacement_has_exact_census(self):
        stem = ("A box contains 1 red ball and 3 green balls. Two balls are drawn at random without replacement. "
                "What is the probability that exactly 1 ball is red?")
        result = model(stem)
        self.assertEqual(result["computed"], "1/2")
        self.assertEqual(result["verification_evidence"]["intermediates"], {"favorable_subsets": "3", "sample_subsets": "6"})
        self.assertEqual(result["parameter_spans"]["first"]["text"], "1")
        self.assertEqual(model(stem.replace(" without replacement", ""))["status"], "ASSUMPTION_UNRESOLVED")

    def test_named_event_order_binding_has_independent_second_evaluation(self):
        stem = ("P, Q and R try to hit the target independently. Their respective probabilities of hitting the target "
                "are 25%, 1/5, and 0.4. What is the probability that the target is hit by Q or P but not by R?")
        result = model(stem)
        evidence = result["verification_evidence"]["finite_bernoulli_witness"]
        self.assertEqual(result["computed"], "6/25")
        self.assertEqual((evidence["scanned_outcomes"], evidence["all_mass"], evidence["event_mass"]), (8, "1", "6/25"))
        self.assertEqual(model(stem.replace("not by R", "not by Q"))["status"], "ASSUMPTION_UNRESOLVED")
        self.assertEqual(model(stem.replace("0.4", "1.4"))["status"], "ASSUMPTION_UNRESOLVED")

    def test_conditional_goal_order_keeps_equiprobability_explicit(self):
        stem = "A football match ended 6–1. What is the probability that the team that lost scored first?"
        self.assertEqual(model(stem)["status"], "ASSUMPTION_UNRESOLVED")
        result = model(stem + " Assume that all goal sequences are equally probable.")
        self.assertEqual(result["computed"], "1/7")
        self.assertEqual(result["target_span"]["text"], "What is the probability that the team that lost scored first?")

    def test_coin_count_uses_fairness_and_exact_tail_sums(self):
        stem = "A fair coin is flipped six times. What is the probability of getting at least four tails?"
        self.assertEqual(model(stem)["computed"], "11/32")
        self.assertEqual(model(stem.replace("fair coin", "biased coin"))["status"], "UNSUPPORTED")


if __name__ == "__main__":
    unittest.main()
