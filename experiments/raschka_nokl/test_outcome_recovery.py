"""Synthetic regression checks for the training-side recovery experiment."""
from copy import deepcopy
import unittest

import torch

from precision_master import FP32MasterAdamW
from recovery_train import contributing_pairs
import reward_scoped
import reward_verified


class OutcomeRecoveryTest(unittest.TestCase):
    def test_complete_pairs_keep_their_presampling_lane_boundaries(self):
        self.assertEqual(contributing_pairs([0, None, None, 1, 0, 0, 1, 1]), [])
        self.assertEqual(contributing_pairs([None, 1, 0, 1, 1, 0, 0, None]), [[2, 3], [4, 5]])
        with self.assertRaises(ValueError):
            contributing_pairs([0, 1])

    def test_master_resume_preserves_sub_bfloat16_updates_and_moments(self):
        def optimizer(param):
            return FP32MasterAdamW([("weight", param)], lr=1e-4)

        forward = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        continuous = optimizer(forward)
        forward.grad = torch.tensor([1, -1], dtype=forward.dtype)
        continuous.step()
        self.assertFalse(torch.equal(continuous.masters[0], forward.float()))
        snapshot = deepcopy(continuous.state_dict())
        replica = torch.nn.Parameter(forward.detach().clone())
        resumed = optimizer(replica)
        resumed.load_state_dict(snapshot)
        for p, opt in ((forward, continuous), (replica, resumed)):
            p.grad = torch.tensor([-1, 2], dtype=p.dtype)
            opt.step()
        self.assertTrue(torch.equal(continuous.masters[0], resumed.masters[0]))
        self.assertTrue(torch.equal(forward, replica))
        for field in ("step", "exp_avg", "exp_avg_sq"):
            self.assertTrue(torch.equal(continuous.state[continuous.masters[0]][field],
                                        resumed.state[resumed.masters[0]][field]))
        bad_forward = torch.nn.Parameter(forward.detach().clone()+1)
        with self.assertRaisesRegex(ValueError, "projection"):
            optimizer(bad_forward).load_state_dict(snapshot)

    def test_explicit_change_of_units_prevents_both_naked_number_decisions(self):
        kwargs = dict(question="How many meters long is a ribbon?", target_unit="meter")
        for number, old_reward in (("3", 1.), ("300", 0.)):
            text = r"Express the result in centimeters. The final answer is \boxed{" + number + "}."
            self.assertEqual(reward_verified.outcome(text, "3", "stop", **kwargs)[1], old_reward)
            self.assertEqual(reward_scoped.outcome(text, "3", "stop", **kwargs),
                             ("quarantine_explicit_alternate_unit", None))
        self.assertEqual(reward_scoped.outcome(r"The final answer is \boxed{3}.", "3", "stop", **kwargs)[1], 1.)
        self.assertIsNone(reward_scoped.outcome(r"The intermediate answer is \boxed{3}.", "3", "stop", **kwargs)[1])


if __name__ == "__main__":
    unittest.main()
