"""Synthetic regression checks for the training-side recovery experiment."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest

import torch

from precision_master import FP32MasterAdamW
from recovery_train import contributing_pairs
import prepare_low_lr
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

    def test_materialized_control_restores_state_then_changes_only_lr(self):
        source = Path(prepare_low_lr.__file__).parent
        code = {name: sha256((source / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for name in prepare_low_lr.MODULES}
        with TemporaryDirectory() as work:
            root = Path(work)
            original = root / "matched.json"
            original.write_text(json.dumps({"name": "matched", "code": code, "precision": "master"}))
            original_bytes = original.read_bytes()
            out = root / "new_low"
            prepare_low_lr.materialize(original, "new_low", out)
            trainer = (out / "recovery_train.py").read_bytes()
            self.assertEqual(sha256(trainer).hexdigest(), prepare_low_lr.LOW)
            plan = json.loads((out / "plan.json").read_bytes())
            self.assertEqual(plan["learning_rate"], 2.5e-6)
            with self.assertRaises(FileExistsError):
                prepare_low_lr.materialize(original, "new_low", out)
            self.assertEqual(original.read_bytes(), original_bytes)

            forward = torch.nn.Parameter(torch.ones(3, dtype=torch.bfloat16))
            baseline = FP32MasterAdamW([("w", forward)], lr=1e-5)
            forward.grad = torch.tensor([2., -1., 3.], dtype=forward.dtype)
            baseline.step()
            checkpoint = deepcopy(baseline.state_dict())
            replica = torch.nn.Parameter(forward.detach().clone())
            restored = FP32MasterAdamW([("w", replica)], lr=1.0)
            # Run the actual signed trainer's CPU-compatible restore block.
            lines = trainer.decode().splitlines(keepends=True)
            begin = next(i for i, s in enumerate(lines) if s.strip() == "opt.load_state_dict(state['optimizer'])")
            end = next(i for i, s in enumerate(lines) if s.strip() == "torch.set_rng_state(state['rng'])")
            env = dict(opt=restored, state={"optimizer": checkpoint}, spec=plan, master=True)
            exec(compile(dedent("".join(lines[begin:end])), "deployed_optimizer_restore", "exec"), env)
            self.assertEqual(env["parent_lrs"], [1e-5])
            actual = restored.state_dict()
            expected = deepcopy(checkpoint)
            expected["param_groups"][0]["lr"] = 2.5e-6
            self.assertEqual(actual["param_groups"], expected["param_groups"])
            self.assertEqual(actual["parameter_names"], expected["parameter_names"])
            self.assertTrue(torch.equal(actual["master_weights"][0], expected["master_weights"][0]))
            self.assertTrue(torch.equal(forward, replica))
            for name in ("step", "exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(actual["state"][0][name], expected["state"][0][name]))


if __name__ == "__main__":
    unittest.main()
