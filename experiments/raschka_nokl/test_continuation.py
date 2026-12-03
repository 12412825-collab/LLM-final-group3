"""CPU checks for parent integrity and the optional known-trajectory control."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn
from bridge import digest
from train import check_resume_transition, select_group, update
from upstream_core import sequence_logprob


class ToyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(17, 7)
        block = nn.Module()
        block.att = nn.Module()
        block.att.W_query = nn.Linear(7, 17)
        self.trf_blocks = nn.ModuleList([block])

    def forward(self, tokens):
        return self.trf_blocks[0].att.W_query(self.emb(tokens))


class ContinuationTest(unittest.TestCase):
    def test_known_trajectory_gradient_matches_independent_batched_mean(self):
        torch.manual_seed(21)
        model = ToyPolicy()
        reference = deepcopy(model)
        evaluator = torch.optim.AdamW(reference.parameters(), lr=1e-5)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        rewards = [1., None, 0., None, 1., None, None, None]
        status, ids = select_group(rewards, 'partial-known')
        self.assertEqual((status, ids), ('partial_mixed_update', [0, 2, 4]))
        self.assertEqual(select_group(rewards, 'complete'), ('unknown_group', []))
        prompt = [3, 2]
        trajectories = [[1, 3], [8], [5], [8], [9, 1, 5], [8], [8], [8]]
        kept_rewards = torch.tensor([1., 0., 1.])
        coefficients = (kept_rewards - kept_rewards.mean()) / (kept_rewards.std() + 1e-4)
        kept = [trajectories[i] for i in ids]
        scores = [sequence_logprob(reference, torch.tensor(prompt + answer), len(prompt)) for answer in kept]
        loss = -(coefficients * torch.stack(scores)).mean()
        loss.backward()
        expected_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0).item()
        evaluator.step()
        metrics = update(model, opt, prompt, kept, kept_rewards.tolist())
        self.assertAlmostEqual(metrics['grad_norm'], expected_norm, places=5)
        self.assertAlmostEqual(metrics['loss'], loss.item(), places=5)
        torch.testing.assert_close(torch.tensor(metrics['advantages']), coefficients)
        for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(opt.state[actual]['exp_avg'], evaluator.state[expected]['exp_avg'])
        self.assertEqual(select_group([None, 1., 1.], 'partial-known'), ('unknown_group', []))
        self.assertEqual(select_group([None] * 8, 'partial-known'), ('unknown_group', []))
        self.assertEqual(select_group([0.] * 8, 'partial-known'), ('all_zero', []))
        self.assertEqual(select_group([0., 1.] * 4, 'complete'), ('mixed_update', list(range(8))))

    def test_pinned_transition_and_unchanged_consumed_rows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'model').mkdir()
            weight = root/'model/model.safetensors'
            weight.write_bytes(b'dummy state for parent integrity test')
            state = root/'resume.pt'
            state.write_bytes(b'dummy optimizer and RNG bytes')
            rows = [{'canonical_question_id': i} for i in range(4)]
            pool = root/'old.jsonl'
            pool.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
            old = dict(pool=digest(pool), trainer='old', base='a', reward='r', lr=1e-5)
            manifest = root/'manifest.json'
            manifest.write_text(json.dumps(dict(signature=old, model_sha256=digest(weight),
                                                resume_sha256=digest(state), attempt=2)), encoding='utf-8')
            pin = digest(manifest)
            extended = dict(old, pool='new', trainer='new', group_policy='partial-known')
            meta, lineage = check_resume_transition(root, pin, extended, pool, rows[:2]+rows[2:][::-1])
            self.assertEqual(meta['attempt'], 2)
            self.assertEqual(lineage['changed_signature_fields'], ['group_policy', 'pool', 'trainer'])
            for key in ('base', 'reward', 'lr'):
                with self.assertRaisesRegex(ValueError, 'Incompatible'):
                    check_resume_transition(root, pin, dict(extended, **{key: 'changed'}), pool, rows)
            with self.assertRaisesRegex(ValueError, 'original|previous'):
                check_resume_transition(root, pin, extended, None, rows)
            with self.assertRaisesRegex(ValueError, 'consumed row'):
                check_resume_transition(root, pin, extended, pool, list(reversed(rows)))
            with self.assertRaisesRegex(ValueError, 'explicit frozen'):
                check_resume_transition(root, None, extended, pool, rows)
            with self.assertRaisesRegex(ValueError, 'frozen parent digest'):
                check_resume_transition(root, 'wrong', extended, pool, rows)
            state.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'optimizer/RNG'):
                check_resume_transition(root, pin, extended, pool, rows)


if __name__ == '__main__':
    unittest.main()
