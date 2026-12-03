"""Independent CPU checks for the copied causal log-probability and per-response backward."""
import unittest
import torch
import torch.nn.functional as F
from upstream_core import sequence_logprob, top_p_filter


class ObjectiveTest(unittest.TestCase):
    def test_completion_mask_and_group_gradient(self):
        torch.manual_seed(7)
        model=torch.nn.Sequential(torch.nn.Embedding(13,5),torch.nn.Linear(5,13))
        sequences=[torch.tensor([3,2,1,6,4]),torch.tensor([3,2,1,10]),
                   torch.tensor([3,2,1,2,11]),torch.tensor([3,2,1,0,2,9])]
        rewards=torch.tensor([1.,0.,0.,1.])
        adv=(rewards-rewards.mean())/(rewards.std()+1e-4)
        self.assertAlmostEqual(adv[0].item(),0.8658754,places=5)
        exact=[]
        for ids in sequences:
            logits=model(ids[None])[0]
            expected=-F.cross_entropy(logits[2:-1],ids[3:],reduction='sum')
            torch.testing.assert_close(sequence_logprob(model,ids,3),expected)
            exact.append(expected)
        (-(torch.stack(exact)*adv).mean()).backward()
        gradients=[p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        for a,ids in zip(adv,sequences,strict=True):
            (-a*sequence_logprob(model,ids,3)/len(sequences)).backward()
        for p,want in zip(model.parameters(),gradients,strict=True):
            torch.testing.assert_close(p.grad,want)

    def test_top_p_keeps_crossing_token(self):
        probs=torch.tensor([[.50,.41,.09]])
        torch.testing.assert_close(top_p_filter(probs,.9),torch.tensor([[.5/.91,.41/.91,0.]]))


if __name__=='__main__':
    unittest.main()
