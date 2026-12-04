"""Attenuate past displacement from the exact e14 FP32 master before projection."""
import json
import torch
from precision_master import FP32MasterAdamW


class AnchoredAdamW(FP32MasterAdamW):
    def bind(self, checkpoint, reference_sha, retention, output):
        if retention != 0.25:
            raise ValueError('Unregistered carryover')
        self.carry=retention
        self.reference_sha=reference_sha
        self.telemetry=output/'displacement.jsonl'
        original=torch.load(checkpoint/'resume.pt',map_location='cpu',weights_only=True,mmap=True)['optimizer']
        if original['parameter_names']!=self.names or original['precision']!=self.version:
            raise ValueError('Original e14 FP32 anchor order or precision mismatch')
        self.anchor=[]
        for master,old in zip(self.masters,original['master_weights'],strict=True):
            if old.dtype!=torch.float32 or old.shape!=master.shape:
                raise ValueError('Invalid reference parameter')
            self.anchor.append(old.to(master.device))

    @torch.no_grad()
    def step(self,*,project=True):
        # theta_new = theta_e14 + carry*(theta_old-theta_e14) + delta_AdamW.
        # The gradient, LR, current AdamW proposal and continued moments are identical
        # to native at a fixed parent state. First step from e14 has zero correction.
        past=[m.detach()-a for m,a in zip(self.masters,self.anchor,strict=True)]
        super().step(project=False)
        prior_norm=torch.stack([t.norm() for t in past]).norm()
        post_norms=[]
        for master,ref,offset in zip(self.masters,self.anchor,past,strict=True):
            master.add_(offset,alpha=self.carry-1.)
            post_norms.append((master-ref).norm())
        post=torch.stack(post_norms).norm()
        if not (torch.isfinite(post) and post>0):
            raise FloatingPointError('Invalid anchored full-model update')
        if project:self.project()
        with self.telemetry.open('a') as f:
            f.write(json.dumps(dict(step=int(next(iter(self.state.values()))['step']),prior_radius=float(prior_norm),
                                    after_radius=float(post),carry=self.carry,reference_sha=self.reference_sha))+'\n')
