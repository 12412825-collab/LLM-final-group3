"""On-policy Raschka continuation with preregistered small complete groups.

The eight parallel sampler lanes are four independent two-rollout groups.
Assign lanes before grading. Collect two distinct prompts under one unchanged
policy; each contributes equally irrespective of how many groups it supplied.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def contributing_pairs(rewards):
    if len(rewards) != 8:
        raise ValueError("Expected four preregistered disjoint pairs")
    return [[i, i + 1] for i in range(0, 8, 2)
            if set(rewards[i:i + 2]) == {0.0, 1.0}]


def take_step(model, opt, pending, native):
    probe = model.trf_blocks[0].att.W_query.weight
    prior = probe.detach().clone()
    opt.zero_grad(set_to_none=True)
    model.train()
    contributors = []
    for row, prompt, runs, pairs, rewards in pending:
        before = torch.zeros_like(probe, dtype=torch.float32) if probe.grad is None else probe.grad.detach().float().clone()
        terms, all_adv = [], []
        for pair in pairs:
            adv = native.advantages_for(torch.tensor([rewards[i] for i in pair], device='cuda'))
            all_adv.extend(adv.tolist())
            for index, advantage in zip(pair, adv, strict=True):
                seq = torch.tensor(prompt + runs[index], device='cuda')
                lp = native.sequence_logprob(model, seq, len(prompt))
                loss = -lp * advantage / (len(pending) * len(pairs) * len(pair))
                loss.backward()
                terms.append(loss.item())
        contribution = (probe.grad.detach().float() - before).norm().item()
        if not math.isfinite(contribution) or contribution <= 0:
            raise FloatingPointError('No measured prompt gradient')
        contributors.append(dict(question=row['canonical_question_id'], source=row['source_id'],
                                 relation=row['relation'], pairs=pairs, advantages=all_adv,
                                 q_projection_grad_l2=contribution, loss=sum(terms)))
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item()
    if grad <= 0 or not all(math.isfinite(c['loss']) for c in contributors):
        raise FloatingPointError('Invalid group loss or gradient')
    opt.step()
    delta = (probe.detach().float() - prior.float()).norm().item()
    if not math.isfinite(delta) or delta <= 0:
        raise FloatingPointError('Unchanged or invalid projected parameters')
    opt.zero_grad(set_to_none=True)
    return dict(contributors=contributors, grad_norm=grad, projection_update_l2=delta)


def train(args):
    sys.path.insert(0, str(args.native))
    import train as native
    from reward_safe import outcome as old_reward
    from reward_scoped import outcome
    from precision_master import FP32MasterAdamW

    if not torch.cuda.is_available() or '5090' not in torch.cuda.get_device_name():
        raise RuntimeError('Course 5090 required')
    os.umask(0o077)
    sha = native.digest
    ck = args.parent
    meta = json.loads((ck/'manifest.json').read_bytes())
    spec = json.loads(args.plan.read_bytes())
    rows = read_rows(args.pool)
    if sha(args.pool) != spec['pool_sha256'] or sha(ck/'manifest.json') != spec['parent_sha256']:
        raise ValueError('Parent or pool differs from frozen plan')
    for file, digest in spec['code'].items():
        if sha(Path(__file__).with_name(file)) != digest:
            raise ValueError(f'Experiment code mismatch: {file}')
    parent_sig = meta['signature']
    for file, key in [('upstream_core.py','upstream_core'),('train.py','native_trainer' if 'native_trainer' in parent_sig else 'trainer'),
                      ('bridge.py','bridge'),('reward.py','reward'),('reward_safe.py','safe_reward'),('reward_expansion.py','reward_extension')]:
        if sha(args.native/file) != parent_sig[key]:
            raise ValueError(f'Upstream identity mismatch: {file}')
    for file,key in [('model/model.safetensors','model_sha256'),('resume.pt','resume_sha256')]:
        if sha(ck/file) != meta[key]:
            raise ValueError(f'Parent asset mismatch: {file}')
    if (sha(args.base/'model.safetensors'),sha(args.base/'chat_template.jinja')) != (parent_sig['base'],parent_sig['template']):
        raise ValueError('Base or template differs')
    if sha(args.parent_pool) != parent_sig['pool'] or rows[:meta['attempt']] != read_rows(args.parent_pool)[:meta['attempt']]:
        raise ValueError('Missing authenticated consumed prefix')
    tail=rows[meta['attempt']:]
    if not tail or any(r['split']!='train' for r in tail) or len({r['source_id'] for r in tail})!=len(tail):
        raise ValueError('Invalid train suffix')
    if len({r['canonical_question_id'] for r in rows})!=len(rows):
        raise ValueError('Duplicate canonical ID on a native lineage')
    args.output.mkdir(exist_ok=False)
    (args.output/'checkpoints').mkdir()
    model,tok,template,info=native.load_policy(ck/'model',args.base,'cuda')
    state=torch.load(ck/'resume.pt',map_location='cpu',weights_only=True)
    if {int(s['step']) for s in state['optimizer']['state'].values()}!={meta['effective_updates']}:
        raise ValueError('Parent optimizer step mismatch')
    master=spec['precision']=='master'
    if not master and 'precision' in state['optimizer']:
        raise ValueError('Refuse loss of saved master state')
    opt=FP32MasterAdamW(model.named_parameters(),allow_native_transition='precision' not in state['optimizer']) if master else torch.optim.AdamW(model.parameters(),lr=1e-5)
    opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['rng'])
    torch.cuda.set_rng_state(state['cuda_rng'])
    assert torch.equal(torch.get_rng_state(),state['rng']) and torch.equal(torch.cuda.get_rng_state(),state['cuda_rng'])
    del state
    torch.cuda.reset_peak_memory_stats()
    signature=dict(parent_sig,native_trainer=sha(args.native/'train.py'),trainer=sha(Path(__file__)),
                   pool=sha(args.pool),plan=sha(args.plan),precision=spec['precision'],group_size=2,
                   groups_per_prompt=4,question_batch=2,training_reward=sha(Path(__file__).with_name('reward_scoped.py')))
    native.write_json(args.output/'preflight.json',dict(parent=str(ck),parent_sha=spec['parent_sha256'],
                      device=torch.cuda.get_device_name(),signature=signature,initial_step=meta['effective_updates'],**info))
    pending=[]
    start=time.monotonic()
    step=meta['effective_updates']
    counts=Counter(meta['counters'])
    last_saved=None
    for attempt,row in enumerate(tail,meta['attempt']+1):
        model.eval()
        prompt=native.prompt_ids(tok,template,row['problem'])
        if len(prompt)+512>9012:
            raise ValueError('Training prompt exceeds protocol')
        runs=native.sample_group(model,prompt,8,512,.8,.9)
        old, rewards=[],[]
        for lane,ids in enumerate(runs):
            natural=ids[-1] in native.STOPS
            finish='stop' if natural else 'length'
            text=tok.decode(ids[:-1] if natural else ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            category,value=outcome(text,row['canonical_answer'],finish,question=row['problem'],target_unit=row.get('target_unit'))
            old_category,old_value=old_reward(text,row['canonical_answer'],finish)
            if value not in (None,0.,1.):
                raise ValueError('Unexpected outcome')
            old.append(old_value)
            rewards.append(value)
            native.append(args.output/'rollouts.jsonl',dict(attempt=attempt,policy_update=step,lane=lane,group=lane//2,
                       question_id=row['question_id'],canonical_question_id=row['canonical_question_id'],source_id=row['source_id'],
                       relation=row['relation'],raw_completion=text,prompt_token_ids=prompt,completion_token_ids=ids,
                       finish=finish,reward=value,category=category,legacy_reward=old_value,legacy_category=old_category))
        pairs=contributing_pairs(rewards)
        counts['tokens']+=sum(map(len,runs))
        if pairs:
            pending.append((row,prompt,runs,pairs,rewards))
        native.append(args.output/'groups.jsonl',dict(attempt=attempt,step_before=step,canonical=row['canonical_question_id'],
                      source=row['source_id'],relation=row['relation'],pairs=pairs,old_rewards=old,rewards=rewards,
                      tokens=sum(map(len,runs)),truncated=sum(r[-1] not in native.STOPS for r in runs)))
        if pending and (len(pending)==2 or attempt==len(rows)):
            learning=take_step(model,opt,pending,native)
            step+=1
            if {int(s['step']) for s in opt.state.values()} != {step}:
                raise RuntimeError('Optimizer state failed post-step check')
            native.append(args.output/'updates.jsonl',dict(step=step,attempt=attempt,**learning))
            counts['complete_pair_optimizer_updates']+=1
            pending.clear()
            print(f'attempt={attempt} effective={step} gradient={learning["grad_norm"]:.5f}',flush=True)
            if step-meta['effective_updates'] in (2,5,10,20,35,50) or step%20==0:
                native.save_checkpoint(model,opt,SimpleNamespace(output=args.output,model=args.base),attempt,step,counts,str(ck),signature)
                last_saved=attempt
    assert not pending
    if last_saved != len(rows):
        native.save_checkpoint(model,opt,SimpleNamespace(output=args.output,model=args.base),len(rows),step,counts,str(ck),signature)
    native.write_json(args.output/'complete.json',dict(first_attempt=meta['attempt']+1,attempts=len(rows),
             initial_step=meta['effective_updates'],effective_updates=step,new_optimizer_steps=step-meta['effective_updates'],
             wall_seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),counters=dict(counts)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('native','base','parent','parent-pool','pool','output','plan'):
        parser.add_argument('--'+key,required=True,type=Path)
    train(parser.parse_args())
