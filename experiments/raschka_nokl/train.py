# Copyright (c) 2025-2026 Sebastian Raschka, Apache-2.0. See LICENSE-RASCHKA.
# Adapted for the STA324 course model, template, data, reward, checkpointing and telemetry.
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time
import uuid

import torch
from bridge import digest, export_hf, load_policy, prompt_ids, write_json
from reward import outcome
from upstream_core import KVCache, sequence_logprob, top_p_filter


STOPS = (151643, 151645)


def append(path, item):
    with path.open('a', encoding='utf8') as f:
        f.write(json.dumps(item,allow_nan=False,ensure_ascii=False)+'\n')
        f.flush()


@torch.no_grad()
def sample_group(model, prompt, n, limit, temperature, top_p):
    """Chapter 6 batched KV sampler; trim each row through its first course stop."""
    ids = torch.tensor(prompt,device='cuda',dtype=torch.long)
    cache = KVCache(model.cfg['n_layers'])
    model.reset_kv_cache()
    logits = model(ids[None].expand(n,-1),cache=cache)[:,-1]
    finished = torch.zeros(n,device='cuda',dtype=torch.bool)
    generated = []
    for i in range(limit):
        probabilities = torch.softmax(logits/temperature,dim=-1)
        sampled = torch.multinomial(top_p_filter(probabilities,top_p),num_samples=1)
        sampled = torch.where(finished[:,None],STOPS[0],sampled)
        generated.append(sampled)
        token = sampled.squeeze(1)
        finished |= (token==STOPS[0]) | (token==STOPS[1])
        if finished.all().item():
            break
        if i+1<limit:
            logits = model(sampled,cache=cache)[:,-1]
    rows = []
    for row in torch.cat(generated,dim=1).tolist():
        end = next((j for j,v in enumerate(row,1) if v in STOPS),len(row))
        rows.append(row[:end])
    return rows


def advantages_for(rewards):
    return (rewards - rewards.mean()) / (rewards.std() + 1e-4)


def update(model, optimizer, prompt, trajectories, rewards):
    """Sequential backward is the derivative of the arithmetic mean of G sequence terms."""
    adv=advantages_for(torch.tensor(rewards,device='cuda',dtype=torch.float32))
    optimizer.zero_grad(set_to_none=True)
    model.train()
    losses=[]
    logps=[]
    for a,response in zip(adv,trajectories,strict=True):
        seq=torch.tensor(prompt+response,device='cuda',dtype=torch.long)
        lp=sequence_logprob(model,seq,len(prompt))
        loss=-(a.detach()*lp)/len(rewards)
        loss.backward()
        losses.append(loss.item())
        logps.append(lp.detach().item())
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True).item()
    if not (grad>0 and all(math.isfinite(v) for v in losses)):
        raise FloatingPointError("No finite nonzero gradient in a complete mixed group")
    # The fixed projection is a parameter-update witness, not the full-model norm.
    probe=model.trf_blocks[0].att.W_query.weight
    before=probe.detach().clone()
    optimizer.step()
    delta=probe.detach().float().sub(before.float())
    norm=torch.linalg.vector_norm(delta).item()
    if not math.isfinite(norm) or norm<=0:
        raise FloatingPointError("An optimizer call failed the fixed parameter-change audit")
    stats=dict(loss=sum(losses),advantages=adv.tolist(),sequence_logprobs=logps,
               grad_norm=grad,delta_l2_probe=norm,changed_values_probe=torch.count_nonzero(delta).item(),
               parameter_probe='trf_blocks.0.att.W_query.weight',
               optimizer_state_dtypes=sorted({str(v.dtype) for d in optimizer.state.values()
                                              for v in d.values() if isinstance(v,torch.Tensor)}))
    optimizer.zero_grad(set_to_none=True)
    return stats


def save_checkpoint(model,optimizer,args,attempt,effective,counters,previous,signature):
    parent=args.output/'checkpoints'
    final=parent/f'attempt-{attempt:06d}'
    writing=parent/f'.incomplete-{uuid.uuid4().hex}'
    writing.mkdir()
    export_hf(model,args.model,writing/'model')
    torch.save(dict(optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state()),writing/'resume.pt')
    write_json(writing/'manifest.json',dict(attempt=attempt,effective_updates=effective,
               counters=dict(counters),previous=previous,signature=signature,
               model_sha256=digest(writing/'model/model.safetensors'),resume_sha256=digest(writing/'resume.pt')))
    writing.rename(final)
    print(f'checkpoint {final.name} effective={effective}',flush=True)


def run(args):
    os.umask(0o077)
    if not torch.cuda.is_available() or '5090' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Designated course GPU unavailable')
    signatures={'base':digest(args.model/'model.safetensors'),'template':digest(args.model/'chat_template.jinja'),
                'pool':digest(args.pool),'reward':digest(Path(__file__).with_name('reward.py')),
                'trainer':digest(Path(__file__)),'bridge':digest(Path(__file__).with_name('bridge.py')),
                'upstream_core':digest(Path(__file__).with_name('upstream_core.py')),
                'num_rollouts':8,'max_new_tokens':512,'temperature':.8,'top_p':.9,'lr':1e-5,'seed':42,
                'upstream':'4a43236459670b92989a5771a9ca31c506ab0c9c'}
    assert (signatures['base'],signatures['template'],signatures['pool']) == (
        args.model_sha256,args.template_sha256,args.pool_sha256)
    rows=[json.loads(line) for line in args.pool.read_bytes().splitlines()]
    assert rows and all(r['split']=='train' for r in rows)
    assert len({r['canonical_question_id'] for r in rows})==len(rows)
    if args.attempts>len(rows):
        raise ValueError('Supply a long enough frozen, distinct-question queue')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'checkpoints').mkdir()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    checkpoint=args.resume
    initial=0
    effective=0
    counters=Counter()
    if checkpoint:
        meta=json.loads((checkpoint/'manifest.json').read_bytes())
        assert meta['signature']==signatures
        assert digest(checkpoint/'model/model.safetensors')==meta['model_sha256']
        assert digest(checkpoint/'resume.pt')==meta['resume_sha256']
        initial,effective=meta['attempt'],meta['effective_updates']
        counters.update(meta['counters'])
        if initial>=args.attempts:
            raise ValueError('Requested interval already complete')
    model,tok,template,info=load_policy(checkpoint/'model' if checkpoint else args.model,args.model,'cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
    if checkpoint:
        saved=torch.load(checkpoint/'resume.pt',map_location='cpu',weights_only=True)
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        del saved
    torch.cuda.reset_peak_memory_stats()
    write_json(args.output/'preflight.json',dict(**info,signature=signatures,
               initial_attempt=initial,initial_effective_updates=effective,step_zero_model=str(args.model),
               gpu=torch.cuda.get_device_name(0),torch=torch.__version__,prompt='course template, unchanged user problem',
               unknown='skip entire group',uniform='skip backward and optimizer',
               stop_ids=STOPS,checkpoint_axis='attempts',resume_parent=str(checkpoint) if checkpoint else None))
    started=time.perf_counter()
    for i in range(initial,args.attempts):
        group_start=time.perf_counter()
        r=rows[i]
        prompt=prompt_ids(tok,template,r['problem'])
        if len(prompt)+512>9012:
            raise ValueError("Question exceeds course context")
        model.eval()
        responses=sample_group(model,prompt,8,512,.8,.9)
        rewards=[]
        categories=Counter()
        for j,seq in enumerate(responses):
            stopped=seq[-1] in STOPS
            # Preserve role/special tokens inside content; strip only generated terminal stop for grading.
            content=tok.decode(seq[:-1] if stopped else seq,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            finish='stop' if stopped else 'length'
            tag,reward=outcome(content,r['canonical_answer'],finish)
            if reward not in (None,0.,1.):
                raise ValueError('Unexpected reward')
            rewards.append(reward)
            categories[tag]+=1
            append(args.output/'rollouts.jsonl',dict(attempt=i+1,policy_update=effective,
                   question_id=r['question_id'],canonical_question_id=r['canonical_question_id'],source_id=r['source_id'],
                   rollout=j,prompt_token_ids=prompt,completion_token_ids=seq,raw_completion=content,
                   finish=finish,stop_id=seq[-1] if stopped else None,reward=reward,category=tag))
        previous=effective
        update_info={}
        if None in rewards:
            status='unknown_group'
        elif len(set(rewards))==1:
            status='all_correct' if rewards[0]==1 else 'all_zero'
        else:
            status='mixed_update'
            update_info=update(model,optimizer,prompt,responses,rewards)
            effective+=1
        counters[status]+=1
        tokens=sum(map(len,responses))
        counters['tokens']+=tokens
        seconds=time.perf_counter()-group_start
        record=dict(attempt=i+1,question_id=r['question_id'],canonical_question_id=r['canonical_question_id'],
                    source_id=r['source_id'],status=status,rewards=rewards,reward_classes=dict(categories),
                    optimizer_steps=effective,effective_updates=effective,tokens=tokens,seconds=seconds,
                    tokens_per_second=tokens/seconds,completion_lengths=list(map(len,responses)),
                    truncated=sum(seq[-1] not in STOPS for seq in responses),
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(),**update_info)
        append(args.output/'group.jsonl',record)
        print(f"attempt={i+1} effective={effective} status={status} tokens={tokens}",flush=True)
        if (i+1 in (10,25,50,75,100,args.attempts)) or (previous==0 and effective==1):
            save_checkpoint(model,optimizer,args,i+1,effective,counters,
                            str(checkpoint) if checkpoint else None,signatures)
    write_json(args.output/'complete.json',dict(attempts=args.attempts,effective_updates=effective,
               optimizer_steps=effective,counters=dict(counters),wall_seconds=time.perf_counter()-started,
               peak_gpu_bytes=torch.cuda.max_memory_allocated(),first_attempt=initial+1))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('model','pool','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('model-sha256','template-sha256','pool-sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--attempts',type=int,default=50)
    parser.add_argument('--resume',type=Path)
    run(parser.parse_args())
