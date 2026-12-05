"""Use stock Hugging Face trainers. All policy loss, sampling, accumulation and AdamW are upstream."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import importlib.metadata as md
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

HERE=Path(os.environ['STA324_RUNSPACE']).resolve()
BASE=Path(os.environ['STA324_BASE']).resolve()
STOP={151643,151645}
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'raschka_nokl'))
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM,AutoTokenizer,TrainerCallback,set_seed
from trl import GRPOTrainer,GRPOConfig,SFTTrainer,SFTConfig
from math_verify import parse,verify,LatexExtractionConfig
import reward_scoped, reward_recovery, reward_expansion

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,default=str)
def append(path,obj):
    with path.open('a') as f:f.write(json.dumps(obj,default=str)+'\n')
def load(name,manifest):
    path=HERE/(name+'.jsonl')
    if sha(path)!=manifest['files'][name]['sha']:raise ValueError(name)
    return [json.loads(i) for i in path.read_bytes().splitlines()]
def rendered(tok,q):
    return tok.apply_chat_template([dict(role='user',content=q)],tokenize=False,add_generation_prompt=True)
def exact_tex(x):
    a=Fraction(x)
    return str(a.numerator) if a.denominator==1 else r'\frac{'+str(a.numerator)+'}{'+str(a.denominator)+'}'
def verdict(text,gold,question,unit,finish):
    if finish!='stop':return None,'truncated'
    category,old=reward_scoped.outcome(text,gold,'stop',question=question,target_unit=unit)
    if old is None:return None,category
    boxes=reward_expansion.declarations(text)
    if not boxes:return None,'no_unique_math_claim'
    try:
        numeric=reward_recovery.scalar_unit(boxes[-1][2],unit)
        if numeric is None:return None,'unsupported_scalar'
        # Scope, declared units and conflict handling are frozen by the upstream course-side adapter.
        # Parse only the already bound final scalar; both exact rational arithmetic and Math-Verify must agree.
        def parsed(x):
            return parse(r'\boxed{'+exact_tex(x)+'}',extraction_config=[LatexExtractionConfig()],fallback_mode='no_fallback')
        a,b=parsed(gold),parsed(numeric)
        if not a or not b:return None,'math_verify_unknown'
        match=verify(a,b,float_rounding=12,numeric_precision=30,strict=True,raise_on_error=True)
        if bool(match)!=(Fraction(gold)==numeric) or bool(match)!=bool(old): return None,'verifier_disagreement'
        return float(match),'correct' if match else 'mathematical_error'
    except (ValueError,TypeError,ArithmeticError,TimeoutError):return None,'math_verify_unknown'

class Monitor(TrainerCallback):
    def __init__(self,out,model):
        self.out=out
        self.probe=next(p for n,p in model.named_parameters() if 'q_proj.weight' in n)
    def on_step_begin(self,args,state,control,**kwargs):
        self.before=self.probe.detach().clone()
    def on_pre_optimizer_step(self,args,state,control,model,**kwargs):
        norms=[p.grad.detach().norm().float() for p in model.parameters() if p.grad is not None]
        self.grad=float(torch.stack(norms).norm()) if norms else 0
        if not math.isfinite(self.grad):raise FloatingPointError('Nonfinite gradient')
    def on_step_end(self,args,state,control,optimizer,**kwargs):
        d=float((self.probe-self.before).detach().float().norm())
        if not math.isfinite(d):raise FloatingPointError('Nonfinite weight')
        append(self.out/'updates.jsonl',dict(step=state.global_step,grad_after_clipping=self.grad,
            q_parameter_delta_l2=d,learning_rate=optimizer.param_groups[0]['lr'],peak_bytes=torch.cuda.max_memory_allocated()))
    def on_log(self,args,state,control,logs,**kwargs):
        append(self.out/'curve.jsonl',dict(step=state.global_step,**{k:v for k,v in logs.items() if isinstance(v,(int,float))}))

def main(args):
    mode=args.mode;out=HERE/args.run
    out.mkdir(mode=0o700,exist_ok=False)
    m=json.loads((HERE/'release.json').read_bytes());set_seed(32405)
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    tok.chat_template=(BASE/'chat_template.jinja').read_text('utf-8-sig')
    tok.padding_side='left' if mode=='grpo' else 'right'
    initial = args.initial_sft_model or BASE
    if mode != 'sft' and args.initial_sft_model is not None:
        raise ValueError('A continuation checkpoint is supported for SFT only')
    if sha(initial/'chat_template.jinja') != sha(BASE/'chat_template.jinja'):
        raise ValueError('Continuation template differs from the course Base')
    model=AutoModelForCausalLM.from_pretrained(initial,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa')
    model.generation_config.eos_token_id=sorted(STOP)
    assert all(p.requires_grad and p.dtype==torch.float32 for p in model.parameters())
    cls=GRPOTrainer if mode=='grpo' else SFTTrainer
    upstream='480dde905c9137898819b27b6c2c6f9be9f34046'
    expected='3534b1ee3829cc753c6b0c9d8a1f1a6715120f0672e3ba242dd31afbaf499e75' if mode=='grpo' else '8736bd75cf49cccdbf6ad979ffa65f007fdb71b560f7a5c1fcf7fbe2c35f75bd'
    assert md.version('trl')=='1.18.0' and sha(Path(inspect.getsourcefile(cls)))==expected
    common=dict(output_dir=str(out/'checkpoints'),bf16=True,fp16=False,learning_rate=1e-6 if mode=='grpo' else args.sft_learning_rate,
        optim='adamw_torch_fused',weight_decay=0.,lr_scheduler_type='linear',warmup_steps=3 if mode=='grpo' else args.sft_warmup_steps,
        num_train_epochs=1,max_grad_norm=1.,seed=32405,data_seed=32405,logging_steps=1,save_strategy='steps',
        save_steps=25 if mode=='grpo' else args.sft_save_steps,save_total_limit=3,report_to='none',gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False},disable_tqdm=True,dataloader_num_workers=0)
    observer=Monitor(out,model)
    if mode=='grpo':
        rs=load('train',m)
        for sample,gold,status in [(r'The answer is \boxed{3/2}.','1.5',1.),(r'The answer is \boxed{3}.','2',0.),
             ('working','2',None),(r'The answer is \boxed{2}. New question: 1+1?','2',None)]:
            got=verdict(sample,gold,'What is the answer?','', 'stop')[0]
            if got!=status:raise ValueError(('reward fixture',status,got))
        def math_reward(prompts,completions,completion_ids,canonical,source,relation,question,gold,unit,trainer_state,**kwargs):
            decisions=[]
            for i,ids in enumerate(completion_ids):
                natural=bool(ids and ids[-1] in STOP)
                text=tok.decode(ids[:-1] if natural else ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                result,category=verdict(text,gold[i],question[i],unit[i],'stop' if natural else 'length')
                decisions.append(result)
                append(out/'trajectories.jsonl',dict(batch=trainer_state.global_step,canonical=canonical[i],source=source[i],relation=relation[i],
                    reward=result,category=category,natural=natural,tokens=len(ids),ids=ids,completion=text))
            return decisions
        ds=Dataset.from_list([dict(**r,prompt=rendered(tok,r['question'])) for r in rs])
        config=GRPOConfig(**common,per_device_train_batch_size=4,gradient_accumulation_steps=5*args.group_size//4,num_generations=args.group_size,
            generation_batch_size=5*args.group_size,max_completion_length=512,temperature=0.8,top_p=1.0,beta=0.0,loss_type='grpo',
            num_iterations=1,epsilon=0.2,scale_rewards='group',remove_unused_columns=False,use_vllm=not args.hf_generation,
            vllm_mode='colocate',vllm_gpu_memory_utilization=0.27,vllm_max_model_length=1536,
            generation_kwargs={'stop_token_ids':sorted(STOP)} if not args.hf_generation else None)
        trainer=GRPOTrainer(model=model,args=config,reward_funcs=math_reward,train_dataset=ds,processing_class=tok,callbacks=[observer])
    else:
        rs=load('supervised',m);examples=[];nt=0
        for r in rs:
            prompt=rendered(tok,r['question']);reason=r['rationale'].strip()
            completion=reason if r'\boxed{' in reason else reason+'\n'+r'\boxed{'+str(r['gold'])+'}'
            promptids=tok.encode(prompt,add_special_tokens=False)
            compids=tok.encode(completion,add_special_tokens=False)+[args.sft_end_token]
            assert len(promptids)+len(compids)<=2048
            examples.append(dict(input_ids=promptids+compids,labels=[-100]*len(promptids)+compids,completion_mask=[0]*len(promptids)+[1]*len(compids)))
            nt+=len(compids)
        write(out/'label-receipt.json',dict(rows=len(rs),supervised_tokens=nt,prompt_masked=True,termination=args.sft_end_token))
        ds=Dataset.from_list(examples)
        config=SFTConfig(**common,per_device_train_batch_size=2,gradient_accumulation_steps=4,packing=False,
            max_length=2048,completion_only_loss=True,dataset_kwargs={'skip_prepare_dataset':True},remove_unused_columns=False)
        trainer=SFTTrainer(model=model,args=config,train_dataset=ds,processing_class=tok,callbacks=[observer])
        mini=trainer.data_collator([examples[0],examples[-1]])
        for mask, labels in zip(mini['attention_mask'], mini['labels'], strict=True):
            if labels[mask.bool()][-1].item() != args.sft_end_token:
                raise ValueError('The final unpadded response token lost its target label')
        assert int((mini['labels']!=-100).sum())==sum(sum(examples[i]['completion_mask']) for i in (0,-1))
    write(out/'config.json',config.to_dict())
    write(out/'runtime.json',dict(command=sys.argv,upstream=upstream,framework_class=cls.__module__+'.'+cls.__name__,source_sha=expected,
        code_sha=sha(Path(__file__)),manifest_sha=sha(HERE/'release.json'),model_sha=sha(initial/'model.safetensors'),template_sha=sha(BASE/'chat_template.jinja'),
        versions={n:md.version(n) for n in ('trl','transformers','torch','math-verify','accelerate','vllm')},
        optimizer='fresh torch AdamW',param_elements=sum(p.numel() for p in model.parameters()),device=torch.cuda.get_device_name()))
    start=time.monotonic();trainer.train()
    inner=getattr(trainer.optimizer,'optimizer',trainer.optimizer);moments=Counter(str(s['exp_avg'].dtype) for s in inner.state.values() if 'exp_avg' in s)
    assert moments and set(moments)=={'torch.float32'}
    dest=out/'model'
    model=trainer.accelerator.unwrap_model(trainer.model)
    model.to(device='cpu',dtype=torch.bfloat16)
    model.save_pretrained(dest);tok.save_pretrained(dest)
    (dest/'chat_template.jinja').write_bytes((BASE/'chat_template.jinja').read_bytes())
    write(out/'complete.json',dict(steps=trainer.state.global_step,metrics=trainer.state.log_history[-1],weights=sha(dest/'model.safetensors'),
        moments=moments,training_seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['grpo','sft']);p.add_argument('run');p.add_argument('--hf-generation',action='store_true')
    p.add_argument('--group-size', type=int, choices=[4, 8], default=4)
    p.add_argument('--sft-end-token',type=int,choices=[151643,151645],default=151645)
    p.add_argument('--initial-sft-model',type=Path)
    p.add_argument('--sft-learning-rate',type=float,default=5e-6)
    p.add_argument('--sft-warmup-steps',type=int,default=1)
    p.add_argument('--sft-save-steps',type=int,default=12)
    main(p.parse_args())
