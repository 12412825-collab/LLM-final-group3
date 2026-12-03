"""Independent-process author/HF export check on two fixed, non-course prompts."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bridge import digest, load_policy, prompt_ids, write_json


PROBES = (
    'Count in order from six to twelve, separating the numbers by commas.',
    'A made-up arithmetic check: add seventeen and four. Write the operation and its result.',
)
MAX_NEW_TOKENS = 12
STOPS = {151643, 151645}


def json_read(path):
    return json.loads(path.read_bytes())


def run_worker(args):
    model_dir = args.checkpoint / 'model'
    if args.worker == 'author':
        model, tokenizer, template, _ = load_policy(model_dir, args.base, args.device, check_scores=False)

        def logits(ids):
            return model(ids)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                      dtype=torch.bfloat16, attn_implementation='eager')
        model.to(args.device)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        template = (model_dir / 'chat_template.jinja').read_text('utf-8-sig')

        def logits(ids):
            return model(ids, use_cache=False).logits

    model.eval()
    author_rows = json_read(args.reference)['probes'] if args.reference else None
    records = []
    with torch.inference_mode():
        for index, question in enumerate(PROBES):
            prompt = prompt_ids(tokenizer, template, question)
            generated = []
            for _ in range(MAX_NEW_TOKENS):
                ids = torch.tensor([prompt + generated], device=args.device)
                token = int(logits(ids)[0, -1].argmax())
                generated.append(token)
                if token in STOPS:
                    break
            reference_ids = generated if author_rows is None else author_rows[index]['greedy_ids']
            # Both processes score identical raw tokens even when free-running argmaxes diverge.
            ids = torch.tensor([prompt + reference_ids], device=args.device)
            raw = logits(ids)[0, len(prompt)-1:-1].float()
            target = ids[0, len(prompt):]
            logp = raw.log_softmax(-1).gather(-1, target[:, None]).flatten().tolist()
            records.append(dict(prompt_ids=prompt, greedy_ids=generated, score_ids=reference_ids,
                                logprob=logp, first_argmax=int(raw[0].argmax()),
                                natural_stop=generated[-1] in STOPS))
    write_json(args.output, dict(pid=os.getpid(), backend=args.worker, probes=records))


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.device == 'cuda' and (not torch.cuda.is_available() or '5090' not in torch.cuda.get_device_name()):
        raise RuntimeError('Designated course GPU unavailable')
    model_dir = args.checkpoint / 'model'
    manifest = json_read(args.checkpoint / 'manifest.json')
    weight_sha = digest(model_dir / 'model.safetensors')
    if weight_sha != args.expected_model_sha256 or weight_sha != manifest['model_sha256']:
        raise ValueError('Model SHA-256 differs from the checkpoint receipt or pinned candidate')
    if digest(args.base / 'model.safetensors') != manifest['signature']['base']:
        raise ValueError('Base model differs from training')
    assets = {}
    for source in model_dir.iterdir():
        if source.name == 'model.safetensors':
            continue
        pin = digest(source)
        if pin != digest(args.base / source.name):
            raise ValueError(f'Exported asset differs from course base: {source.name}')
        assets[source.name] = pin
    if not {'config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja'} <= assets.keys():
        raise ValueError('An exported configuration or tokenizer asset is missing')
    if assets['chat_template.jinja'] != manifest['signature']['template']:
        raise ValueError('Template differs from training')

    with tempfile.TemporaryDirectory() as work:
        scratch = Path(work)
        for worker in ('author', 'hf'):
            cmd = [sys.executable, '-B', str(Path(__file__).resolve()), '--checkpoint', str(args.checkpoint),
                   '--base', str(args.base), '--expected-model-sha256', weight_sha, '--device', args.device,
                   '--worker', worker, '--output', str(scratch / f'{worker}.json')]
            if worker == 'hf':
                cmd.extend(['--reference', str(scratch / 'author.json')])
            subprocess.run(cmd, check=True)
        author = json_read(scratch/'author.json')
        hf = json_read(scratch/'hf.json')
    comparison = []
    for a, h in zip(author['probes'], hf['probes'], strict=True):
        if a['prompt_ids'] != h['prompt_ids'] or a['score_ids'] != h['score_ids']:
            raise ValueError('Tokenized prompts or scored native IDs differ')
        differences = [abs(x-y) for x,y in zip(a['logprob'], h['logprob'], strict=True)]
        comparison.append(dict(first_token_equal=a['first_argmax']==h['first_argmax'],
                               same_free_generation=a['greedy_ids']==h['greedy_ids'],
                               max_abs_token_logp=max(differences),
                               mean_abs_token_logp=sum(differences)/len(differences)))
    generated_several = all(any(len(p['greedy_ids'])>=3 for p in backend['probes']) for backend in (author,hf))
    passed = generated_several and all(c['first_token_equal'] and math.isfinite(c['mean_abs_token_logp'])
                                       and c['mean_abs_token_logp'] < .3 for c in comparison)
    write_json(args.output, dict(status='PASS' if passed else 'CHECK', model_sha256=weight_sha,
               model_bytes=(model_dir/'model.safetensors').stat().st_size, base_sha256=manifest['signature']['base'],
               checkpoint_manifest_sha256=digest(args.checkpoint/'manifest.json'), expected_assets=assets,
               device=args.device, checkpoint_attempt=manifest['attempt'], effective_updates=manifest['effective_updates'],
               prompts=PROBES, max_new_tokens=MAX_NEW_TOKENS, author=author, hf=hf, comparisons=comparison))
    if not passed:
        raise RuntimeError('Free generation or cross-engine log probability failed the declared check')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('checkpoint','base','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--expected-model-sha256', required=True)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--worker', choices=['author','hf'], help=argparse.SUPPRESS)
    parser.add_argument('--reference', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    run_worker(args) if args.worker else run(args)
