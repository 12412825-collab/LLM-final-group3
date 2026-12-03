"""Map the assigned Hugging Face checkpoint to Raschka's Qwen3 and back."""
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from upstream_core import QWEN_CONFIG_06_B, Qwen3Model, sequence_logprob


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def parameter_map(layers):
    names = {'tok_emb.weight': 'model.embed_tokens.weight', 'out_head.weight': 'lm_head.weight',
             'final_norm.scale': 'model.norm.weight'}
    per_block = {'norm1.scale': 'input_layernorm.weight', 'norm2.scale': 'post_attention_layernorm.weight',
                 'att.W_query.weight': 'self_attn.q_proj.weight', 'att.W_key.weight': 'self_attn.k_proj.weight',
                 'att.W_value.weight': 'self_attn.v_proj.weight', 'att.out_proj.weight': 'self_attn.o_proj.weight',
                 'att.q_norm.scale': 'self_attn.q_norm.weight', 'att.k_norm.scale': 'self_attn.k_norm.weight',
                 'ff.fc1.weight': 'mlp.gate_proj.weight', 'ff.fc2.weight': 'mlp.up_proj.weight',
                 'ff.fc3.weight': 'mlp.down_proj.weight'}
    for i in range(layers):
        for author, hf in per_block.items():
            names[f'trf_blocks.{i}.{author}'] = f'model.layers.{i}.{hf}'
    return names


def prompt_ids(tok, template, question):
    text = tok.apply_chat_template([{'role': 'user', 'content': question}], chat_template=template,
                                   tokenize=False, add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False)


def load_policy(model_dir, approved_base, device, check_scores=True):
    cfg = AutoConfig.from_pretrained(approved_base, local_files_only=True)
    required = {'model_type': 'qwen3', 'vocab_size': 151936, 'hidden_size': 1024, 'num_hidden_layers': 28,
                'num_attention_heads': 16, 'num_key_value_heads': 8, 'intermediate_size': 3072,
                'head_dim': 128, 'rms_norm_eps': 1e-6, 'tie_word_embeddings': True}
    if any(getattr(cfg,k,None) != v for k,v in required.items()):
        raise ValueError("Course checkpoint architecture differs from the supported Qwen3-0.6B-Base")
    theta = getattr(cfg,'rope_theta',None) or (getattr(cfg,'rope_parameters',None) or {}).get('rope_theta')
    if theta != QWEN_CONFIG_06_B['rope_base']:
        raise ValueError("Unexpected rotary embedding base")
    tok = AutoTokenizer.from_pretrained(approved_base, local_files_only=True)
    template = (approved_base/'chat_template.jinja').read_text('utf-8-sig')
    ids = prompt_ids(tok,template,'Evaluate 2 + 3.')
    rendered = tok.apply_chat_template([{'role':'user','content':'Evaluate 2 + 3.'}],
                                       chat_template=template,tokenize=False,add_generation_prompt=True)
    assert ids == tok.backend_tokenizer.encode(rendered,add_special_tokens=False).ids
    # Retain checkpoint normalization parameters in FP32 if present after an update.
    from safetensors import safe_open
    names = parameter_map(cfg.num_hidden_layers)
    model = Qwen3Model(QWEN_CONFIG_06_B.copy())
    model.out_head.weight = model.tok_emb.weight
    params = dict(model.named_parameters(remove_duplicate=False))
    assert set(names) == set(params)
    with safe_open(model_dir/'model.safetensors', framework='pt', device='cpu') as f:
        fileset = set(f.keys())
        assert fileset == set(names.values()) - {'lm_head.weight'} or fileset == set(names.values())
        for author,name in names.items():
            if name == 'lm_head.weight':
                if name in fileset:
                    assert torch.equal(f.get_tensor(name), f.get_tensor('model.embed_tokens.weight'))
                continue
            tensor = f.get_tensor(name)
            assert params[author].shape == tensor.shape
            with torch.no_grad():
                params[author].copy_(tensor)
    model.to(device)
    assert model.out_head.weight is model.tok_emb.weight
    info = dict(architecture=required,rope_theta=theta,mapped_keys=len(names),
                parameters=sum(t.numel() for t in model.parameters()),probe_ids=ids,
                parameter_dtype_counts={str(dt):sum(p.numel() for p in model.parameters() if p.dtype==dt)
                                        for dt in {p.dtype for p in model.parameters()}})
    if check_scores:
        hf = AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,
                                                   dtype=torch.bfloat16,attn_implementation='eager').to(device)
        model.eval()
        hf.eval()
        with torch.no_grad():
            tokens=torch.tensor(ids,device=device)
            native=model(tokens[None])[0,-1].float()
            reference=hf(tokens[None],use_cache=False).logits[0,-1].float()
            ref_probs=reference.softmax(-1)
            kl=(ref_probs*(reference.log_softmax(-1)-native.log_softmax(-1))).sum().item()
            continuation=torch.tensor(tok.encode('5\n',add_special_tokens=False),device=device)
            seq=torch.cat([tokens,continuation])
            hf_logits=hf(seq[None],use_cache=False).logits[0].float()
            ref_lp=hf_logits[len(ids)-1:-1].log_softmax(-1).gather(-1,continuation[:,None]).sum()
            ours_lp=sequence_logprob(model,seq,len(ids))
            info.update(hf_first=reference.argmax().item(),author_first=native.argmax().item(),
                        kl_hf_to_author=kl,max_abs_logits=(reference-native).abs().max().item(),
                        hf_seq_logprob=ref_lp.item(),author_seq_logprob=ours_lp.item(),
                        abs_logprob_per_token=(ref_lp-ours_lp).abs().item()/len(continuation))
            if not (abs(kl)<0.015 and info['abs_logprob_per_token']<0.3):
                raise ValueError(f"Static checkpoint parity failed: {info}")
        del hf
        torch.cuda.empty_cache()
    return model,tok,template,info


def export_hf(model, base, output):
    output.mkdir()
    names = parameter_map(model.cfg['n_layers'])
    tensors = {names[k]:p.detach().cpu().contiguous() for k,p in model.named_parameters()}
    assert 'lm_head.weight' not in tensors and model.out_head.weight is model.tok_emb.weight
    save_file(tensors,str(output/'model.safetensors'),metadata={'format':'pt'})
    for name in ('config.json','generation_config.json','tokenizer.json','tokenizer_config.json',
                 'chat_template.jinja','special_tokens_map.json','merges.txt','vocab.json','added_tokens.json'):
        if (base/name).is_file():
            shutil.copyfile(base/name,output/name)
