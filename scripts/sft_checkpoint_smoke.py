"""Exercise PEFT save and independent reload using only synthetic CPU tensors."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def fingerprint(torch, model, input_ids):
    model.eval()
    with torch.inference_mode():
        return model(input_ids=input_ids).logits[0, -1].float()


def run(mode, output):
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, Qwen3Config

    torch.set_num_threads(1)
    input_ids = torch.tensor([[1, 4, 9, 12, 2]])
    base_dir = output / "toy_base"
    adapter_dir = output / "toy_adapter"
    if mode == "reload":
        base = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True, use_safetensors=True)
        model = PeftModel.from_pretrained(base, adapter_dir, local_files_only=True)
        expected = torch.tensor(json.loads((output / "expected_logits.json").read_text(encoding="utf-8")))
        torch.testing.assert_close(fingerprint(torch, model, input_ids), expected, atol=1e-6, rtol=1e-5)
        print("TOY / NOT OFFICIAL: fresh CPU process reloaded PEFT adapter and reproduced logits.")
        return

    profile = Path(__file__).resolve().parents[1] / "config" / "sft.phase1.json"
    settings = json.loads(profile.read_text(encoding="utf-8"))
    torch.manual_seed(settings["seed"])
    output.mkdir(parents=True, exist_ok=False)
    configuration = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                               max_position_embeddings=32, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    base = AutoModelForCausalLM.from_config(configuration)
    base.save_pretrained(base_dir, safe_serialization=True)
    lora = settings["lora"]
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=lora["rank"], lora_alpha=lora["alpha"],
                                           lora_dropout=lora["dropout"], target_modules=lora["target_modules"]))
    before = fingerprint(torch, model, input_ids)
    model.train()
    labels = torch.tensor([[-100, -100, 9, 12, 2]])
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad),
                                  lr=settings["short_run"]["learning_rate"])
    loss = model(input_ids=input_ids, labels=labels).loss
    if not torch.isfinite(loss):
        raise RuntimeError("synthetic loss was non-finite")
    loss.backward()
    optimizer.step()
    after = fingerprint(torch, model, input_ids)
    if torch.equal(before, after):
        raise RuntimeError("synthetic update left logits unchanged")
    model.save_pretrained(adapter_dir, safe_serialization=True)
    (output / "expected_logits.json").write_text(json.dumps(after.tolist()), encoding="utf-8")
    subprocess.run([sys.executable, __file__, "reload", "--output", str(output)], check=True)
    print("TOY / NOT OFFICIAL: one synthetic optimizer step and independent PEFT reload passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "reload"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.mode, args.output)
