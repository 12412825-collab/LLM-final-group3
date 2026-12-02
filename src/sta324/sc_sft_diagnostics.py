"""Opt-in SFT supervision audits and causal end-of-answer diagnostics."""

from collections import Counter
from contextlib import contextmanager
import math
import random
import re
import statistics
import time

from .evaluation import ValidationRow
from .sc_score import diagnose


MASK = 0
REASONING = 1
ANSWER = 2
TURN_END = 3
DOCUMENT_END = 4
RAW_BODY = 5
TARGETS = {
    REASONING: "reasoning",
    ANSWER: "answer",
    TURN_END: "turn_end",
    DOCUMENT_END: "document_end",
    RAW_BODY: "raw_body",
}


def token_id(tokenizer, literal):
    value = tokenizer.convert_tokens_to_ids(literal)
    return value if type(value) is int and value != tokenizer.unk_token_id else None


def classify_end(tokenizer, value):
    document_end = token_id(tokenizer, "<|endoftext|>")
    return DOCUMENT_END if value == document_end else TURN_END


def configured_stop_ids(tokenizer):
    turn = token_id(tokenizer, "<|im_end|>")
    document = token_id(tokenizer, "<|endoftext|>")
    return tuple(dict.fromkeys(value for value in (turn, document) if value is not None))


def validate_labeled_sequence(example):
    width = len(example.input_ids)
    if width != len(example.labels) or width != len(example.target_kinds) or not example.prompt_ids:
        raise ValueError("SFT sequence dimensions or prompt are invalid")
    if example.labels[0] != -100:
        raise ValueError("first label cannot participate in shifted causal loss")
    for value, label, kind in zip(example.input_ids, example.labels, example.target_kinds, strict=True):
        if (kind == MASK) != (label == -100) or (kind != MASK and (kind not in TARGETS or label != value)):
            raise ValueError("target category disagrees with the actual loss mask")
    if sum(kind != MASK for kind in example.target_kinds) != example.assistant_tokens:
        raise ValueError("target category count disagrees with assistant token count")


def shifted_objective(torch, logits, examples, tensors, stop_ids, *, marginal=False):
    from torch.nn import functional as F

    width = tensors["labels"].shape[-1]
    categories = [list(row.target_kinds) + [MASK] * (width - len(row.target_kinds)) for row in examples]
    kinds = torch.tensor(categories, device=logits.device)[:, 1:]
    labels = tensors["labels"][:, 1:]
    active = kinds.ne(MASK)
    if not torch.equal(active, labels.ne(-100)):
        raise RuntimeError("actual shifted categories and labels differ")
    # Select only the rows participating in the shifted causal objective.
    selected = logits[:, :-1, :][active].float()
    assigned = labels[active]
    assigned_kinds = kinds[active]
    native = F.cross_entropy(selected, assigned, reduction="none")
    terminal = assigned_kinds.eq(TURN_END)
    stop_log_mass = (selected[terminal].log_softmax(dim=-1)[:, list(stop_ids)].logsumexp(dim=-1)
                     if stop_ids else selected.new_empty((0,)))
    if marginal:
        if (len(stop_ids) != 2 or int(terminal.sum().item()) != len(examples)
                or not assigned[terminal].eq(stop_ids[0]).all().item()):
            raise ValueError("dual-stop requires one existing template turn-end target per example")
        objective = native.masked_scatter(terminal, -stop_log_mass)
    else:
        objective = native
    return native, objective, assigned_kinds, stop_log_mass.exp()


class LossAudit:
    def __init__(self):
        self.counts = Counter()
        self.native_sums = Counter()
        self.objective_sums = Counter()
        self.masked_counts = Counter()
        self.stop_probabilities = []

    def update(self, categorized, examples, tensors):
        native, objective, active_kinds, stop_probabilities = (item.detach() for item in categorized)
        if not native.isfinite().all().item() or not objective.isfinite().all().item():
            raise RuntimeError("nonfinite categorized training loss")
        for value, name in TARGETS.items():
            selected = active_kinds.eq(value)
            self.counts[name] += int(selected.sum().item())
            self.native_sums[name] += float(native[selected].double().sum().item())
            self.objective_sums[name] += float(objective[selected].double().sum().item())
        self.stop_probabilities.extend(stop_probabilities.tolist())
        for example in examples:
            labeled = [i for i, value in enumerate(example.labels) if value != -100]
            self.masked_counts["prompt_or_boundary"] += labeled[0]
            self.masked_counts["post_stop_whitespace"] += len(example.labels) - labeled[-1] - 1
        self.masked_counts["padding"] += int(tensors["attention_mask"].eq(0).sum().item())
        self.masked_counts["batches"] += 1

    def summary(self):
        count = self.counts.total()
        stop = self.stop_probabilities
        return {"supervised_by_kind": {name: {
            "tokens": self.counts[name],
            "native_mean_nll": self.native_sums[name] / self.counts[name] if self.counts[name] else None,
            "objective_mean_nll": self.objective_sums[name] / self.counts[name] if self.counts[name] else None,
        } for name in TARGETS.values()}, "masked_by_kind": dict(self.masked_counts),
            "native_mean_nll": self.native_sums.total() / count if count else None,
            "objective_mean_nll": self.objective_sums.total() / count if count else None,
            "p_stop_at_teacher_target": {"tokens": len(stop), "mean": sum(stop) / len(stop) if stop else None,
                                          "min": min(stop) if stop else None, "max": max(stop) if stop else None}}


def snapshot_parameters(parameters):
    return [parameter.detach().to("cpu", copy=True) for parameter in parameters]


def parameter_delta(torch, parameters, snapshot):
    squared_before = 0.0
    squared_update = 0.0
    changed = 0
    total = 0
    with torch.no_grad():
        for parameter, previous in zip(parameters, snapshot, strict=True):
            actual = parameter.detach().to("cpu").reshape(-1)
            previous = previous.reshape(-1)
            total += actual.numel()
            # Bound temporary CPU memory for the 150K-token embedding matrix.
            for start in range(0, actual.numel(), 262144):
                before = previous[start:start + 262144].double()
                delta = actual[start:start + 262144].double() - before
                squared_before += float(torch.dot(before, before).item())
                squared_update += float(torch.dot(delta, delta).item())
                changed += int(delta.count_nonzero().item())
    norm = math.sqrt(squared_update)
    initial = math.sqrt(squared_before)
    return {"scope": "all_trainable_parameters", "parameters": total, "changed_values": changed,
            "parameter_l2_before": initial, "update_l2": norm,
            "relative_update_l2": norm / initial if initial else None}


_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")


def first_box_close(text):
    for match in _BOX.finditer(text):
        depth = 1
        for offset in range(match.end(), len(text)):
            char = text[offset]
            if char not in "{}" or text[offset - 1] == "\\":
                continue
            depth += 1 if char == "{" else -1
            if depth == 0:
                return offset + 1
    return None


def natural_box_boundary(tokenizer, generated_ids):
    text = tokenizer.decode(generated_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    boundary = first_box_close(text)
    if boundary is None:
        return None
    for end in range(1, len(generated_ids) + 1):
        prefix = tokenizer.decode(generated_ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if len(prefix) >= boundary and text.startswith(prefix):
            return end
    return None


def next_token_stop_probability(torch, model, input_ids, stop_ids):
    next_device = next(model.parameters()).device
    ids = torch.tensor([input_ids], dtype=torch.long, device=next_device)
    if ids.shape[-1] == 0:
        raise ValueError("probability probe requires a nonempty prefix")
    with torch.inference_mode():
        values = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1].float()
        log_probabilities = values.log_softmax(dim=-1)
        return {
            "stop_probability_sum": float(log_probabilities[list(stop_ids)].exp().sum().item()),
            "by_id": {str(token): {"probability": float(log_probabilities[token].exp().item()),
                                   "rank": int((values > values[token]).sum().item()) + 1} for token in stop_ids},
        }


@contextmanager
def isolated_probe_mode(torch, model):
    """Run diagnostics without moving the optimizer's stochastic streams or module flags."""
    import numpy as np

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    modes = [(module, module.training) for module in model.modules()]
    cuda_devices = sorted({parameter.device.index for parameter in model.parameters()
                           if parameter.device.type == "cuda"})
    with torch.random.fork_rng(devices=cuda_devices):
        try:
            model.eval()
            yield
        finally:
            for module, was_training in modes:
                module.training = was_training
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def probe_stops(torch, transformers, model, tokenizer, rows, examples, stop_ids, limit, cap):
    """Run one fixed greedy generation per question, then separately probe teacher prefixes."""
    if not 0 < limit <= len(rows) or cap < 1:
        raise ValueError("invalid bounded internal stop probe")
    with isolated_probe_mode(torch, model):
        return list(_probe_rows(torch, transformers, model, tokenizer, rows[:limit], examples[:limit], stop_ids, cap))


def _probe_rows(torch, transformers, model, tokenizer, rows, examples, stop_ids, cap):
    device = next(model.parameters()).device
    stop_ids = tuple(sorted(stop_ids))
    config = transformers.GenerationConfig(eos_token_id=list(stop_ids), pad_token_id=tokenizer.pad_token_id,
                                            do_sample=False, num_beams=1, num_return_sequences=1,
                                            use_cache=True, max_new_tokens=cap)
    for row, example in zip(rows, examples, strict=True):
        prompt = example.prompt_ids
        inputs = torch.tensor([prompt], dtype=torch.long, device=device)
        started = time.perf_counter()
        with torch.inference_mode():
            result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=config)
        generated = tuple(result[0, len(prompt):].tolist())
        generation_seconds = time.perf_counter() - started
        did_stop = bool(generated and generated[-1] in stop_ids)
        content = generated[:-1] if did_stop else generated
        raw = tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        scoring_text = tokenizer.decode(generated, skip_special_tokens=True)
        boundary = natural_box_boundary(tokenizer, content)
        visible_boundary = first_box_close(scoring_text)
        started = time.perf_counter()
        natural = None
        if boundary is not None:
            natural = {"prefix_kind": "question_and_exact_model_generated_token_prefix", "box_end_token": boundary,
                       **next_token_stop_probability(torch, model, prompt + content[:boundary], stop_ids)}
        marks = [(i, example.labels[i], TARGETS[kind]) for i, kind in enumerate(example.target_kinds)
                 if kind in (TURN_END, DOCUMENT_END)]
        teacher = [
            {"prefix_kind": "question_and_teacher_supplied_reference_prefix", "target_id": target,
             "target_kind": kind, "prefix_tokens": position,
             **next_token_stop_probability(torch, model, example.input_ids[:position], stop_ids)}
            for position, target, kind in marks
        ]
        yield {"id": row["id"], "split": "internal_dev", "use": "diagnostic_only",
               "generation_cap": cap, "prompt_token_ids": list(prompt),
               "generated_token_ids": list(generated),
               "raw_completion": raw, "scoring_completion": scoring_text,
               "finish_reason": "stop_token" if did_stop else "length" if len(generated) == cap else "other",
               "stop_token_id": generated[-1] if did_stop else None,
               "post_first_box_visible_characters": (len(scoring_text[visible_boundary:].strip())
                                                     if visible_boundary is not None else None),
               "post_first_box_content_tokens": len(content) - boundary if boundary is not None else None,
               "generation_seconds": generation_seconds, "probability_probe_seconds": time.perf_counter() - started,
               "natural_generated_box_end": natural, "teacher_forced_reference_end": teacher}


def trajectory_metrics(rows, traces):
    if [row["id"] for row in rows] != [trace["id"] for trace in traces]:
        raise ValueError("trajectory results must cover the fixed internal subset in order")
    validation = [ValidationRow(row["question"], row["answer"], "internal-dev") for row in rows]
    score = diagnose(validation, [trace["scoring_completion"] for trace in traces])
    visible_tails = [trace["post_first_box_visible_characters"] for trace in traces
                     if trace["post_first_box_visible_characters"] is not None]
    content_tails = [trace["post_first_box_content_tokens"] for trace in traces
                     if trace["post_first_box_content_tokens"] is not None]
    natural = [trace["natural_generated_box_end"]["stop_probability_sum"] for trace in traces
               if trace["natural_generated_box_end"] is not None]
    teacher = [target["stop_probability_sum"] for trace in traces for target in trace["teacher_forced_reference_end"]]
    tokens = [len(trace["generated_token_ids"]) for trace in traces]
    generation_seconds = sum(trace["generation_seconds"] for trace in traces)
    return {"protocol": "LOCAL_METRIC / INTERNAL DEV TRAJECTORY", "rows": len(rows), "score": score,
            "finish_counts": dict(Counter(trace["finish_reason"] for trace in traces)),
            "stop_token_counts": dict(Counter(str(trace["stop_token_id"]) for trace in traces
                                              if trace["stop_token_id"] is not None)),
            "first_box": {"closed_rows": len(visible_tails), "visible_continuation_rows": sum(x > 0 for x in visible_tails),
                          "post_box_visible_characters_median": statistics.median(visible_tails) if visible_tails else None,
                          "post_box_content_tokens_median": statistics.median(content_tails) if content_tails else None},
            "raw_stop_probability": {
                "natural_after_box": {"rows": len(natural), "median": statistics.median(natural) if natural else None},
                "teacher_after_reference": {"targets": len(teacher), "median": statistics.median(teacher) if teacher else None},
            },
            "cost": {"input_tokens": sum(len(trace["prompt_token_ids"]) for trace in traces),
                     "generated_tokens": sum(tokens), "generated_tokens_median": statistics.median(tokens) if tokens else None,
                     "generation_seconds": generation_seconds,
                     "tokens_per_generation_second": sum(tokens) / generation_seconds if generation_seconds else None,
                     "probability_probe_seconds": sum(trace["probability_probe_seconds"] for trace in traces)}}
