"""H1 observations and post-restore constant LR for the pinned Mao V4 runner."""

from collections import defaultdict
from functools import wraps
import json
import math
import re


LR_ARMS = {"low": 3.4e-7, "control": 1e-6, "high": 2e-6}
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")


def early_answer_box(text):
    """Flag a boxed answer before the explicit end-of-thinking delimiter."""
    thinking, delimiter, _ = text.partition("</think>")
    return bool(delimiter and BOX.search(thinking))


def rebase_constant_lr(optimizer, scheduler, lr):
    groups = optimizer.param_groups
    if not groups or len(groups) != len(scheduler.base_lrs):
        raise ValueError("Restored scheduler and optimizer group counts differ")
    previous = [group["lr"] for group in groups]
    if previous != scheduler.get_last_lr() or previous != scheduler.base_lrs:
        raise ValueError("Restored state is outside the zero-warmup constant LR contract")
    for group in groups:
        group["lr"] = lr
        group["initial_lr"] = lr
    scheduler.base_lrs = [lr] * len(groups)
    scheduler._last_lr = [lr] * len(groups)
    return previous


def install_worker(lr):
    import torch
    from verl.trainer.ppo.core_algos import POLICY_LOSS_REGISTRY
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead as Engine

    if getattr(Engine, "h1_observations_installed", False):
        return
    load, step, train = Engine.load_checkpoint, Engine.optimizer_step, Engine.train_batch
    vanilla = POLICY_LOSS_REGISTRY["vanilla"]

    @wraps(load)
    def restore(engine, *args, **kwargs):
        output = load(engine, *args, **kwargs)
        config = engine.optimizer_config
        if config.lr_scheduler_type != "constant" or config.lr_warmup_steps > 0 or config.lr_warmup_steps_ratio != 0:
            raise ValueError("H1 requires the restored zero-warmup constant scheduler")
        scheduler = engine.lr_scheduler
        previous = rebase_constant_lr(engine.optimizer, scheduler, lr)
        engine.h1_lr_restored = True
        print(json.dumps({"h1_restore_previous_lr": previous, "h1_restore_effective_lr": lr,
                          "h1_scheduler_last_epoch": scheduler.last_epoch,
                          "h1_scheduler_step_count": scheduler._step_count,
                          "h1_restored_optimizer_parameters": len(engine.optimizer.state)}), flush=True)
        return output

    @wraps(step)
    def observed_step(engine):
        if not getattr(engine, "h1_lr_restored", False):
            raise RuntimeError("H1 actor reached an optimizer update without native restore")
        if any(group["lr"] != lr for group in engine.optimizer.param_groups):
            raise RuntimeError("Optimizer LR differs from assigned arm before stepping")
        if any(value != lr for value in engine.lr_scheduler.get_last_lr()):
            raise RuntimeError("Scheduler LR differs from assigned arm before stepping")
        grad_norm = step(engine)
        threshold = engine.optimizer_config.clip_grad
        engine.h1_optimizer_observations = {
            "h1_lr_used": lr,
            "h1_gradient_clipped": float(math.isfinite(grad_norm) and grad_norm > threshold),
            "h1_gradient_scale": min(1.0, threshold / (grad_norm + 1e-6)) if math.isfinite(grad_norm) else 0.0,
        }
        return grad_norm

    @wraps(train)
    def observed_train(engine, *args, **kwargs):
        engine.h1_optimizer_observations = {}
        output = train(engine, *args, **kwargs)
        output["metrics"].update({key: [value] for key, value in engine.h1_optimizer_observations.items()})
        return output

    @wraps(vanilla)
    def observed_policy_loss(**kwargs):
        loss, metrics = vanilla(**kwargs)
        with torch.no_grad():
            mask = kwargs["response_mask"].bool()
            log_ratio = (kwargs["log_prob"] - kwargs["old_log_prob"]).clamp(-20, 20)
            ratios = torch.exp(log_ratio.masked_select(mask))
            metrics["actor/h1_importance_ratio_sum"] = ratios.sum().item()
            metrics["actor/h1_importance_ratio_tokens"] = ratios.numel()
        return loss, metrics

    Engine.load_checkpoint = restore
    Engine.optimizer_step = observed_step
    Engine.train_batch = observed_train
    Engine.h1_observations_installed = True
    POLICY_LOSS_REGISTRY["vanilla"] = observed_policy_loss


def zero_constant_advantage(native_advantage, observations):
    """Clear center-rounding residuals only for equal known outcome rewards."""
    @wraps(native_advantage)
    def corrected(*, token_level_rewards, response_mask, index, **kwargs):
        scores = token_level_rewards.sum(dim=-1).detach().cpu().tolist()
        by_uid = defaultdict(list)
        for row, uid in enumerate(index):
            by_uid[uid].append(row)
        constant = [rows for rows in by_uid.values() if all(scores[row] == scores[rows[0]] for row in rows)]
        advantages, returns = native_advantage(token_level_rewards=token_level_rewards,
                                               response_mask=response_mask, index=index, **kwargs)
        rows = [row for group in constant for row in group]
        observations["constant_known_groups"] = len(constant)
        observations["constant_known_groups_with_native_residual"] = sum(
            bool(advantages[group].ne(0).any().item()) for group in constant
        )
        observations["constant_native_max_abs_advantage"] = (
            float(advantages[rows].abs().max().item()) if rows else 0.0
        )
        advantages[rows] = 0
        returns[rows] = 0
        return advantages, returns
    return corrected


def observation_number(value):
    if isinstance(value, (list, tuple)):
        items = [observation_number(item) for item in value]
        values = [item for item in items if item is not None]
        return sum(values) / len(values) if values else None
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def record_actor_metrics(record, metrics):
    for name in ("h1_lr_used", "h1_gradient_clipped", "h1_gradient_scale", "kl_loss", "pg_clipfrac",
                 "pg_clipfrac_lower", "ppo_kl", "lr"):
        record[name] = observation_number(metrics.get("actor/" + name))
    ratio_sum = observation_number(metrics.get("actor/h1_importance_ratio_sum"))
    ratio_tokens = observation_number(metrics.get("actor/h1_importance_ratio_tokens"))
    record["importance_ratio_mean"] = ratio_sum / ratio_tokens if ratio_sum is not None and ratio_tokens else None
    record["reference_kl_estimator"] = "low_var_kl"


def capture_old_policy_entropy(trainer, batch, result):
    """Keep the detached old-policy entropy aggregate before native fit pops it."""
    distribution = result[0].batch["entropys"]
    valid = batch.batch["response_mask"].bool()
    trainer.h1_policy_entropy = observation_number(distribution.masked_select(valid).mean().item())
