"""Stage an H1 adapter around the verified Mao V4 campaign without changing it."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil


CAMPAIGN_SHA256 = "92463ed05041b194e5aa8d5be053bbf2285590e0d4026cd4befa7c66c2a49913"


def replace_once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"Expected exactly one pinned Mao V4 integration point: {anchor}")
    return source.replace(anchor, replacement)


def adapt_campaign(source):
    changes = (
        ("import native_mask", "import native_mask\nimport h1_hooks"),
        ("'actor_rollout_ref.actor.optim.optimizer': 'AdamW',",
         "'actor_rollout_ref.actor.optim.optimizer': 'AdamW',\n"
         "        'actor_rollout_ref.actor.optim.lr': str(h1_hooks.LR_ARMS[args.arm]),"),
        ("        mask, advantages, returns, stats = native_mask.outcome_tensors(\n"
         "            proxy, native_advantage, num_repeat, norm_adv_by_std_in_grpo)",
         "        centering = dict(constant_known_groups=0, constant_known_groups_with_native_residual=0,\n"
         "                         constant_native_max_abs_advantage=0.0)\n"
         "        corrected = h1_hooks.zero_constant_advantage(native_advantage, centering)\n"
         "        mask, advantages, returns, stats = native_mask.outcome_tensors(\n"
         "            proxy, corrected, num_repeat, norm_adv_by_std_in_grpo)\n"
         "        stats.update(centering)"),
        ("'v4_character_penalty', 'v4_short_penalty', 'v4_long_penalty', 'v4_course_extracted'):",
         "'v4_character_penalty', 'v4_short_penalty', 'v4_long_penalty', 'v4_course_extracted',\n"
         "                         'v4_early_answer_box'):"),
        ("                    install_optimizer_probe()", "                    install_optimizer_probe()\n"
         "                    h1_hooks.install_worker(h1_hooks.LR_ARMS[run_args.arm])"),
        ("                return native_log_probs(trainer, batch)",
         "                result = native_log_probs(trainer, batch)\n"
         "                h1_hooks.capture_old_policy_entropy(trainer, batch, result)\n"
         "                return result"),
        ("                log(record)\n                # Existing native fit saves immediately after updating the actor.\n"
         "                trainer.config.trainer.save_freq = 1 if trainer.global_steps == 1 or trainer.global_steps % epoch == 0 else 16",
         "                h1_hooks.record_actor_metrics(record, metrics)\n"
         "                record['policy_entropy'] = trainer.h1_policy_entropy\n"
         "                log(record)\n"
         "                trainer.config.trainer.save_freq = 8"),
        ("    parser.add_argument('--through', type=int)",
         "    parser.add_argument('--through', type=int, choices=(32,), default=32)\n"
         "    parser.add_argument('--arm', choices=h1_hooks.LR_ARMS, required=True)"),
        ("    config = config_for(args, release, start, limit, temperature, Path(verl.__file__).parent / 'trainer/config')",
         "    require(start == 16 and limit == 32, 'H1 must replay exactly global steps 17–32')\n"
         "    config = config_for(args, release, start, limit, temperature, Path(verl.__file__).parent / 'trainer/config')"),
    )
    for anchor, replacement in changes:
        source = replace_once(source, anchor, replacement)
    compile(source, "native_campaign.py", "exec")
    return source


def stage(original, destination):
    campaign = (original / "native_campaign.py").read_bytes()
    if sha256(campaign).hexdigest() != CAMPAIGN_SHA256:
        raise ValueError("Mao V4 campaign source digest differs")
    runner = adapt_campaign(campaign.decode("utf-8"))
    reward = (original / "campaign_reward_manager.py").read_text(encoding="utf-8")
    reward = replace_once(reward, "from campaign_reward import assess",
                          "from campaign_reward import assess\nfrom h1_hooks import early_answer_box")
    reward = replace_once(reward, "        score['v4_raw_finish'] = raw_finish or 'missing'",
                          "        score['v4_early_answer_box'] = early_answer_box(text)\n"
                          "        score['v4_raw_finish'] = raw_finish or 'missing'")
    compile(reward, "campaign_reward_manager.py", "exec")
    destination.mkdir()
    (destination / "native_campaign.py").write_text(runner, encoding="utf-8")
    (destination / "campaign_reward_manager.py").write_text(reward, encoding="utf-8")
    shutil.copy2(original / "campaign_reward.py", destination)
    shutil.copy2(Path(__file__).with_name("h1_hooks.py"), destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_code", type=Path)
    parser.add_argument("destination", type=Path)
    stage(*vars(parser.parse_args()).values())
