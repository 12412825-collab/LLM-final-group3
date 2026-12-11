"""Read the aggregate for the 30-question, three-temperature H2 expansion.

Example: python report_h2_expansion.py --aggregate expansion.json --output H2_EXPANSION.md
The input is the aggregate JSON from h2_reduce_samples.py, with parent RL exposure.
"""

import argparse
import json
import math
from pathlib import Path

from report_h2 import cell, decimal, paired_rate, percent, table, tokens, weighted_rate


TEMPERATURES = ("0.7", "0.9", "1.1")
GROUP_SIZES = (8, 10, 16)
SFT_COUNTS = "panel_role_and_sft_exposure_counts"
SFT_STATS = "matched_by_role_and_sft_exposure"
PARENT_COUNTS = "panel_role_sft_and_parent_rl_counts"
PARENT_STATS = "matched_by_role_sft_and_parent_rl"
UNSEEN = "witnessed_none/sft_unseen_source"
SEEN = "witnessed_none/sft_seen_prompt"
STRICT_POSITIVE = "estimated_strict_reliable_positive_rate"
STRICT_REPEAT = "estimated_strict_repeat_prompts"
STRICT_PASS = "estimated_strict_pass_at_k"
COURSE_PASS = "estimated_course_pass_at_k"
COURSE_REFUSAL = "estimated_course_false_refusal_rate"
REWARD_REFUSAL = "estimated_reward_false_refusal_rate"
ONLINE_MIXED_DENSITY = "estimated_online_mixed_groups_per_10000_tokens"
STRICT_MIXED_DENSITY = "estimated_strict_mixed_groups_per_10000_tokens"
GENERATED_TOKENS = "estimated_generated_tokens"
PARENT_GROUPS = (
    ("SFT 与父 GRPO 均未见档案", "parent_rl_unseen_archive"),
    ("SFT 未见，父 GRPO 见过原题", "parent_rl_seen_prompt"),
    ("SFT 未见，父 GRPO 仅见同档案", "parent_rl_seen_archive_new_prompt"),
)


def strata(report):
    sft_counts, parent_counts = report[SFT_COUNTS], report[PARENT_COUNTS]
    if (report["schema_version"] != 1 or report["panel_prompts"] != 30
            or report["panel_role_counts"] != {"numeric": 6, "witnessed_none": 24}
            or sft_counts.get(UNSEEN) != 20 or sft_counts.get(SEEN) != 4
            or parent_counts.get(f"{UNSEEN}/parent_rl_unseen_archive") != 13):
        raise ValueError("The aggregate does not match the frozen 20/4/6 expansion and 13 parent-unseen questions")
    if sum(parent_counts.get(f"{UNSEEN}/{exposure}", 0) for _, exposure in PARENT_GROUPS) != 20:
        raise ValueError("Parent exposure labels do not cover the 20 SFT-unseen underdetermined questions")

    groups = [("SFT 未见欠定（全组）", UNSEEN, SFT_STATS, 20)]
    for label, exposure in PARENT_GROUPS:
        key = f"{UNSEEN}/{exposure}"
        if parent_counts.get(key, 0):
            groups.append((label, key, PARENT_STATS, parent_counts[key]))
    groups.append(("SFT 已见原题欠定", SEEN, SFT_STATS, 4))
    if set(report["temperatures"]) != set(TEMPERATURES) or any(
            set(report["temperatures"][temperature]["group_sizes"]) != {str(k) for k in GROUP_SIZES}
            for temperature in TEMPERATURES):
        raise ValueError("The aggregate must use exactly T=0.7/0.9/1.1 and K=8/10/16")
    totals = [
        report["temperatures"][t]["actual_generated_tokens"] for t in TEMPERATURES
    ]
    if sum(totals) != report["total_observed_generated_tokens"]:
        raise ValueError("The observed token total differs from the three-temperature ledger")
    for _, key, field, expected in groups:
        matched = {cell(report, t, k)[field][key]["prompts"] for k in GROUP_SIZES for t in TEMPERATURES}
        if len(matched) != 1 or not 0 <= next(iter(matched)) <= expected:
            raise ValueError("K comparison lacks a fixed complete K16 cohort across all temperatures")
    return groups


def support(report, groups, sizes):
    entries = []
    for label, key, field, frozen in groups:
        for temperature in TEMPERATURES:
            for k in sizes:
                stats = cell(report, temperature, k)[field][key]
                n = stats["prompts"]
                entries.append([
                    label, temperature, k, f"{n}/{frozen}",
                    paired_rate(stats, COURSE_PASS, STRICT_PASS, percent),
                    decimal(stats[STRICT_REPEAT]) if n else "—",
                    paired_rate(stats, ONLINE_MIXED_DENSITY, STRICT_MIXED_DENSITY, decimal),
                    tokens(stats[GENERATED_TOKENS]) if n else "—",
                ])
    return table(
        ["欠定分层", "T", "K", "配对题数", "课程 / 严格 Pass@K",
         "预计重复命中题", "在线 / 严格混合组每万 token", "预计生成 token"], entries
    )


def exact_count(rate, draws):
    if not draws:
        return "—"
    if rate is None:
        raise ValueError("An observed K16 count lacks its recorded rate")
    count = round(rate * draws)
    if not 0 <= count <= draws or not math.isclose(rate * draws, count, rel_tol=0, abs_tol=1e-7):
        raise ValueError("An observed K16 rate does not reconstruct an integer count")
    return f"{count}/{draws}"


def strict_observations(report, groups):
    entries = []
    scopes = [(label, key, field) for label, key, field, _ in groups]
    scopes.append(("同档案可解对照", "numeric", "matched_by_role"))
    for label, key, field in scopes:
        for t in TEMPERATURES:
            stats = cell(report, t, 16)[field][key]
            n, sources = stats["prompts"], stats["unique_sources"]
            repeat = stats["sources_with_possible_strict_repeat"]
            entries.append([
                label, t, exact_count(stats[STRICT_POSITIVE], 16 * n),
                f"{repeat}/{sources}" if sources else "—",
                percent(stats["estimated_exact_duplicate_rate"]),
            ])
    return table(["分层", "T", "严格正例 / 轨迹", "严格重复命中来源 / 来源", "精确重复率"], entries)


def numeric_guard(report):
    entries = []
    for t in TEMPERATURES:
        for k in GROUP_SIZES:
            result = cell(report, t, k)
            numeric = [stats for key, stats in result[SFT_STATS].items() if key.startswith("numeric/")]
            n = sum(stats["prompts"] for stats in numeric)
            actual = "—"
            if k == 16:
                stats = result["matched_by_role"]["numeric"]
                if stats["prompts"] != n:
                    raise ValueError("K16 numeric refusal statistics do not share the matched sample support")
                actual = (f"{exact_count(stats[COURSE_REFUSAL], n * k)} / "
                          f"{exact_count(stats[REWARD_REFUSAL], n * k)}")
            entries.append([
                t, k, f"{n}/6",
                f"{percent(weighted_rate(numeric, COURSE_PASS))} / {percent(weighted_rate(numeric, STRICT_PASS))}",
                f"{percent(weighted_rate(numeric, COURSE_REFUSAL))} / {percent(weighted_rate(numeric, REWARD_REFUSAL))}",
                actual, (f"{decimal(weighted_rate(numeric, ONLINE_MIXED_DENSITY, GENERATED_TOKENS))} / "
                         f"{decimal(weighted_rate(numeric, STRICT_MIXED_DENSITY, GENERATED_TOKENS))}"),
                percent(weighted_rate(numeric, "estimated_unknown_rate")),
                percent(weighted_rate(numeric, "estimated_truncation_rate")),
            ])
    return table([
        "T", "K", "配对题数", "课程 / 严格 Pass@K", "课程 / 奖励误拒率",
        "K16 课程 / 奖励误拒实测", "在线 / 严格混合组每万 token", "UNKNOWN", "截断",
    ], entries)


def cost(report):
    entries = []
    for t in TEMPERATURES:
        info = report["temperatures"][t]
        entries.append([t, info["actual_completion_count"],
                        f"{cell(report, t, 16)['all_temperatures_matched_prompts']}/30",
                        tokens(info["actual_generated_tokens"])])
    entries.append(["合计",
                    sum(report["temperatures"][t]["actual_completion_count"] for t in TEMPERATURES),
                    "—", tokens(report["total_observed_generated_tokens"])])
    return table(["T", "实际轨迹", "三温完整 K16 配对题数", "实际生成 token"], entries)


def render(report):
    groups = strata(report)
    parts = (
        "# H2 扩量采样对照",
        "冻结训练侧面板包含 20 道 SFT 未见档案的欠定题、4 道 SFT 已见原题的欠定对照，"
        "以及 6 道同档案可解对照。20 道 SFT 未见欠定中，13 道档案也未出现在共同父节点的前 16 批 GRPO。"
        "配对统计以三温都完成 16 条轨迹的题目为分母。",
        "## 固定 K10 比较温度\n\n" + support(report, groups, (10,)),
        "## 同温度复算 K8、K10、K16\n\n" + support(report, groups, GROUP_SIZES),
        "## K16 严格正例及重复命中实测\n\n"
        "同一道题至少两条严格正例算一个重复命中来源。精确重复按输出 token 序列计数。\n\n" +
        strict_observations(report, groups),
        "## 同档案可解对照\n\n" + numeric_guard(report),
        "## 实际生成开销\n\n" + cost(report),
    )
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        with args.aggregate.open(encoding="utf-8-sig") as stream:
            report = render(json.load(stream))
        if args.output is None:
            print(report, end="")
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(report)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
