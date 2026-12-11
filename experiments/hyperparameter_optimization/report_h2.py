"""Compare separate H2 travel and main-panel aggregates on CPU.

Run with --main main.json and/or --travel travel.json for the K10 comparison.
After selecting a temperature explicitly, pass --chosen-temperature to add the
K4/8/10/16 comparison. The input is the output of h2_reduce_samples.py.
"""

import argparse
import json
import math
from pathlib import Path


TEMPERATURES = ("0.5", "0.7", "0.9", "1.1")
GROUP_SIZES = (4, 8, 10, 16)
UNSEEN_UNDER = "witnessed_none/sft_unseen_source"
UNSEEN_FULL_PARENT = UNSEEN_UNDER + "/parent_rl_unseen_archive"
PARENT_COUNTS = "panel_role_sft_and_parent_rl_counts"
PARENT_CELL = "matched_by_role_sft_and_parent_rl"
RATE_FAMILIES = {"average_speed", "equal_distance_roundtrip_speed", "route_average_unknown_split",
                 "timed_legs_unknown_speed_scale"}


def load(path, label, roles, unseen, require_travel=False):
    with path.open(encoding="utf-8-sig") as stream:
        report = json.load(stream)
    if (report["schema_version"] != 1 or report["panel_prompts"] != sum(roles.values())
            or report["panel_role_counts"] != roles
            or report["panel_role_and_sft_exposure_counts"].get(UNSEEN_UNDER) != unseen):
        raise ValueError(f"{label} does not have the frozen panel composition")
    actual_tokens = 0
    matched_counts = set()
    parent_counts = report.get(PARENT_COUNTS)
    parent_expected = parent_counts.get(UNSEEN_FULL_PARENT, 0) if parent_counts is not None else None
    parent_matched = set()
    if parent_expected is not None and not 0 <= parent_expected <= unseen:
        raise ValueError(f"{label} has inconsistent parent RL exposure totals")
    for temperature in TEMPERATURES:
        entry = report["temperatures"][temperature]
        actual_tokens += entry["actual_generated_tokens"]
        cells = entry["group_sizes"]
        for k in GROUP_SIZES:
            result = cells[str(k)]
            stratum = result["matched_by_role_and_sft_exposure"][UNSEEN_UNDER]
            if not 0 <= stratum["prompts"] <= unseen:
                raise ValueError(f"{label} has inconsistent matched coverage")
            matched_counts.add(stratum["prompts"])
            if parent_expected is not None:
                parent_stat = result[PARENT_CELL].get(UNSEEN_FULL_PARENT)
                present = parent_stat["prompts"] if parent_stat is not None else 0
                if not 0 <= present <= min(parent_expected, stratum["prompts"]):
                    raise ValueError(f"{label} has inconsistent matched parent RL coverage")
                parent_matched.add(present)
            if require_travel and set(result["matched_by_family"]) != {"travel"}:
                raise ValueError("Travel supplement must contain only the exact travel family")
    if actual_tokens != report["total_observed_generated_tokens"]:
        raise ValueError(f"{label} token total differs from the temperature totals")
    if len(matched_counts) != 1:
        raise ValueError(f"{label} lacks a common K16 denominator across temperature and group size")
    if len(parent_matched) > 1:
        raise ValueError(f"{label} lacks a common parent RL provenance denominator")
    return report


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def decimal(value):
    return "—" if value is None else f"{value:,.2f}"


def tokens(value):
    return "—" if value is None else f"{value:,.0f}"


def cell(report, temperature, k):
    return report["temperatures"][temperature]["group_sizes"][str(k)]


def paired_rate(stats, left, right, formatter):
    return f"{formatter(stats.get(left))} / {formatter(stats.get(right))}"


def support_table(cohorts, comparisons, *, full_parent=False):
    fields = ((PARENT_COUNTS, PARENT_CELL, UNSEEN_FULL_PARENT) if full_parent else
              ("panel_role_and_sft_exposure_counts", "matched_by_role_and_sft_exposure", UNSEEN_UNDER))
    count_field, cell_field, key = fields
    rows = []
    for label, report in cohorts:
        expected = report[count_field].get(key, 0)
        for temperature, k in comparisons:
            stats = cell(report, temperature, k)[cell_field].get(key, {})
            sampled = stats.get("prompts", 0)
            repeat = (
                f"{decimal(stats['estimated_strict_repeat_prompts'])} / {stats['sources_with_possible_strict_repeat']}"
                if sampled else "—"
            )
            rows.append([
                label, temperature, k, f"{sampled}/{expected}",
                percent(stats.get("estimated_course_pass_at_k")),
                percent(stats.get("estimated_strict_pass_at_k")),
                percent(stats.get("estimated_strict_reliable_positive_rate")), repeat,
                percent(stats.get("estimated_exact_duplicate_rate")),
                paired_rate(stats, "estimated_online_mixed_groups_per_10000_tokens",
                            "estimated_strict_mixed_groups_per_10000_tokens", decimal),
                tokens(stats["estimated_generated_tokens"]) if sampled else "—",
            ])
    return table([
        "面板", "T", "K", "配对题数", "课程 Pass@K", "严格 Pass@K", "严格正例",
        "预计重复命中题 / 可重复命中来源", "精确重复", "在线 / 严格混合组每万 token", "预计生成 token",
    ], rows)


def weighted_rate(parts, field, weight="prompts"):
    observed = [part for part in parts if part.get(field) is not None and part[weight] > 0]
    total = math.fsum(part[weight] for part in observed)
    return math.fsum(part[field] * part[weight] for part in observed) / total if total else None


def numeric_guard(report, comparisons):
    rows = []
    for temperature, k in comparisons:
        result = cell(report, temperature, k)
        strata = result["matched_by_role_and_sft_exposure"]
        all_parts = list(strata.values())
        numeric_parts = [part for name, part in strata.items() if name.startswith("numeric/")]
        course_key, strict_key = "estimated_course_pass_at_k", "estimated_strict_pass_at_k"
        refusal_key, reward_key = "estimated_course_false_refusal_rate", "estimated_reward_false_refusal_rate"
        rows.append([
            temperature, k, f"{sum(part['prompts'] for part in numeric_parts)}/32",
            f"{percent(weighted_rate(all_parts, course_key))} / {percent(weighted_rate(all_parts, strict_key))}",
            percent(weighted_rate(numeric_parts, course_key)),
            percent(weighted_rate(numeric_parts, strict_key)),
            f"{percent(weighted_rate(numeric_parts, refusal_key))} / {percent(weighted_rate(numeric_parts, reward_key))}",
            percent(weighted_rate(numeric_parts, "estimated_unknown_rate")),
            percent(weighted_rate(numeric_parts, "estimated_truncation_rate")),
            percent(weighted_rate(numeric_parts, "estimated_exact_duplicate_rate")),
            decimal(weighted_rate(numeric_parts, "estimated_online_mixed_groups_per_10000_tokens",
                                  "estimated_generated_tokens")),
        ])
    return table([
        "T", "K", "可解配对题数", "全组课程 / 严格 Pass@K", "可解课程 Pass@K", "可解严格 Pass@K", "课程 / 奖励误拒率",
        "UNKNOWN", "截断", "精确重复", "在线混合组每万 token",
    ], rows)


def rate_families(report):
    rows = []
    for temperature in TEMPERATURES:
        strata = cell(report, temperature, 10).get("matched_by_role_and_family", {})
        for label, stats in sorted(strata.items()):
            role, family = label.split("/", 1)
            if family not in RATE_FAMILIES:
                continue
            rows.append([
                family, "可解" if role == "numeric" else "欠定", temperature, stats["prompts"],
                percent(stats["estimated_course_pass_at_k"]), percent(stats["estimated_strict_pass_at_k"]),
                percent(stats["estimated_strict_reliable_positive_rate"]),
                decimal(stats["estimated_strict_repeat_prompts"]),
                decimal(stats["estimated_online_mixed_groups_per_10000_tokens"]),
                percent(stats["estimated_course_false_refusal_rate"]), tokens(stats["estimated_generated_tokens"]),
            ])
    if not rows:
        return None
    return table(["关系", "任务", "T", "题数", "课程 Pass@10", "严格 Pass@10", "严格正例", "预计严格重复命中题",
                  "混合组每万 token", "课程误拒率", "预计生成 token"], rows)


def total_cost(cohorts):
    rows = []
    for label, report in cohorts:
        n = report["panel_prompts"]
        for temperature in TEMPERATURES:
            entry = report["temperatures"][temperature]
            matched = cell(report, temperature, 16)["all_temperatures_matched_prompts"]
            rows.append([label, temperature, entry["actual_completion_count"],
                         f"{matched}/{n}", tokens(entry["actual_generated_tokens"])])
        rows.append([
            label, "合计", sum(entry["actual_completion_count"] for entry in report["temperatures"].values()),
            "—", tokens(report["total_observed_generated_tokens"]),
        ])
    return table(["面板", "T", "实际轨迹数", "四温 K16 配对题数", "实际生成 token"], rows)


def render(main, travel, chosen_temperature):
    cohorts = [(label, report) for label, report in (("主面板欠定", main), ("Travel 补充", travel)) if report]
    temp_comparisons = [(temperature, 10) for temperature in TEMPERATURES]
    k_comparisons = [(chosen_temperature, k) for k in GROUP_SIZES] if chosen_temperature else []
    parts = [
        "# H2 固定父模型采样对照",
        "各面板独立计数。配对统计使用四个温度均有完整 16 条轨迹的题目。"
        "严格重复命中指同一题在 K 条轨迹中至少有两条被严格评分识别为正确。"
        "精确重复按完整输出 token 序列计数。"
        "预计值从同一批轨迹无放回计算，采样覆盖需经真实在线训练和课程 greedy 验证。",
        "## K10 温度对照\n\n" + support_table(cohorts, temp_comparisons),
    ]
    if k_comparisons:
        parts.append(f"## T={chosen_temperature} 的 K 对照\n\n" + support_table(cohorts, k_comparisons))
    parent_cohorts = [(label, report) for label, report in cohorts if report.get(PARENT_COUNTS) is not None]
    if parent_cohorts:
        ratios = "、".join(
            f"{label} {report[PARENT_COUNTS].get(UNSEEN_FULL_PARENT, 0)}/"
            f"{report['panel_role_and_sft_exposure_counts'][UNSEEN_UNDER]}"
            for label, report in parent_cohorts
        )
        comparisons = list(dict.fromkeys([*temp_comparisons, *k_comparisons]))
        parts.append("## SFT 与父节点 GRPO 均未见档案来源\n\n"
                     f"冻结欠定队列中的父节点未见来源覆盖为 {ratios}。\n\n" +
                     support_table(parent_cohorts, comparisons, full_parent=True))
    if len(parent_cohorts) < len(cohorts):
        unavailable = "、".join(label for label, report in cohorts if report.get(PARENT_COUNTS) is None)
        parts.append(f"{unavailable}尚无父节点 GRPO 来源分层。")
    if main:
        comparisons = list(dict.fromkeys([*temp_comparisons, *k_comparisons]))
        parts.append("## 主面板可解指标\n\n" + numeric_guard(main, comparisons))
        adjacent = rate_families(main)
        if adjacent:
            parts.append("## 主面板相邻速率关系（固定 K10）\n\n" + adjacent)
    if not main or not travel:
        pending = "主面板" if main is None else "Travel 补充面板"
        parts.append(f"{pending}尚无汇总。")
    if not k_comparisons:
        parts.append("K 对照等待指定温度。")
    parts.append("## 实际生成开销\n\n" + total_cost(cohorts))
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, help="reduced JSON for the 48-question main panel")
    parser.add_argument("--travel", type=Path, help="reduced JSON for the 4-question travel supplement")
    parser.add_argument("--chosen-temperature", choices=TEMPERATURES)
    parser.add_argument("--output", type=Path, help="new report path, or stdout when omitted")
    args = parser.parse_args()
    if args.main is None and args.travel is None:
        parser.error("Provide at least one reduced panel JSON")
    try:
        main_report = load(args.main, "Main", {"numeric": 32, "witnessed_none": 16}, 6) if args.main else None
        travel_report = load(args.travel, "Travel", {"witnessed_none": 4}, 4, True) if args.travel else None
        if (main_report and travel_report
                and main_report["checkpoint_sha256"] != travel_report["checkpoint_sha256"]):
            raise ValueError("The two panels must share a fixed parent checkpoint")
        report = render(main_report, travel_report, args.chosen_temperature)
        if args.output is None:
            print(report, end="")
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(report)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
