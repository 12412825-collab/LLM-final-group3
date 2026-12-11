"""Build an aggregate H1 training report from native telemetry and the cost ledger.

Example: python report_h1.py --arm low /private/low --arm control /private/control
    --ledger /private/cost.jsonl --job low train-low-1 --job control train-control-1
    --output /private/h1-report

Pass each H1 training attempt's exact cost job ID with --job, including failed
starts. An arm path can be a native output directory or its parent.
"""

import argparse
from collections import Counter, defaultdict
import csv
from html import escape
import json
import math
from pathlib import Path


FIRST_OUTER, LAST_OUTER = 17, 32
ARMS = {
    "low": ("Low", "#8cc5a2"),
    "control": ("Control", "#8fb8f1"),
    "high": ("High", "#f2aa7f"),
}
ROLES = ("numeric", "witnessed_none")
ACTOR_KEYS = (
    "h1_lr_used", "lr", "grad_norm", "h1_gradient_clipped", "h1_gradient_scale",
    "campaign_probe_max_delta", "campaign_probed_values", "kl_loss", "policy_entropy",
    "importance_ratio_mean", "pg_clipfrac", "pg_clipfrac_lower", "ppo_kl",
)
GROUP_KEYS = (
    "prompt_groups", "known_rollouts", "unknown_rollouts", "actor_tokens", "eligible_groups",
    "semantic_mixed_groups", "constant_known_groups", "constant_known_groups_with_native_residual",
    "constant_native_max_abs_advantage",
)
TASK_KEYS = (
    "prompt_groups", "generated_tokens", "actor_tokens", "effective_advantage_groups",
    "semantic_mixed_groups", "format_failures", "course_unextracted", "early_answer_boxes",
    "truncated", "unknown", "reward_false_refusals",
)


def events(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.endswith("\n") and line.strip():
                yield json.loads(line)


def number(value):
    if type(value) in (int, float) and math.isfinite(value):
        return value
    return None


def logfile_records(run, prefix):
    for directory in [run, *run.glob("native*")]:
        for path in sorted(directory.glob(f"{prefix}-*.jsonl")):
            session = directory, path.name.removeprefix(f"{prefix}-")
            for row in events(path):
                if FIRST_OUTER <= row["outer"] <= LAST_OUTER:
                    yield session, row


def task_statistics(row, role, rollout_repeat):
    groups = row.get("groups", {})
    family_rows = [group for group in row.get("by_family", []) if group["role"] == role]
    stats = Counter()
    for group in family_rows:
        stats.update({key: value for key, value in group.items() if number(value) is not None})
    role_rollouts = groups.get(f"{role}_rollouts")
    if role_rollouts is None and rollout_repeat is not None and family_rows:
        role_rollouts = stats["groups"] * rollout_repeat
    stats_data = {
        "prompt_groups": stats["groups"],
        "generated_tokens": stats["generated_tokens"],
        "effective_advantage_groups": stats["effective_advantage_groups"],
        "semantic_mixed_groups": stats["semantic_mixed_groups"],
        "format_failures": stats["reward_format"],
        "course_unextracted": (
            role_rollouts - stats["v4_course_extracted"]
            if role_rollouts is not None and "v4_course_extracted" in stats else None
        ),
        "early_answer_boxes": stats.get("v4_early_answer_box"),
        "truncated": stats.get("v4_output_truncated"),
        "unknown": stats["unknown_rollouts"],
        "reward_false_refusals": stats["reward_false_refusal"] if role == "numeric" else None,
    } if family_rows else dict.fromkeys(TASK_KEYS)
    stats_data["actor_tokens"] = groups.get(f"{role}_actor_tokens")
    recorded = {f"{role}_{name}": number(value) for name, value in stats_data.items()}
    return recorded


def arm_records(run):
    observed = defaultdict(dict)
    last_modified = {}
    for kind in ("generations", "outer"):
        for session, row in logfile_records(run, kind):
            key = session, row["outer"]
            if kind in observed[key]:
                raise ValueError(f"Duplicate {kind} telemetry for outer {row['outer']}")
            observed[key][kind] = row
            if session not in last_modified:
                directory, suffix = session
                last_modified[session] = (directory / f"{kind}-{suffix}").stat().st_mtime_ns

    sessions = sorted(last_modified, key=lambda session: (last_modified[session], str(session)))
    session_number = {session: index for index, session in enumerate(sessions, start=1)}
    result = []
    for (session, outer), evidence in observed.items():
        actor = evidence.get("outer", {})
        generation = evidence.get("generations", {})
        primary = number(generation.get("generated_tokens"))
        crosscheck = number(actor.get("generated_tokens"))
        updates = number(actor.get("campaign_optimizer_calls"))
        counts = actor.get("groups", {})
        rollouts = number(generation.get("rollouts", counts.get("rollouts")))
        prompts = number(counts.get("prompt_groups"))
        repeat = rollouts / prompts if rollouts is not None and prompts else None

        if not actor:
            status = "generation_only"
        elif "actor_failure" in actor:
            status = "actor_error"
        elif actor.get("actor_update_skipped"):
            status = "skipped"
        elif updates:
            status = "updated"
        else:
            status = "update_unverified"
        result.append({
            "session": session_number[session],
            "outer": outer,
            "arm_step": outer - (FIRST_OUTER - 1),
            "status": status,
            "rollout_policy_outer": number(actor.get("rollout_policy_outer")),
            "rollouts": rollouts,
            "generated_tokens": primary if primary is not None else crosscheck,
            "generation_ledger_present": bool(generation),
            "generation_token_mismatch": primary is not None and crosscheck is not None and primary != crosscheck,
            "optimizer_updates": updates,
            **{name: number(actor.get(name)) for name in ACTOR_KEYS},
            **{name: number(counts.get(name)) for name in GROUP_KEYS},
            **{name: value for role in ROLES for name, value in task_statistics(actor, role, repeat).items()},
        })
    return sorted(result, key=lambda row: (row["session"], row["outer"]))


def checkpoint_steps(run):
    corners = set()
    for directory in [run, *run.glob("native*")]:
        for receipt in directory.glob("checkpoints/global_step_*/campaign-checkpoint.json"):
            outer = int(receipt.parent.name.removeprefix("global_step_"))
            if FIRST_OUTER <= outer <= LAST_OUTER:
                with receipt.open(encoding="utf-8") as stream:
                    data = json.load(stream)
                if data["outer"] == outer and all((receipt.parent / name).is_file() for name in data["files"]):
                    corners.add(outer)
    return sorted(corners)


def job_records(path, arm_jobs):
    selected = {job for jobs in arm_jobs.values() for job in jobs}
    ledger = defaultdict(dict)
    for event in events(path):
        job, phase = event.get("job"), event.get("event")
        if job in selected and phase in ("start", "end"):
            if phase in ledger[job]:
                raise ValueError("Duplicate start or end record for an assigned ledger job")
            ledger[job][phase] = event

    result = []
    for arm, jobs in arm_jobs.items():
        for index, job in enumerate(jobs, start=1):
            start, end = ledger[job].get("start", {}), ledger[job].get("end", {})
            elapsed = number(end.get("charged_seconds"))
            exit_code = number(end.get("exit"))
            if end and (elapsed is None or elapsed < 0 or exit_code is None):
                raise ValueError(f"Incomplete terminal cost record for {arm} attempt {index}")
            result.append({
                "arm": arm,
                "job_attempt": index,
                "state": "ended" if end else "active" if start else "unobserved",
                "start_utc": start.get("utc"),
                "end_utc": end.get("utc"),
                "exit_code": exit_code,
                "charged_gpu_seconds": elapsed,
            })
    return result


def summarize(rows, costs, checkpoints):
    update_counts = Counter(row["outer"] for row in rows if row["status"] == "updated")
    status_counts = Counter(row["status"] for row in rows)
    evidence_missing = sum(row["generated_tokens"] is None for row in rows)
    generated = sum(row["generated_tokens"] or 0 for row in rows)
    matched_update_tokens = sum(row["generated_tokens"] or 0 for row in rows if row["status"] == "updated")
    terminal = [job for job in costs if job["state"] == "ended"]
    return {
        "logged_generation_attempts": len(rows) - evidence_missing,
        "generation_attempts_by_outcome": dict(sorted(status_counts.items())),
        "generated_tokens": generated,
        "tokens_without_observed_update": generated - matched_update_tokens,
        "actor_telemetry_as_token_source": sum(
            not row["generation_ledger_present"] and row["generated_tokens"] is not None for row in rows
        ),
        "generation_token_crosscheck_mismatches": sum(row["generation_token_mismatch"] for row in rows),
        "attempts_without_token_evidence": evidence_missing,
        "unique_outers_with_update": len(update_counts),
        "optimizer_updates_across_all_attempts": sum(row["optimizer_updates"] or 0 for row in rows),
        "outers_with_updates_in_multiple_attempts": sorted(outer for outer, n in update_counts.items() if n > 1),
        "checkpoint_receipts_with_files": checkpoints,
        "charged_gpu_seconds": sum(job["charged_gpu_seconds"] for job in terminal) if terminal else None,
        "gpu_jobs_ended": len(terminal),
        "gpu_jobs_failed": sum(job["exit_code"] != 0 for job in terminal),
        "gpu_jobs_active": sum(job["state"] == "active" for job in costs),
        "gpu_jobs_unobserved": sum(job["state"] == "unobserved" for job in costs),
    }


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def compact(value):
    if value is None:
        return "—"
    if isinstance(value, list):
        return ", ".join(map(str, value)) or "—"
    if isinstance(value, int):
        return f"{value:,}"
    if value == 0:
        return "0"
    if abs(value) < 0.001:
        return f"{value:.2e}"
    return f"{value:,.4g}"


def chart(data, title, metric):
    series = []
    for arm, rows in data.items():
        groups = defaultdict(list)
        for row in rows:
            value = row.get(metric)
            if value is not None:
                groups[row["session"]].append((row["outer"], value))
        series.extend((arm, steps) for steps in groups.values())
    if not series:
        return f"<section class='chart'><h2>{escape(title)}</h2><p>尚无观测。</p></section>"

    low = min(value for _, entries in series for _, value in entries)
    high = max(value for _, entries in series for _, value in entries)
    pad = (high - low) * 0.08 or abs(high) * 0.05 or 0.1
    y_min, y_max = low - pad, high + pad
    left, right, top, bottom = 67, 458, 15, 142

    def x(outer):
        return left + (right - left) * (outer - FIRST_OUTER) / (LAST_OUTER - FIRST_OUTER)

    def y(value):
        return bottom - (bottom - top) * (value - y_min) / (y_max - y_min)

    elements = []
    for tick in sorted({low, (low + high) / 2, high}):
        position = y(tick)
        elements.append(f"<path d='M{left} {position:.2f}H{right}' class='gridline'/>"
                        f"<text x='{left - 7}' y='{position + 4:.2f}' text-anchor='end'>{compact(float(tick))}</text>")
    for outer in (17, 20, 24, 28, 32):
        position = x(outer)
        elements.append(f"<path d='M{position:.2f} {top}V{bottom}' class='gridline'/>"
                        f"<text x='{position:.2f}' y='{bottom + 16}' text-anchor='middle'>{outer}</text>")

    for arm, entries in series:
        label, color = ARMS[arm]
        for (previous_outer, previous_value), (outer, value) in zip(entries, entries[1:]):
            if outer == previous_outer + 1:
                elements.append(f"<path d='M{x(previous_outer):.2f} {y(previous_value):.2f} "
                                f"L{x(outer):.2f} {y(value):.2f}' stroke='{color}' stroke-width='2' fill='none'/>")
        for outer, value in entries:
            elements.append(f"<circle cx='{x(outer):.2f}' cy='{y(value):.2f}' r='3' fill='{color}'>"
                            f"<title>{label} · 外批 {outer} · {compact(value)}</title></circle>")
    label = escape(title)
    return (f"<section class='chart'><h2>{label}</h2>"
            f"<svg viewBox='0 0 472 168' role='img' aria-label='{label}，按全局外批绘制'>"
            f"{''.join(elements)}</svg></section>")


STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#171b1e;color:#eef2f1;font:15px/1.55 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1440px;margin:auto;padding:36px clamp(16px,4vw,56px) 52px}
header{display:flex;align-items:flex-end;justify-content:space-between;gap:18px;flex-wrap:wrap}
h1{font-size:clamp(24px,4vw,39px);margin:0;font-weight:640;letter-spacing:-.035em}
h2{font-size:16px;font-weight:640}
p{margin:.5em 0;color:#bbc6c4}
.legend{display:flex;gap:18px;padding:0;margin:0;list-style:none}
.legend span{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.table{overflow:auto;border:1px solid #3b4448;border-radius:9px;margin-top:22px}
table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:10px 14px;border-bottom:1px solid #343b3f}
tbody tr:last-child td{border-bottom:0}
th{color:#aebdba;font-size:13px;font-weight:600;background:#252c2f}
th:first-child,td:first-child{text-align:left}
.chart-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,370px),1fr));gap:16px;margin-top:18px}
.chart{min-width:0;background:#22282b;border:1px solid #374146;border-radius:9px;padding:12px 14px 5px}
.chart h2{margin:0 0 8px}
.chart svg{width:100%;display:block;max-height:210px}
.chart text{fill:#b7c2c0;font:11px system-ui,sans-serif}
.gridline{stroke:#475057;stroke-opacity:.75;fill:none}
a{color:#c2dcfd}
.footer{margin-top:18px;font-size:13px}
"""


CHARTS = (
    ("实际优化器学习率", "h1_lr_used"),
    ("梯度 L2 范数", "grad_norm"),
    ("梯度缩放系数", "h1_gradient_scale"),
    ("梯度裁剪标记", "h1_gradient_clipped"),
    ("采样参数最大绝对位移", "campaign_probe_max_delta"),
    ("参考策略 KL 估计", "kl_loss"),
    ("更新前策略熵", "policy_entropy"),
    ("平均 importance ratio", "importance_ratio_mean"),
    ("策略 clip fraction", "pg_clipfrac"),
    ("普通数学语义正负组", "numeric_semantic_mixed_groups"),
    ("欠定语义正负组", "witnessed_none_semantic_mixed_groups"),
    ("普通数学 actor 有效 token", "numeric_actor_tokens"),
    ("欠定 actor 有效 token", "witnessed_none_actor_tokens"),
    ("原生中心化有残差的常数奖励组", "constant_known_groups_with_native_residual"),
    ("每外批生成 token", "generated_tokens"),
)

SUMMARY_COLUMNS = (
    ("真实更新外批", "unique_outers_with_update"),
    ("生成尝试", "logged_generation_attempts"),
    ("实际生成 token", "generated_tokens"),
    ("未见更新的生成 token", "tokens_without_observed_update"),
    ("记账 GPU 秒", "charged_gpu_seconds"),
    ("失败作业", "gpu_jobs_failed"),
    ("进行中作业", "gpu_jobs_active"),
    ("未见成本回执", "gpu_jobs_unobserved"),
    ("已见 checkpoint 回执", "checkpoint_receipts_with_files"),
)


def render(data, summaries):
    chart_html = "".join(chart(data, title, field) for title, field in CHARTS)
    legend = "".join(f"<li><span style='background:{ARMS[arm][1]}'></span>{ARMS[arm][0]}</li>" for arm in data)
    headers = "".join(f"<th scope='col'>{title}</th>" for title, _ in SUMMARY_COLUMNS)
    totals = []
    for arm, row in summaries.items():
        values = "".join(f"<td>{compact(row[field])}</td>" for _, field in SUMMARY_COLUMNS)
        totals.append(f"<tr><td><a href='{arm}.csv'>{ARMS[arm][0]}</a></td>{values}</tr>")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H1 学习率训练动态</title><style>{STYLE}</style></head><body><main>
<header><div><h1>H1 学习率训练动态</h1><p>共同起点为第 16 外批，比较第 17–32 外批。</p></div>
<ul class="legend" aria-label="实验臂">{legend}</ul></header>
<div class="table"><table><thead><tr><th scope="col">实验臂</th>{headers}</tr></thead>
<tbody>{''.join(totals)}</tbody></table></div>
<p class="footer">曲线在同一次训练调用的相邻外批之间连线。参数位移为探针样本最大绝对变化。
成本来自作业结束回执，原始生成记录优先于 actor 端 token 计数。
<a href="cost.csv">作业成本表</a> · <a href="summary.json">汇总明细</a></p>
<div class="chart-grid">{chart_html}</div></main></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=2, metavar=("ARM", "RUN_DIR"), action="append", required=True)
    parser.add_argument("--job", nargs=2, metavar=("ARM", "JOB_ID"), action="append", default=[])
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arm_paths = dict(args.arm)
    assigned_jobs = [job for _, job in args.job]
    if set(arm_paths) - ARMS.keys() or len(arm_paths) != len(args.arm):
        parser.error("Assign each of low, control and high at most once")
    if any(arm not in arm_paths for arm, _ in args.job) or len(set(assigned_jobs)) != len(assigned_jobs):
        parser.error("Assign each exact cost job ID to one configured arm")
    if any(not Path(run).is_dir() for run in arm_paths.values()):
        parser.error("Each configured run directory must exist")

    arm_jobs = defaultdict(list)
    for arm, job in args.job:
        arm_jobs[arm].append(job)
    costs = job_records(args.ledger, arm_jobs)
    data = {arm: arm_records(Path(arm_paths[arm])) for arm in ARMS if arm in arm_paths}
    summaries = {
        arm: summarize(rows, [job for job in costs if job["arm"] == arm], checkpoint_steps(Path(arm_paths[arm])))
        for arm, rows in data.items()
    }

    args.output.mkdir(parents=True)
    cost_fields = ("arm", "job_attempt", "state", "start_utc", "end_utc", "exit_code", "charged_gpu_seconds")
    row_fields = ("session", "outer", "arm_step", "status", "rollout_policy_outer", "rollouts", "generated_tokens",
                  "generation_ledger_present", "generation_token_mismatch", "optimizer_updates", *ACTOR_KEYS,
                  *GROUP_KEYS, *(f"{role}_{name}" for role in ROLES for name in TASK_KEYS))
    for arm, rows in data.items():
        write_csv(args.output / f"{arm}.csv", rows, row_fields)
    write_csv(args.output / "cost.csv", costs, cost_fields)
    (args.output / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output / "report.html").write_text(render(data, summaries), encoding="utf-8")


if __name__ == "__main__":
    main()
