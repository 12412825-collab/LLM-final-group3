# Group 3 远端作业

## 个人 checkout 和共享资产

每位组员保留自己的 Git 分支、worktree、远程 checkout、配置、run_id、日志、预测和 checkpoint。共享课方 Base、认证训练 ZIP、冻结模板，以及同一代码版本的训练与评分入口。课方主机地址、账号、实际路径和逐题输出只走获准私有渠道。禁止 JupyterLab 和桌面自动化。

课程镜像已验证的环境为 Python 3.12.3、PyTorch `2.13.0+cu130`、Transformers `5.15.0`、PEFT `0.21.3` 和 vLLM `0.29.0`。打开获准的个人远程目录。若有可用 Git，在该目录用团队提交建立 checkout。远端缺 Git 或无法访问 GitHub 时，从自己的本机 worktree 用 `git bundle create code.bundle HEAD` 创建代码包，经获准 SSH 通道传至个人私有目录。用组内核验的个人 Git 工具在远端 `git clone code.bundle NEW_PERSONAL_CHECKOUT`，再核对 `git rev-parse HEAD` 与本机一致。在共享环境不用包管理器安装整套依赖。D0 训练记录真实 Git commit，因此需要可用 Git 和自己的 checkout。

## 排期与日志

在团队私有登记中保留下表字段。用 [训练 Issue #5](https://github.com/12412825-collab/LLM-final-group3/issues/5) 协调可公开的时段、用途和状态。开跑前核对预约和实际进程。GPU 空闲时也可能已有预约。

| 使用者 | run_id | 开始时间及区时 | 预计占用 | 任务 | 私有日志和 checkpoint | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| 个人标识 | 独立编号 | 日期、时间、时区 | 时长 | 训练或评测 | 私有记录引用 | 预约 / 运行中 / 完成 / 失败 / 已释放 |

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
command -v tmux || command -v nohup
```

`run_d0.sh` 的 `flock` 只保护同一个个人运行根目录。持有文件描述符的进程退出后内核释放锁，文件留在目录中。它不能覆盖队友预约或其他目录中的作业。遇占用联系队友，禁止中止他人任务。

服务器当前可用 `nohup`。以下命令使用本仓库的日志包装器。`STA324_JOB_ROOT` 为已获准的个人日志根目录，需在 checkout 外。用新的目录名启动任务，使用脚本打印的 PID 和路径跟踪。

```bash
job="$STA324_JOB_ROOT/d0-profile-$(date -u +%Y%m%dT%H%M%SZ)"
bash scripts/run_logged.sh "$job" bash scripts/run_d0.sh profile
tail -n 40 -f "$job/run.log"
cat "$job/pid" "$job/exit_code"
```

D0 准备、完整首轮和独立重载沿用 [D0 组员手册](TEAM_D0.md)。`run.log` 会列出 runner 的实际 `RUN_ID`、checkpoint 和逐阶段日志。断开后从本机以 `ssh -o BatchMode=yes sta324-group3` 重新连接，按相同路径读取日志。如果 `exit_code` 尚未产生且本人的 PID 已退出，登记为异常中止，保留产物并使用新 run_id。所在环境已有 tmux 时可用自己的独立会话启动同一入口。

## R1 停止行为诊断

在远程 Linux 的个人 checkout 执行。选择已获准的显卡和实际环境解释器。设置 `STA324_MODEL_DIR`、`STA324_CHAT_TEMPLATE`、`STA324_VALIDATION_JSONL` 与对应两个 SHA-256。`STA324_MERGED_MODEL` 指向经完整导出和独立重载的候选。`run` 使用新建的私有目录。

```bash
(
set -euo pipefail
py=${STA324_PYTHON:-python3}
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
umask 077
run=$(mktemp -d "$STA324_JOB_ROOT/r1.XXXXXXXX")
"$py" scripts/prepare_r1_prompts.py --base "$STA324_MODEL_DIR" \
  --template "$STA324_CHAT_TEMPLATE" --validation "$STA324_VALIDATION_JSONL" \
  --template-sha256 "$STA324_TEMPLATE_SHA256" --validation-sha256 "$STA324_VALIDATION_SHA256" \
  --output "$run/prompts"
for role in base candidate; do
  if [ "$role" = base ]; then model=$STA324_MODEL_DIR; else model=$STA324_MERGED_MODEL; fi
  "$py" scripts/probe_termination_d0.py --model "$model" --tokenizer "$STA324_MODEL_DIR" \
    --template "$STA324_CHAT_TEMPLATE" --expected-template-sha256 "$STA324_TEMPLATE_SHA256" \
    --prompts "$run/prompts/prompts.jsonl" --output-dir "$run/$role" \
    --device cuda --dtype float32 --max-new-tokens 512 --limit 8 --seed 42 \
    --stop-token-ids '[151643,151645]' --exact-d0-dev-config --run
  audit_code=0
  "$py" scripts/audit_generation.py "$run/$role/generations.jsonl" --output "$run/$role/audit.json" || audit_code=$?
  if (( audit_code > 1 )); then exit "$audit_code"; fi
done
)
```

审计器退出码 1 表示发现生成现象，2 表示输入或输出错误。八题来自评测集，使用范围限于 R1 评估。测量教师强制 EOS 概率时使用参考答案，正式生成独立运行。全部输入和逐题结果留在私有目录。

## R2 课程验证

将三个 `STA324_*` 资产变量导出给 benchmark。使用已持有的历史 E000 生成清单，或在获准时段以 `python -m sta324.generate_vllm --output NEW_BASE_JSONL` 生成近期 Base 对照。历史 E000 的 tokenizer 资产缺少当时的运行指纹，严格配对需补证或使用匹配配置跑 Base。

```bash
py=${STA324_PYTHON:-python3}
export PYTHONPATH=src STA324_MODEL_DIR STA324_CHAT_TEMPLATE STA324_VALIDATION_JSONL
eval_run=$(mktemp -d "$STA324_JOB_ROOT/r2.XXXXXXXX")
bash scripts/run_logged.sh "$eval_run/pilot" "$py" -m sta324.generate_vllm \
  --checkpoint "$STA324_MERGED_MODEL" --experiment-id SC-L32-a \
  --reference-manifest "$STA324_E000_GENERATION_MANIFEST" \
  --pilot-first-eight --output "$eval_run/pilot.jsonl" --audit-output "$eval_run/pilot.raw.jsonl"
tail -n 40 -f "$eval_run/pilot/run.log"
```

全量另开时段，用新作业目录和新文件名移除 `--pilot-first-eight`。保持 9,012 token 生成上限、完整题序和原始输出。按原评分器评测完整 1,000 题。使用实际训练清单中的 `--experiment-id`。本地记录为 `LOCAL_METRIC`。

```bash
bash scripts/run_logged.sh "$eval_run/full" "$py" -m sta324.generate_vllm \
  --checkpoint "$STA324_MERGED_MODEL" --experiment-id SC-L32-a \
  --reference-manifest "$STA324_E000_GENERATION_MANIFEST" \
  --output "$eval_run/candidate.jsonl" --audit-output "$eval_run/candidate.raw.jsonl"
# 在 full/exit_code 为 0 且生成清单已落盘时运行。
"$py" -m sta324.sc_score --validation "$STA324_VALIDATION_JSONL" \
  --predictions "$eval_run/candidate.jsonl" --manifest "$eval_run/candidate.generation.json"
```

团队指定提交人核对完整模型及平台接收格式，再把回执放在获准存储。在 [实验登记](../experiments/README.md) 只记录聚合结果、哈希和审阅状态。
