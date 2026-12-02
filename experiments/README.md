# Experiment registry

Create one Markdown record per experiment from `docs/EXPERIMENT_TEMPLATE.md` (E000 etc.). Do not include official validation problems or answers; store only aggregate results and safe IDs/hashes. Model checkpoints and raw logs are external, access-controlled artifacts.

## 最新登记

| 记录 | 环境 | 已测结果 | 验收状态 |
| --- | --- | --- | --- |
| 来源认证 | Blackboard 指定 100K | CRC 通过，100,000 条唯一记录。冻结 D0 train/dev 3,072/48 | COURSE_SOURCE_VERIFIED |
| 连接 | 成员 Windows OpenSSH Agent、Codex 终端 | BatchMode 退出码 0，实读 Group 3 RTX 5090 | 一台成员电脑通过 |
| D0-L32A-P020-001 | RTX 5090，BF16 训练 | 20 步检查与独立重载通过 | 校内实测 |
| D0-L32A-E01-001 | RTX 5090，BF16 训练 | 192 步，24,597 监督 token。完整模型独立重载通过。内部 dev Base 21/48，候选 36/48 | LOCAL_METRIC，内部 48 题 |
| R1 | 同卡 HF FP32，固定八题，512 生成 token | Base 8/8 遇 EOS，候选 8/8 触顶。教师强制 EOS 中位数 79.65% / 0.0422% | 真实停止诊断 |
| R2 小批 | RTX 5090，vLLM 0.29.0，BF16 | 冻结候选 8/8 到达 9,012 生成 token，上下文窗 9,497 | 真实小批，不计 1,000 题成绩 |
| E000 Base | 同卡 BF16/vLLM | 233/1,000 | 历史 LOCAL_METRIC |
| 候选全量与首交 | 课方协议 | 待全量评测与课程提交回执 | 待办 |

旧待认证及 GPU 未运行状态已归档。全参、应用题 CoT、RFT、DPO 和 GRPO 的课程实验待运行。 [团队交接](../HANDOFF.md) · [GPU 使用登记](../docs/GPU_JOBS.md)
