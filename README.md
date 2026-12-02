# STA324 数学大模型后训练 · 第 3 组

用 `Qwen3-0.6B-Base` 建立可复现的 E000 基准，使用课方指定的 100K 训练子集做 SFT，再以同一评测口径复评。

## 协作看板

[全部任务](https://github.com/12412825-collab/LLM-final-group3/issues) · [里程碑](https://github.com/12412825-collab/LLM-final-group3/milestones) · [拉取请求](https://github.com/12412825-collab/LLM-final-group3/pulls) · [持续集成](https://github.com/12412825-collab/LLM-final-group3/actions)

| 阶段 | 任务队列 |
| --- | --- |
| 待排期 / 可开始 | [Backlog](https://github.com/12412825-collab/LLM-final-group3/issues?q=is%3Aissue+is%3Aopen+label%3A%22status%3Abacklog%22) · [Ready](https://github.com/12412825-collab/LLM-final-group3/issues?q=is%3Aissue+is%3Aopen+label%3A%22status%3Aready%22) |
| 执行 / 审阅 | [In progress](https://github.com/12412825-collab/LLM-final-group3/issues?q=is%3Aissue+is%3Aopen+label%3A%22status%3Ain-progress%22) · [Review](https://github.com/12412825-collab/LLM-final-group3/issues?q=is%3Aissue+is%3Aopen+label%3A%22status%3Areview%22) |
| 阻塞 / 完成 | [Blocked](https://github.com/12412825-collab/LLM-final-group3/issues?q=is%3Aissue+is%3Aopen+label%3Ablocked) · [Done](https://github.com/12412825-collab/LLM-final-group3/issues?q=is%3Aissue+is%3Aclosed+label%3A%22status%3Adone%22) |

四个角色为数据、评测、训练和集成。组员先认领 Issue，从 `main` 创建 `codex/<issue-id>` 分支，在 PR 中附上测试和验收证据，由一位非作者审查后合并。[分工与验收](docs/PROJECT_PLAN.md) · [首批五项任务](docs/FIRST_ISSUES.md)

## 快速开始

首次接入请使用 [QUICKSTART](QUICKSTART.md)。它覆盖 Windows 一次配置、Linux/macOS、无交互 SSH 和只读环境检查。已有环境可直接用 [D0 复跑](docs/TEAM_D0.md) 或 [GPU 排期、诊断和评测](docs/GPU_JOBS.md)。

## 当前进展

- 课方 100K 已认证。成员电脑上的 BatchMode SSH 已接入 Group 3 RTX 5090。各队友分别完成自己的认证验收。
- 真实 D0 192 步 all-linear LoRA 已导出并通过独立重载。同卡内部 dev 中 Base **21/48**、候选 **36/48**，75% 属于固定内部 48 题。
- R1 真实诊断中 Base **8/8 遇 EOS**、候选 **8/8 触顶**。参考答案末尾 EOS 概率中位数为 **79.65% → 0.0422%**。R2 BF16/vLLM 小批候选 **8/8 到达 9,012 个生成 token**。
- 候选课程 1,000 题与首交待完成。下一步是停止行为修复、课程全量评测和可信应用题 QA/CoT。 [团队交接](HANDOFF.md) · [实验登记](experiments/README.md)

## 项目文件与数据

| 目录 | 内容 |
| --- | --- |
| `src/sta324/` | Base 生成、输入校验、答案提取与评分 |
| `scripts/`、`tests/` | 资产审计、TOY 演示与单元测试 |
| `config/`、`.vscode/` | 评测配置示例和工作区任务 |
| `docs/`、`.github/` | 数据规则、运行手册、实验记录模板、协作模板和 CI |

真实训练集、验证集、权重、逐题预测以及凭据留在授权存储，通过本机环境变量配置。正式 SFT 使用已核验的课方 100K，复跑时校验冻结来源清单。1,000 条验证集仅用于评测。[数据与制品管理](docs/DATASETS.md) · [课程规则](docs/COMPLIANCE.md)
