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

## 用 VS Code 运行

队员可在校内通过 VS Code Remote-SSH 生成冻结 D0，运行 20 步验收或完整首轮 All-linear LoRA，并查看日志和重载证据。[D0 队员复跑手册](docs/TEAM_D0.md) · [训练 Issue #5](https://github.com/12412825-collab/LLM-final-group3/issues/5)

```sh
git clone https://github.com/12412825-collab/LLM-final-group3.git
cd LLM-final-group3
code .
```

选择 Python 3.11 或 3.12。在命令面板运行 **Tasks: Run Task**，选择 **STA324 · 运行单元测试** 或 **STA324 · 运行 TOY 演示**。这两个任务只需 Python 标准库。TOY 是合成演示，正式 E000 在获准环境按固定配置运行。[VS Code、校内 SSH 与 Colab](docs/RUNNERS.md) · [E000 评测协议](docs/E000_BASE_BENCHMARK.md)

## 项目文件与数据

| 目录 | 内容 |
| --- | --- |
| `src/sta324/` | Base 生成、输入校验、答案提取与评分 |
| `scripts/`、`tests/` | 资产审计、TOY 演示与单元测试 |
| `config/`、`.vscode/` | 评测配置示例和工作区任务 |
| `docs/`、`.github/` | 数据规则、运行手册、实验记录模板、协作模板和 CI |

真实训练集、验证集、权重、逐题预测以及凭据留在授权存储，通过本机环境变量配置。正式 SFT 需要核实课方发放的 100K 原包或校验值。1,000 条验证集仅用于评测。[数据与制品管理](docs/DATASETS.md) · [课程规则](docs/COMPLIANCE.md)
