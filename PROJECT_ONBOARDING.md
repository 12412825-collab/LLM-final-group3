# STA324 Group 3 项目接入

2026-12-10 核对了远程分支、标签、最近 40 个提交和 GitHub PR #6–#23。18 个 PR 当时均开放。本文依据公开代码与组员报告，未独立读取私有平台回执、权重或当日服务器日志。

## 当前选模结论

| 候选 | 本地公开验证 | 官方公开验证 | 证据与限制 |
| --- | --- | --- | --- |
| 课程 Base | 组内历史协议有多个版本 | 38.50% 为成员提供的历史参考 | 本次未取得 Base 平台原始回执 |
| N1-control | 历史 379/1000，后续匹配对照 371/1000 | 未核实 | 比较必须标注协议和对照权重 |
| Raschka 原冠军 | 432/1000 | 460/1000 | #14 报告本地结果，#16、#17 回报官方成绩 |
| FullB | 449/1000 | **461/1000** | 截至本次核查，组内记录保留的最高官方成绩。平台最终选件仍需有权限者核实 |

FullB 对上一冠军在本地同题比较中新增 68 道、丢失 51 道，官方多答对 1 道。12 月 7 日的最新手记保留单遍小档 DFT 作为研究对照，没有更新官方冠军。公开验证成绩不能代替隐藏测试三次平均分。[FullB 续训报告](https://github.com/12412825-collab/LLM-final-group3/pull/17) · [训练决策手记](https://github.com/12412825-collab/LLM-final-group3/blob/22843aa/docs/WRITEUP.md)

## 从哪条分支取代码

| PR | 已经完成的工作 | 可复用内容 |
| --- | --- | --- |
| #6–#8、#10 | 资产审计、5090 上的 D0 LoRA、导出重载、来源隔离的数据发布和运行兼容 | #7 的快速上手、环境检查、GPU 作业手册；#8 的来源分组与 release；#10 的训练输入适配 |
| #9、#11–#13 | SFT、拒绝采样微调、可回答性和 N1 对照 | 可信终值、过程监督、按来源配对的评测。历史 435 候选在 #14 中列为隔离 |
| #14–#17 | Raschka 全参 No-KL GRPO、Data v4 CPU 契约检查、FullB 扩量与续训 | #14 的训练器和独立重载；#15 队列契约；#16 保守奖励、可回答性对照；#17 配对复盘 |
| #18–#20 | 标量答案恢复、单位检查、e14 停止保持、上游原生 TRL 实跑 | `reward_scoped.py`、Math-Verify 与精确有理数校验；#20 的原生训练入口及配置 |
| #21–#23 | 数据驱动全参 SFT、DFT 和等步数复训记录、可恢复广覆盖 SFT | #21 的来源隔离对照；#22 手记汇总后续结果；#23 的分段训练、恢复、导出和预选评测 |

主分支的 `src/sta324/` 提供生成、答案提取及评分，`config/` 放配置样例，`scripts/` 提供审计和演示，`tests/` 与 GitHub Actions 用合成数据检验行为。主分支 CI 在 Windows 和 Ubuntu 上运行 Python 3.11、3.12。训练分支各自固定依赖和私有清单，基础 checkout 不包含每个 PR 的训练器。通过个人 worktree 或 `git show <提交>:<路径>` 取对应版本。[仓库](https://github.com/12412825-collab/LLM-final-group3) · [全部 PR](https://github.com/12412825-collab/LLM-final-group3/pulls)

## RLVR 与最新训练路线

1. **Raschka 复现。** 每题八条在线轨迹，完整可判定且回报有差异的组才更新，复用上游优势标准化，整模 AdamW，无 KL 项。#14 在 100 次尝试中实际更新三次，入选点有两次有效更新。FullB 是完整组路线后续候选。#17 续训的四次新增有效更新均来自算术，最后七个新来源没有提供可判定的负例。不能以采样数代替有效更新数。[#14](https://github.com/12412825-collab/LLM-final-group3/pull/14) · [#16](https://github.com/12412825-collab/LLM-final-group3/pull/16) · [#17](https://github.com/12412825-collab/LLM-final-group3/pull/17)
2. **Data v4。** CPU 发布校验包含来源、canonical ID、题族、分割、答案单位和验证证据。欠定题配对保留两个不同可行目标值。续训保留已消费前缀的内容与顺序。可直接复用 `experiments/raschka_nokl/pool_preflight.py`。CPU 校验通过只说明发布包满足契约。[#15](https://github.com/12412825-collab/LLM-final-group3/pull/15)
3. **成熟框架。** #20 已用 TRL 1.18.0 的 SFTTrainer 和 GRPOTrainer 实跑，Math-Verify 0.8.0 辅助验证。4 和 8 个采样的两臂各跑 75 个优化批次，在新冻结的 24 个来源均得 2/24，FullB 为 6/24。该次环境记录列出 Torch 2.13.0+cu130、vLLM 0.29.0，报告当时未装 veRL。截至本次核查未找到更新的 veRL 实跑证据。[#20](https://github.com/12412825-collab/LLM-final-group3/pull/20)
4. **广覆盖监督。** #23 的 `experiments/native_trl/run_broad.sh` 通过组内调度器分段训练、按里程碑导出和评测，`train_broad.py` 验证并恢复优化器、调度器和随机状态。它依赖私有 release、冻结评测入口和已确认的资产路径。#22 的后续记录完成广覆盖和原生 DFT 对照，小档单遍在独立复核上优于扩量、重复曝光，两条扩量路线均未晋升。[#23](https://github.com/12412825-collab/LLM-final-group3/pull/23) · [#22](https://github.com/12412825-collab/LLM-final-group3/pull/22)

## 失败路线与证据边界

- #16 的 83 次更新可回答性 SFT 出现停止退化。FullB 在本地欠定子集正确拒答为 0/130。改奖励要同时报告正常停止率、错误拒答率及来源隔离的数学正确率。
- #18 增加可判定轨迹，预选候选与 FullB 在新来源上同为 7/13。#19 改善了自然停止，但新面板最终为 7/27，对照 FullB 为 9/27。两者均未取代官方候选。[#18](https://github.com/12412825-collab/LLM-final-group3/pull/18) · [#19](https://github.com/12412825-collab/LLM-final-group3/pull/19)
- 已知原始 CPT 配方停止行为退化，修订版改变了不止一个因素。组内手记把新 CPT 试验列为等待课程许可。扩大 SFT 的代数收益、训练损失下降、内部题答对数都需要独立来源的自由生成复核。[#21](https://github.com/12412825-collab/LLM-final-group3/pull/21) · [复训手记](https://github.com/12412825-collab/LLM-final-group3/blob/22843aa/docs/WRITEUP.md)

## 课程规则与复现

只用课方 Qwen3-0.6B-Base、配套 tokenizer 和模板，以及指定 100K 或合规派生数据。本机 JSONL 的 SHA-256 与组内已认证原包成员哈希相同。外部模型可辅助编写脚本；实际训练样本的生成、改写、模型标注或模型打分统一使用课方指定模型。原始数据、权重、逐题预测、回执、私有主机信息和凭据留在授权存储。

按最新课规，公开验证及隐藏测试的 **9012 是输入与输出总长度**。渲染时使用课程模板与 `add_generation_prompt=True`，单模型、每题生成一次、vLLM 0.31.0、BF16、温度 0、top_p 1；单框最终答案、数值绝对差 ≤ 1e-9。正式评测禁用检索、工具、多采样、投票和外部 API。隐藏测试取三轮准确率算术平均。历史手册有“9012 个生成 token”的表述，执行时依新规扣除实际提示长度。#14 的 `evaluate.py` 已实现逐题扣除；冻结旧评分器供历史回放，版本与提取规则需在新报告中明示。课程平台通过 SFTP 上传并选定模型；公开 Git 仓库传代码和脱敏汇总。[评测实现与历史设置](https://github.com/12412825-collab/LLM-final-group3/blob/1df3f02/experiments/raschka_nokl/EVALUATION.md)

## 推荐个人任务：官方协议的 CPU 回归检查

选方向 E。公开 Issue #2 已有评分实现及合成测试，列出待认领的独立复核；PR #20 已做框架复现，#21–#23 已做多条监督训练对照。建议在组内确认分工后承担评分协议复核，避免重复训练。私下进行的任务分配无法从公开记录判断。[Issue #2](https://github.com/12412825-collab/LLM-final-group3/issues/2)

复用 #14 的生成配置、CPU replay 和 #6 的冻结评分器。先用离线合成样例覆盖答案框、分数与小数、1e-9 边界、重复题行、缺失终值和逐题剩余 token 预算，记录旧实现与课规的差异。资源为本地 Python 3.12、固定提交，长度测试需要获准的课程 tokenizer。后续经授权才回放组内私有运行产物。交接给评测负责人一份版本化测试、配置/评分器哈希、用例通过数和差异汇总，由非作者复审；私有逐题记录不进入 PR。
