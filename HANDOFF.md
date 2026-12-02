# STA324 Group 3 团队交接

## 已有真实证据

| 阶段 | 结果 | 口径 |
| --- | --- | --- |
| 课程数据 | 课方 100K 原包来源、哈希、CRC 和 100,000 条唯一记录已认证 | `COURSE_SOURCE_VERIFIED`。冻结 D0 train/dev 为 3,072/48，见 [来源清单](config/d0.course-source.json)。 |
| SSH | 一台成员电脑的 Windows SSH Agent 与 Codex 终端 BatchMode 验收通过 | 使用现有个人公钥认证，实读 Group 3 RTX 5090。其他成员各自完成登记和验收。 |
| D0 | 20 步验收及 192 步 all-linear LoRA 已完成。冻结候选 `D0-L32A-E01-001` 已导出完整模型，通过独立 CPU 重载 | 同卡固定 48 题内部 dev 中 Base **21/48**，候选 **36/48**。候选 75% 属于内部 dev。 |
| R1 | 同一固定八题，Base **8/8 遇 EOS**，候选 **8/8 触及 512 token** | HF FP32 贪心诊断。参考答案末尾教师强制 EOS 概率中位数为 Base **79.65%**、候选 **0.0422%**。实际 D0 BF16 批次的 EOS 监督审计通过。 |
| R2 | 冻结候选 BF16/vLLM 小批 **8/8 达到 9,012 生成 token** | 独立小批，保留完整 continuation。当地 vLLM 总窗口为 9,497 token。 |
| 课程验证与提交 | 历史 Base E000 本地为 **233/1,000**。候选完整 1,000 题与首次提交待完成 | 小批和内部 dev 属于本地证据。平台评分和回执单独登记。 |

R1 将课方验证八类各第一题冻结用于诊断。参考答案教师强制只用来测 EOS 概率。验证题、答案、原始 token、预测、训练数据、完整日志和权重留在授权私有存储。

`DATA_PROVENANCE_PENDING` 和校内 GPU 未运行的描述属于 Phase 1 早期记录。新的应用题 short/CoT、全参、RFT、DPO 和 GRPO 仍待实测。

## 当前团队任务

负责人和非作者审查人由组员在现有 Issue 认领。四条线可并行，GPU 作业按组内时段串行。

| 任务线 | 负责人 | 依赖 | 验收与交付物 |
| --- | --- | --- | --- |
| A 环境与快速配置 · [#1](https://github.com/12412825-collab/LLM-final-group3/issues/1) | 待认领 | 课方账号、网络和公钥登记 | 每位成员完成 BatchMode 和环境检查，回填脱敏状态。 |
| B 数据提取与可信 QA/CoT · [#4](https://github.com/12412825-collab/LLM-final-group3/issues/4) | 待认领 | 冻结的认证 100K 与旧 D0 分组 | 同篇来源题干、独立核验的终值与推导、排除旧 D0 连通来源或题族后的配对样本和可复跑清单。CPU 审计已定位旧提取 `408 → 404 → 0` 的过滤缺口，找到 10 道终值可独立复算的候选。 |
| C SFT 与停止行为改进 · [#5](https://github.com/12412825-collab/LLM-final-group3/issues/5) | 待认领 | R1/R2、可信数据和组内 GPU 时段 | 保留冻结 D0，先验证一项停止修正。独立复现 20 步训练、导出和重载。记录更新数、监督 token、指标与新候选哈希。 |
| D 统一评测和课程提交 · [#2](https://github.com/12412825-collab/LLM-final-group3/issues/2)、[#3](https://github.com/12412825-collab/LLM-final-group3/issues/3) | 待认领 | 冻结候选和固定协议、团队指定提交人 | 全 1,000 题保留分母，用原评分器比较匹配 Base。单独登记本地分数和课程平台回执。 |

新成果在个人分支和独立 worktree 上提交，沿用 Phase 1 目标分支及非作者审阅机制。 [快速上手](QUICKSTART.md) · [实验登记](experiments/README.md) · [协作 PR #7](https://github.com/12412825-collab/LLM-final-group3/pull/7)
