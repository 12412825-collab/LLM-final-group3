# H 线训练文献备忘

## H1 学习率筛选

- Mao 在单张 RTX 5090 上用 veRL 0.7.1、学习率 1e-6、T=0.7、K=10 训练 Qwen3-0.6B。1,772 道筛选数学题上的基础模型直接 GRPO 从 38.2% 到 46.6%。后来混合数据、奖励和采样配置共同改变，最终在其验证集达到 55.2%，欠定识别 69.2%，可解误拒 4.3%。H1 以其初始学习率为对照依据，最终成绩只用作外部参考。 [Mao，Phase 2–4 与 Final Results](https://www.maokaicheng.me/en/blog/grpo-math-reasoning)
- Arnal 等在 §5.4 先消融无回放基线的学习率，再以固定计算量比较各配置。附录 Figure 8 比较从 6.67e-8 到 7.59e-7 的七档，每档至少四个种子，展示中位数、四分位距和各条曲线。作者在 0.6B 上选 3.37e-7 平衡训练速度和稳定性。§D.2 使用恒定 Adam、K=16、T=1、对称 clip 0.2、无 KL，且关闭 Qwen3-0.6B 的权重绑定。评估 Pass@1 使用 T=0.1、top-p=0.95。用户资料中的 §10.2 对应 HTML 目录第 10 项下的 B.2 推理进程伪代码，优化细节在 §D.2。H1 的 3.4e-7 取其近似值，1e-6 和 2e-6 超出 Figure 8 的扫描范围。 [§5.4](https://arxiv.org/html/2604.08706#S5.SS4) [§B.2](https://arxiv.org/html/2604.08706#A2.SS2) [§D.2](https://arxiv.org/html/2604.08706#A4.SS2) [Figure 8](https://arxiv.org/pdf/2604.08706#page=29)
- JustRL 在两个 1.5B 模型上维持恒定 1e-6、T=1、K=8、importance ratio 裁剪范围 0.8–1.28、256 prompt batch、64 PPO minibatch、15k 回答长度上限，无 KL 或熵奖励。两个累加消融在同数据各训练超过 3,000 步。基线、加超长惩罚、再加替代验证器的 AIME24 采样准确率约为 55%、50%、45%，修改臂熵约 0.5–0.6，基线约 1.2–1.4。替代验证器只在超长惩罚背景上测试。沿用 H1 冻结奖励和现有学习率调度可保持解释清晰，评估仍用课程 greedy。 [JustRL，Training Setup 与 Ablation Studies](https://iclr-blogposts.github.io/2026/blog/2026/justrl/)
- H1 从第 16 步同一完整状态出发，核对 actor 权重、Adam moments、优化器步数、scheduler、RNG、dataloader 和冻结题序。比较消费外批 17–32 的 Low 3.4e-7、Control 1e-6 和按预算安排的 High 2e-6。核验首个 actor 更新前的参数组 LR 以及各次 scheduler 更新之后的实际 LR。第 24、32 个全局外批对各臂使用同一课程协议做配对，记录实际生成 token 和各源隔离分层。A 线的 16–32 只有在完整父状态、恢复行为和监控合同匹配时可作 Control。

## H2 温度与 K 的有限采样

- DAPO 在 Qwen2.5-32B 上依次加入长输出过滤、clip 高端放宽至 0.28、软超长惩罚、token 级损失、动态采样。动态采样补足语义命中率在 0 和 1 之间的题组，训练更新与生成成本须分别记账。H2 量化混合组对于每万生成 token 的产出，后续筛选才检验动态题槽分配。 [DAPO，§3.1–3.4 与 Table 1](https://arxiv.org/html/2503.14476v2)
- Bae 等用与二元奖励方差相关的理论说明中等在线难度能提供更高反馈信号，并在 3B、7B 上测试平衡过滤。该结果支持在现有训练池按题目和关系统计命中率。H4 保留低命中探索与高命中保持，独立统计两类题的覆盖与每万 token 的有效组。 [Online Difficulty Filtering，§3、5、6](https://aclanthology.org/2026.eacl-long.30/)
- 固定合法训练侧 48 题和父权重，四个温度各题最多取 16 样本。每个温度下从同一批原始轨迹估计 K=4、8、10、16。设 n 为题目已生成样本数，c 为可靠正例数，w 为可靠负例数，UNKNOWN 单列。Pass@K 为 1−C(n−c,K)/C(n,K)。语义混合组概率为 1−C(n−c,K)/C(n,K)−C(n−w,K)/C(n,K)+C(n−c−w,K)/C(n,K)。当组合数上限小于 K 时分子取 0。样本不足 K 时报告覆盖缺口。对预计 token 成本，用各题平均生成长度乘 K，汇总后计算每万生成 token 的预计有效组。精确重复率按题内原始生成 token 序列计数，各不同序列出现 f 次时，其被 K 个样本覆盖的概率为 1−C(n−f,K)/C(n,K)。同时按题型、关系报告可靠正例、UNKNOWN、截断和可解误拒。 [Yue 等，§A.2 的 Pass@K 估计](https://arxiv.org/html/2504.13837#A1.SS2)
- Yue 等在多个设置观察到小 K 的命中效率改善与大 K 的可解题覆盖收缩可以同时出现。课程的确定性单次 greedy 与采样 Pass@1 分列。记录共同父模型的 greedy 错但 Pass@K 命中题中，候选新增的 greedy 正确数。另列父模型已有 greedy 正确却被候选丢失的题，以及固定 K 覆盖的新增和丢失。 [RLVR Reasoning Capacity，§3、4](https://arxiv.org/html/2504.13837)

## H3/H4 由实际异常决定顺序

- Dr. GRPO 指出响应内长度归一化可能鼓励短正确回答和长错误回答，组内标准差归一化会改变不同难度题目的权重。附录拆分发现，取消长度归一化对缩短响应贡献更明显。用正确、错误、欠定和 UNKNOWN 分层的长度、截断及 token 权重诊断 H3 的 loss aggregation。 [Dr. GRPO，§3 与附录 Figure 8](https://arxiv.org/html/2503.20783v2)
- Huang 等在小模型任务中观察到去 KL 可能改善单次命中及长度，优势随 K 增大缩小，3B 的分布外结果也有例外。若 H1/H2 出现参考 KL 或保持指标异常，再在同一父状态上比较 0、0.001、0.005，并继续报告参考 KL 与覆盖。 [Effective Reinforcement Learning，§4.4–4.5](https://arxiv.org/html/2505.17218)
- Cui 等将熵变化与更新前 token 的 log-probability 和 logit 变化之间的协方差联系。Jin 等观察到 clip 阈值、同批后续更新次数及训练数据多样性都能改变熵，正 advantage token 主导熵下降。每个外批联看 entropy、clip fraction、importance ratio、输出长度、重复度和语义混合组。若触发 clip 对照，保持 PPO epochs 不变。 [The Entropy Mechanism，§3–4](https://arxiv.org/html/2505.22617) [Revisiting Entropy，§5–7](https://aclanthology.org/2026.findings-acl.1266/)
- Lian 的 30 个 Qwen2.5-1.5B-Instruct Countdown 运行中，单一方法不同种子差值最高到 52 个百分点。标准提示可掩盖训练提示退化，严格格式评分的大幅增益可与宽松语义准确率不变同时出现。30 个 checkpoint 中 22 个在 64 次采样下的 MATH-500 覆盖低于父模型五次重复中最差一次。H 线用来源与关系分层、语义与格式并报、响应长度与熵的联合监控及独立种子来判断候选。 [What Standard Evaluation Misses，§4–6](https://arxiv.org/html/2612.04560)
- Union 在 Qwen3-0.6B 和 300 道 GSM8K 留出题上做 20 步、16 prompts × K8、两种子实测。全参数 prompt_mean、token_mean、sequence_mean 的均值分别为 60.3%、56.3%、54.5%，LoRA 排名变化且全组相差约 1.3 个百分点。该实现把 prompt_mean 定义为组内 token 池化、题间等权。若所有回答等长，三种聚合退化为同一加权。H3 候选沿用全参数更新，比对锁定 veRL 的归一化定义和有效 token 分布。 [Union，Results 与 Measure the noise floor first](https://www.union.ai/docs/v2/union/tutorials/reinforcement-learning/lora-ablation-screen/#results)
- veRL 文档列出 rollout K、PPO minibatch、PPO epochs、clip、token-mean、seq-mean-token-mean 和 KL loss 等配置语义。prompt 数与 rollout 数、microbatch 与优化器步数、actor KL 与 reward KL 分开核对。Dr. GRPO 文档示例同时调整 loss aggregation、KL 及组内标准差归一化，H3 按单变量对照设置。 [veRL 官方 GRPO 文档](https://verl.readthedocs.io/en/latest/algo/grpo.html)
