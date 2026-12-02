# STA324 单人数据工程 v1

本轮按自动证据政策处理数据。数学、原文和分组证据充分的记录可由自动流程批准。未决、超出范围和错误记录保留在隔离池。真实原文、审核账本、分组记录和运行路径位于本机私有目录。

## 本次结论

- 认证课程 ZIP 与成员哈希匹配。扫描 100,000 篇原文，取得 203,610 个候选区间和 23,377 个源终值锚点。293,424 个原文字符及 UTF-8 区间均通过复验。候选和锚点属于召回统计。
- 完成 128 个原工作单和 128 个完整语料补充试验，复查 22 个已见开发案例。两条原先 `UNSUPPORTED` 的补充试验记录由新增的等量单价核验规则复审。两条均命中历史分组保护，保留其验算证据。
- 278 个候选 ID 有终态。10 个同题短答/Compact CoT 配对和 2 个 short-only 通过来源、数学和历史分组检查。266 条隔离，共含 222 条规则未覆盖、17 条条件未决、8 条源错误、18 条保护池连接及 1 条重复。各原因的重叠在独立字段保留。
- 真实训练器共核对 22 条视图。D1 有 89 个监督 token，D2 有 1,786 个，short-only 有 18 个。当前最大序列长度 735。停止与尾换行按历史实现检查。
- 旧 D0 的 36/48 属于内部 dev。停止修复候选为 67/1,000，同协议 Base 为 234/1,000。这些是既有记录。本轮运行范围为 CPU 数据工程和监督检查。

## 复跑入口

在个人分支根目录设置 `$env:PYTHONPATH = 'src'`，将下列变量指向课程授权的本地输入和新输出目录。

```powershell
python scripts/run_corpus_cpu.py --input $certifiedArchive --out $freshCorpus
python scripts/run_automated_review.py --jobs $privateJobs --out $freshReviews
python -m sta324_checks.legacy_replay --casebook $oldCasebook --out $freshLegacy
python -m sta324_release.solo_release --help
python -m sta324_release.collator_audit --help
python -m sta324_release.finalize_solo --help
```

`sta324_data.profile` 可重放完整画像、旧 408 条位置核对和历史信号差额。`sta324_release.corpus_pilot` 在全量提取中选定独立来源试验，`scripts/run_targeted_corpus_review.py` 仅向隔离进程发送候选 ID 与筛后的题干。真正的审核输出保存在各自的 ledger 与编译结果；生成工作单只冻结输入。携带 course、出入文件与图边哈希的最终 manifest 由 `finalize_solo` 生成，并核对真实 collator 回执。

## 划分与后续检验

本次训练视图保留历史来源、题族与派生保护。近重复基于数字掩码词元三元组与 Jaccard `4/5`，候选与保护池之间使用无截断比较。分组证据含历史连接及有已知关系模型支撑的窄结构。录入开发案例之前已见过材料，训练视图不产生新的盲 dev。全量区间尚未逐题通过语义核验。

下一轮在改规则前冻结新来源的评估候选，主要集合保持技能覆盖，另留窄结构压力集。后续训练对照从同 Base 开始，固定课程模板、双停符目标与解码。主对照对齐题目、顺序和曝光次数，另行运行对齐监督 token 的敏感性比较。两个预算分别报告，训练与课程提交需要另行执行。
