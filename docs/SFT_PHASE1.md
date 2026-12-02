# SFT Phase 1 准备与合成检查

Lecture 10 第 31、39–40 页将训练来源限定为课方指定的 Nemotron-CC-Math-v1 100K。Chapter 7 的 A1 和 D 用原文抽取、清洗与 `messages` 格式组织样本。当前实现沿用显式抽取与去重，配置在 `config/sft.phase1.json`。这一页保留 Phase 1 的合成检查与旧提取 recipe。旧 `DATA_PROVENANCE_PENDING` 状态已归档，真实 D0 训练与当前数据来源见 [团队交接](../HANDOFF.md)。[数据边界](DATASETS.md) · [课程规则](COMPLIANCE.md)

## 两种 recipe

| recipe | 输入要求 | 助手目标 |
| --- | --- | --- |
| `direct_qa` | 同一来源记录中的明确题目和答案 | 原答案 |
| `source_steps` | 同一记录另有明确解题内容 | 原解题内容和原答案 |

当前识别结构化 `question`、`answer`、可选 `solution`，或 `text` 中界限明确的 `Question/Problem → [Solution →] Answer`。缺少明确答案的记录跳过。两个 recipe 独立去重，同题后续出现不同答案时记录冲突并跳过后续项。已知评测分割或评测字段触发整次准备失败。输出 `source_row` 为 ZIP 指定记录中从 1 开始的序号，`messages` 供后续使用课方模板编码。标签遮罩、分词后长度限制和实际 LoRA 训练将在获准的真实训练前验证。

优先用 `direct_qa` 建立第一版。比较步骤式解答时，从两个 recipe 的共同 `source_row` 选同一批训练样本，保持模型、解码和评测规则一致，并记录两组可用序列长度和截断数量。

## 本地合成检查

在 PowerShell 中从仓库根执行。用新的输出目录以避免覆盖制品。

```powershell
$env:PYTHONPATH = 'src'
python -m sta324.sft smoke --output outputs/phase1-sft-smoke
python -m sta324.sft reload-smoke --checkpoint outputs/phase1-sft-smoke/checkpoint.json
python -m unittest discover -s tests -p test_sft.py -v
```

`smoke` 从两个代码内合成样本构建两个 recipe，拟合简单的问答查找表，写入 JSON checkpoint 后在全新 Python 进程重载并核对两条答复，最后写入 `audit.json`。输出标为 `TOY / NOT OFFICIAL`。此检查验证准备、序列化和独立重载接口。

在已安装 PyTorch、Transformers 和 PEFT 的环境可另外验证适配器格式。此检查用随机初始化的微型 Qwen3 结构和模拟 token，在 CPU 上执行一步带回答遮罩的更新。新进程从磁盘重载 base 与 adapter，并核对更新后的 logits。制品标为 `TOY / NOT OFFICIAL`。

```bash
python scripts/sft_checkpoint_smoke.py smoke --output outputs/phase1-peft-smoke
python scripts/sft_checkpoint_smoke.py reload --output outputs/phase1-peft-smoke
```

## 获准后准备真实数据

数据负责人从课程渠道核对原包或官方校验值后，在授权存储准备本机 `*.local.json` 核验记录。字段包括 `status`（`COURSE_SOURCE_VERIFIED`）、`archive_sha256`、`records_member` 和 `course_reference`。核验记录中的引用应指向实际课方证据。工具将重新计算 ZIP 哈希，仅读取明确选定的成员，核对恰好 100,000 条来源记录后生成两个 JSONL 和聚合 `audit.json`。成员结构不同的正式归档需要先按课方资料核对格式。

```powershell
$env:PYTHONPATH = 'src'
# STA324_TRAIN_ZIP 由数据负责人设置为已核验原包的本机路径。
python -m sta324.sft prepare --approval outputs/course-provenance.local.json --output outputs/sft-prepared
```

审核通过的摘要可用于 `DATA-01`。原包、核验记录、逐题数据、预测和 checkpoint 留在授权存储。正式 E000 可独立使用已核验模型、模板及验证集。[E000 协议](E000_BASE_BENCHMARK.md) · [任务验收](FIRST_ISSUES.md)
