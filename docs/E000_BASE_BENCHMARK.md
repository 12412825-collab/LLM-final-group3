# E000 Base Benchmark

E000 的全量本地评测使用 `LOCAL_METRIC` 标签。仓库中的模拟结果使用 `TOY / NOT OFFICIAL` 标签。课程平台成绩与隐藏测试结果由课程平台产生。

## 固定输入和解码

| 项目 | E000 v2 |
| --- | --- |
| 模型 | 仅课程指定的 `Qwen3-0.6B-Base`。在获准环境保留同名模型目录和 safetensors 权重，通过 `STA324_MODEL_DIR` 指定，冻结权重 SHA-256。 |
| Chat Template | 使用课方原始 `chat_template.jinja`。学校环境优先核对模型目录下同名文件，通过 `STA324_CHAT_TEMPLATE` 指定。记录文件 SHA-256。 |
| 验证输入 | 课方 1,000 条 `valid_1000`，通过 `STA324_VALIDATION_JSONL` 指定，冻结其 SHA-256 与原始行序。验证文件只进入评测。 |
| 生成 | 对每道题渲染一条 user 消息，使用课方模板，开启 assistant 生成前缀。每题只生成一个 continuation，仅保存新生成文本。 |
| 解码 | 贪心、`do_sample=false`、`num_beams=1`、`num_return_sequences=1`、`seed=42`、`max_new_tokens=9012`。使用 tokenizer / 模型的 EOS 和课方模板的结束标记，登记实际 token IDs。 |
| 运行环境 | 学校 GPU 使用 vLLM 与 BF16，最多并行 80 个序列，GPU 内存预算比例为 0.50，启用 eager 执行。先完成前 8 行，再连续调度其余输入。Transformers 运行器默认 batch size 为 4，支持 BF16 的 GPU 使用 BF16，其余 GPU 使用 FP16。记录代码 commit、运行器与依赖版本、GPU、实际 dtype、批处理设置、解码参数及资产哈希。跨后端或硬件重跑前用同一小批有序输入核对生成约定。 |

生成阶段只执行模型前向及分词解码。判分在生成结束后读取 continuation 和 reference。保留达到长度上限的题。生成汇总的 `finish_counts` 按预期停止 token、长度上限及其他情况给出计数。若模型上下文限制导致输入无法与 9,012-token 上限同时满足，报告问题并保留原题。

## 数据和指标

- 验证输入为 UTF-8 JSONL，每行一个对象。保留非空的 `question`、字符串 `answer`、`perturbation_type`。若提供 `split`，必须为 `valid`。正式配置核查合计 1,000 行。
- 预测文件与验证集按行一一对应，每行对象形如 `{"row":0,"completion":"..."}`。若含 `row`，校验从零开始的行索引。空字符串、纯空白或 `null` 表示生成失败。行数不一致或索引错位会报错。
- 评分器在最后一个识别到的答案标题之后依次尝试最后一个括号完整的 `\boxed` 或 `\fbox`、明确的最终答案、独立的末行数值或不可作答结论。只有思考、找不到结论或最后一个盒子的括号不完整时，计提取失败。
- 支持的整数、小数和分数以精确有理数比较，其余使用区分大小写的规范化文本精确匹配。规则没有容差、单位转换和符号代数推导。参考答案为字符串 `None` 时，只有提取的最终答案与保守的不可作答模式匹配才计对。允许的形式包括 `None`、`Unanswerable`、`No solution`、`Insufficient information`、`The answer cannot be determined` 和 `无法确定`。这些模式按整段判定。犹豫、偶然提及或 `None of the above` 均不得分。
- 1,000 条全部计入整体分母，同时报告 870 条非 `None` 子集和 130 条 `None` 子集。每个扰动类别也按其完整分母报告准确率。生成失败、提取失败、答案错和正确互斥，四项合计等于分母。汇总额外报告提取数和提取率。分母为零时指标记为 `null`。正式格式的本地汇总将额外类别归为 `(other)`。
- 课程平台正式评分规则仍需由组员向课方核对，包括 `None` 类题目的判分方法、答案规范化和截断处理。E000 与后续模型比较使用同一版本的本地规则。

## 执行与发布

1. 按 [执行环境说明](RUNNERS.md) 进行只读资产预检及 TOY 工作流。正式 E000 依赖核验后的模型、模板、验证集和已审查的推理 runner。E000 只读取这三类模型评测资产，不依赖训练集 ZIP。
2. 在授权环境运行 `PYTHONPATH=src python -m sta324.generate_vllm --output "$PRIVATE_PREDICTIONS"`。运行器先生成前 8 行，再完成余下输入，并在预测文件旁写入 `.generation.json` 运行清单。使用 Transformers 时可先用 `python -m sta324.generate --limit 8` 复核模板、停止条件、预测行序和 GPU 占用。全过程使用课程授权的后端、资产和保留位置。
3. 运行 `python -m sta324.benchmark score --predictions "$PRIVATE_PREDICTIONS"` 评估新预测，或用 `--legacy-batches "$PRIVATE_BATCH_DIR"` 离线复评既有 vLLM 批次。旧批次必须完整覆盖验证行序并逐行匹配参考答案和类别。如果旧配置含验证集 SHA-256，导入时会校验。旧批次复评沿用原生成设置和资产哈希。
4. 完整预测、题目、参考答案和日志留在授权存储。GitHub 仅保存已复核且获准共享的汇总。按 [实验记录模板](EXPERIMENT_TEMPLATE.md) 关联 E000、Issue 和 commit。
