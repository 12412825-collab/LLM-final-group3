# SC 强基线运行手册

四个候选使用同一份课程来源内部 train/dev、单 user 角色的 E000 提示、相同随机顺序及 assistant-token 计划。候选间只切换可训练参数范围和学习率。Dev 在最终预算点使用团队的单次直接生成、答案解析和打分。所有正式验证、模型发布与排行仍由团队 E000 流程负责。

| 实验 | 参数范围 | 起始学习率 |
| --- | --- | --- |
| SC-L32-a | PEFT all-linear，r32 / α64 / dropout 0.05 | 1e-4 |
| SC-L32-b | 同上 | 2e-4 |
| SC-F-a | 全参数 | 1e-5 |
| SC-F-b | 全参数 | 2e-5 |

Qwen3 LoRA 在训练前逐层核对实际适配器目标，按 PEFT 的 all-linear 定义保留冻结输出头。全参数候选检查全部张量可训练。共同配置以序列 2048、micro-batch 1、累积 16、3% warmup 后恒定学习率起步。梯度累积按每批实际 assistant 标签数加权。每条采用完整的课程模板渲染，只监督 assistant 正文与结束 token。课方模板按其 Answer 生成边界衔接源解答，旧思考模板保留单一思考块。跨 prompt 边界的 token、结束符后的空白和 padding 不参加损失。超长行整条排除并计数。候选预算的差额容忍为 1%，同一次四候选比较要求实际监督 token 数和排批完全相同。 [PEFT LoRA 定义](https://huggingface.co/docs/peft/developer_guides/lora)

## 离线 CPU 验证

从仓库根执行。下列验证已使用 Python 3.11.9、PyTorch 2.13.0+cpu、Transformers 5.17.0 和 PEFT 0.22.0。将依赖放入独立环境，沿用已验证的官方 wheel 和平台 CUDA 对应构建。输出路径需要是尚未创建的私有目录。

~~~powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s tests -p test_sc_train.py -v
python scripts/sc_train.py smoke --output $env:STA324_SC_SMOKE_DIR
~~~

Smoke 只使用随机初始化的微型 Qwen3、合成 tokenizer 和自写算术行，每个候选两步。它检查模板提示、标签、梯度、权重更新、完整答案与结束 token、LoRA 合并、存盘、独立进程重载，以及四候选的监督预算一致性。结果和权重统标为 TOY / NOT OFFICIAL。合成 dev 指标只用于检查接口。完整导出、adapter、探针与逐次 manifest 均留在私有输出目录。

## 已授权的正式 profile

校园 D0 固定首轮已实跑并提供独立配置及 VS Code 任务。[D0 队员复跑手册](TEAM_D0.md)

准备好数据产生的 manifest.json、train.jsonl、dev.jsonl，并提供与 manifest 的 approval_sha256、archive_sha256 匹配的课方数据来源核验 JSON。启动器重新计算两份 split SHA-256，核对行数及允许字段，且检查 ID、来源文档、近重复簇和归一化题目是否跨 split。官方验证集没有训练命令参数。

另需一份由数据或集成负责人审查的私有模型审批 JSON。字段为 schema_version（1）、status（COURSE_ASSETS_VERIFIED）、model_id（Qwen/Qwen3-0.6B-Base）、40 位 model_revision、course_reference、template_sha256 和 files（按文件名到 SHA-256 的映射）。files 至少包含 config.json、generation_config.json、model.safetensors、tokenizer.json、tokenizer_config.json。目录已有的 vocab.json、merges.txt、added_tokens.json、special_tokens_map.json 也需要列入映射。启动器还固定核对官方 Base 原版 safetensors 的 SHA-256，其他封装格式需先独立完成模型同一性核验再扩展入口。 [Qwen 官方 Base 权重元数据](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/model.safetensors)

~~~powershell
$env:PYTHONPATH = 'src'
python scripts/sc_train.py train --experiment SC-L32-a --profile --device cuda --precision bf16 --prepared $env:STA324_SC_PREPARED --model-dir $env:STA324_MODEL_DIR --template $env:STA324_CHAT_TEMPLATE --course-approval $env:STA324_COURSE_APPROVAL --model-approval $env:STA324_MODEL_APPROVAL --output $env:STA324_SC_OUTPUT
~~~

在共享 GPU 已安排且来源、模板均已核验时开始运行。profile 默认 20 步。T4 环境经实测不支持原生 bf16 时使用 fp16，存储主权重为 FP32。先检查序列长度排除计数、损失、梯度、输入和监督吞吐、峰值已分配显存，再决定四组等预算运行可用的统一长度。之后为四个候选分别指定新私有目录，使用相同精度和配置，并移除 --profile。

~~~powershell
python scripts/sc_train.py compare $env:STA324_SC_L32_A $env:STA324_SC_L32_B $env:STA324_SC_F_A $env:STA324_SC_F_B
python scripts/sc_train.py reload --output $env:STA324_SC_L32_A
~~~

只有一组有非零正确数并在内部 dev 排名唯一领先时，比较器才给出候选；并列与全零返回空选择。四组独立训练的历史保存在各自的 run_manifest.json。训练平滑性与吞吐用于诊断，模型选择基于内部 dev。评测组使用导出的 Qwen3-0.6B-Base 子目录、同一课方模板和已冻结的 E000 协议。正式任务的课程数据、权重和原始输出留在授权存储。
